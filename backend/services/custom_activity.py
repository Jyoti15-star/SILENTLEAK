"""Construct synthetic raw daily counts, then use the original causal transformer."""
import json
from datetime import datetime, timezone, timedelta

import pandas as pd
from pydantic import BaseModel, Field, ConfigDict

from backend import config
from backend.schemas import SimulatedContextInput
from ml.feature_engineering import PRIMARY_BASE_CANDIDATES, TrainFittedParams, transform_features

HISTORY = 30


class CustomActivity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    files: int = Field(ge=0, le=10000)
    usb: int = Field(ge=0, le=10000)
    cloud: int = Field(ge=0, le=10000)
    after_hours: int = Field(ge=0, le=10000)
    days: int = Field(ge=1, le=14)
    context: SimulatedContextInput


def build_custom_days(activity, registry):
    info = json.loads((config.REPORTS_DIR / "feature_schema.json").read_text(encoding="utf8"))["train_fitted_preprocessing"]
    base = [c for c in PRIMARY_BASE_CANDIDATES if c not in info["constant_cols_dropped_train"]
            and c not in info["duplicate_cols_dropped_train"]]
    params = TrainFittedParams(
        kept_primary_base_cols=base, usb_valid_positive_medians=info["usb_valid_positive_medians"],
        pop_means=info["population_fallback_means"], pop_stds=info["population_fallback_stds"],
        min_user_history=info["min_user_history"], rolling_windows_days=tuple(info["rolling_windows_days"]),
        zscore_clip=info["zscore_clip"])
    rows = []
    for i in range(HISTORY + activity.days):
        date = datetime(2011, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=i)
        row = {k: registry.normal_template[k] for k in base}
        if i < HISTORY:
            files, usb, cloud, after = 1 + i % 3, int(i % 7 == 1), int(i % 9 == 2), 3 + i % 4
        else:
            files, usb, cloud, after = activity.files, activity.usb, activity.cloud, activity.after_hours
        # Synthetic office profile. Cloud actions are a subset of HTTP activity.
        counts = dict(logon=1, email=7+i%3, http=65+i%6+cloud, file=files, usb=usb)
        total = sum(counts.values())
        if after > total:
            raise ValueError(f"After-hours activity exceeds the daily total of {total}.")
        # Allocate after-hours counts proportionally with integer remainders.
        late = {k: n*after//total for k,n in counts.items()}
        for k in sorted(counts, key=lambda k: counts[k]*after % total, reverse=True)[:after-sum(late.values())]:
            late[k] += 1
        for k,n in counts.items():
            row["n_"+k] = n
            row["n_afterhour"+k] = late[k]
            row["n_workhour"+k] = n-late[k]
        row.update(user=1, starttime=int(date.timestamp()), isweekend=int(date.weekday()>=5),
                   n_allact=total, n_afterhourallact=after, n_workhourallact=total-after,
                   http_n_cloudf=cloud, http_n_otherf=counts["http"]-cloud,
                   afterhourhttp_n_cloudf=round(cloud*late["http"]/counts["http"]),
                   http_n_socnetf=0, http_n_jobf=0, afterhourhttp_n_jobf=0)
        for prefix,n in [("",files), ("afterhour",late["file"])]:
            for kind in ("docf","txtf","exef","phof","compf"):
                row[prefix+"file_n_"+kind] = n if kind=="docf" else 0
        if not files:
            row["file_mean_file_len"] = row["file_mean_file_nwords"] = 0
        for prefix,n in [("workhour",usb-late["usb"]),("afterhour",late["usb"])]:
            col = prefix+"usb_mean_usb_dur"
            row[col] = params.usb_valid_positive_medians[col] if n else 0
        row["usb_mean_usb_dur"] = ((usb-late["usb"])*row["workhourusb_mean_usb_dur"] +
                                   late["usb"]*row["afterhourusb_mean_usb_dur"])/usb if usb else 0
        for metric in ("n_exdes","n_atts","email_size"):
            row["afterhouremail_mean_"+metric] = row["email_mean_"+metric] if late["email"] else 0
        rows.append(row)

    frame, _, _ = transform_features(pd.DataFrame(rows), params, include_extended=False)
    columns = list(dict.fromkeys(registry.inference.sup_features + registry.inference.if_features))
    return [(int(r.pop("starttime")), r) for r in frame[["starttime", *columns]].to_dict("records")]
