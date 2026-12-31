"""Cloud configuration smoke tests, isolated from local SQLite and model training data."""
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend import config, database
from backend.main import create_app


def test_public_demo(tmp_path, monkeypatch):
    path = tmp_path / "new" / "health.db"
    engine = database._make_engine("sqlite:///" + path.as_posix())
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(config, "PUBLIC_DEMO", True)
    origin = "https://silentleak.vercel.app"
    monkeypatch.setattr(config, "CORS_ORIGINS", [origin])
    a = {"X-Demo-Workspace": "a" * 32}
    b = {"X-Demo-Workspace": "b" * 32}
    prefix = "/api/v1"
    with TestClient(create_app()) as client:
        assert path.is_file()
        assert client.get(prefix + "/health").json()["status"] == "healthy"
        headers = {"Origin": origin, "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "content-type,x-demo-workspace"}
        assert client.options(prefix + "/demo/run", headers=headers).headers["access-control-allow-origin"] == origin
        headers["Origin"] = "https://unrelated.invalid"
        assert client.options(prefix + "/demo/run", headers=headers).status_code == 400
        assert client.get(prefix + "/users").status_code == 403
        assert client.post(prefix + "/activity/analyze", json={}, headers=a).status_code == 403
        assert client.post(prefix + "/activity/custom", json={"x": "a"*8200}, headers=a).status_code == 413
        custom = dict(files=2, usb=0, cloud=0, after_hours=4, days=15, context={})
        assert client.post(prefix + "/activity/custom", json=custom, headers=a).status_code == 422
        custom.update(days=1, context={"transfer_volume_bytes": 11000000000})
        assert client.post(prefix + "/activity/custom", json=custom, headers=a).status_code == 422
        custom.update(context={})
        assert client.post(prefix + "/activity/custom", json=custom, headers=a).status_code == 201

        run = {"scenario_id":"2_sudden_confidential_file_transfer","session_id":"shared-name"}
        res = client.post(prefix + "/demo/run", json=run, headers=a)
        assert res.status_code == 200
        result = res.json()["final_result"]
        assert result["risk_band"] == "Critical"
        alert = prefix + "/alerts/" + str(result["alert_id"])
        incident = prefix + "/incidents/" + str(result["incident_id"])
        assert client.get(alert, headers=b).status_code == 404
        assert client.patch(incident+"/status", json={"status":"resolved"}, headers=b).status_code == 404
        assert client.get(prefix+"/users",headers=b).json()["total"] == 0
        assert client.post(prefix+"/demo/run",json={**run,"mode":"step"},headers=b).status_code == 200
        assert client.post(prefix+"/demo/reset",json={"session_id":"shared-name"},headers=b).status_code == 200
        assert client.get(alert, headers=a).json()["status"] == "open"
        assert client.get(prefix+"/users",headers=a).headers["cache-control"] == "private, no-store"
    engine.dispose()
