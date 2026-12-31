"""Single-worker, temporary workspaces for the hosted synthetic demo only."""
import asyncio
import re
from collections import deque
from time import monotonic

from fastapi import Request
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from starlette.responses import JSONResponse

from backend.database import get_db, init_db
from backend.services.model_registry import ModelRegistry


class Workspace:
    def __init__(self, shared):
        # Models are read-only. Each visitor needs independent slow-leak detectors.
        self.registry = ModelRegistry()
        for name in ("inference", "exposure", "risk", "response", "normal_template", "metrics_cache", "ready"):
            setattr(self.registry, name, getattr(shared, name))
        self.engine = create_engine("sqlite://", poolclass=StaticPool,
                                    connect_args={"check_same_thread": False})
        with self.engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        init_db(self.engine)
        self.lock = asyncio.Lock()
        self.last = monotonic()
        self.writes = 0
        self.runs = 0


def demo_db(request: Request):
    workspace = getattr(request.state, "workspace", None)
    if workspace is None:  # health check
        yield from get_db()
    else:
        with Session(workspace.engine, expire_on_commit=False) as db:
            yield db


class DemoGuard:
    """Keep the lock until the response and database dependency have finished."""
    def __init__(self, app):
        self.app = app
        self.spaces = {}
        self.writes = deque()
        self.capacity = asyncio.Semaphore(2)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = scope["path"].rstrip("/")
        write = request.method in {"POST", "PATCH"}
        if not write and path in {"/api/v1/health", "/api/v1/demo/scenarios", "/api/v1/model/metrics"}:
            return await self.app(scope, receive, send)

        async def reject(code, message):
            await JSONResponse({"detail": message}, status_code=code)(scope, receive, send)

        if path == "/api/v1/activity/analyze":
            return await reject(403, "Only simulated activity is accepted in this demo.")
        key = request.headers.get("x-demo-workspace", "")
        if not re.fullmatch(r"[a-f0-9]{32}", key):
            return await reject(403, "Open the demo in a supported browser.")
        now = monotonic()
        if write:
            length = request.headers.get("content-length", "")
            if not re.fullmatch(r"[0-9]{1,5}", length) or int(length) > 8192 or "transfer-encoding" in request.headers:
                return await reject(413, "Use a JSON request of at most 8 KiB.")
            while self.writes and self.writes[0] <= now - 60:
                self.writes.popleft()
            if len(self.writes) >= 120 or self.capacity.locked():
                return await reject(429, "Demo is busy. Try again shortly.")
            self.writes.append(now)

        for token, space in list(self.spaces.items()):
            if now - space.last > 1800 and not space.lock.locked():
                self.spaces.pop(token).engine.dispose()
        if key not in self.spaces:
            if len(self.spaces) >= 32:
                return await reject(429, "Demo capacity reached. Try again later.")
            self.spaces[key] = Workspace(request.app.state.registry)
        space = self.spaces[key]
        space.last = now
        scope.setdefault("state", {})["workspace"] = space
        scope["state"]["registry"] = space.registry

        async def no_cache(message):
            if message["type"] == "http.response.start":
                message["headers"].append((b"cache-control", b"private, no-store"))
            await send(message)

        async with space.lock:
            if not write:
                return await self.app(scope, receive, no_cache)
            if space.writes >= 300 or (space.runs >= 16 and path == "/api/v1/activity/custom"):
                return await reject(429, "Demo limit reached. Try again after 30 minutes of inactivity.")
            space.writes += 1
            if path == "/api/v1/activity/custom":
                space.runs += 1
            async with self.capacity:
                await self.app(scope, receive, no_cache)
