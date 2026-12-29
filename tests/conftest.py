from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.common.plugin_loader import discover_plugins
from core.common.state import RedisStateStore
from core.common.storage import InMemoryStorageBackend
from core.coordinator.main import WSManager, app

TEST_API_KEY = "test-cluster-api-key"
TEST_JWT_SECRET = "test-cluster-jwt-secret-32-bytes-minimum"


@pytest.fixture
def coordinator_env(monkeypatch):
    monkeypatch.setenv("CROWDCOMPUTE_API_KEY", TEST_API_KEY)
    monkeypatch.setenv("CROWDCOMPUTE_JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setenv("TASK_LEASE_SECONDS", "15")
    monkeypatch.setenv("REAPER_INTERVAL_SECONDS", "60")


@pytest.fixture
def test_client(coordinator_env):
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    state_store = RedisStateStore(fake_redis)
    storage = InMemoryStorageBackend(base_url="http://testserver")

    app.state.state_store = state_store
    app.state.storage = storage
    app.state.ws_manager = WSManager()
    app.state.plugins = discover_plugins()

    with TestClient(app) as client:
        yield client, state_store, storage

    app.state.state_store = None
    app.state.storage = None
    app.state.ws_manager = None
    app.state.plugins = None


def register_test_worker(
    client: TestClient,
    name: str = "TestWorker",
    cpus: int = 4,
    ram_gb: float = 16.0,
    gpus: int = 0,
) -> Tuple[str, str, Dict[str, str]]:
    resp = client.post(
        "/register",
        json={
            "name": name,
            "capabilities": {
                "cpus": cpus,
                "ram_gb": ram_gb,
                "gpus": gpus,
                "gpu_names": [f"RTX-Test-{i}" for i in range(gpus)],
            },
        },
        headers={"X-API-Key": TEST_API_KEY},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    worker_id = data["worker_id"]
    token = data["token"]
    return worker_id, token, {"Authorization": f"Bearer {token}"}
