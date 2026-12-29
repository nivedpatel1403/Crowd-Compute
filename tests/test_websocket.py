from __future__ import annotations

from tests.conftest import TEST_API_KEY


def test_websocket_receives_snapshot_and_live_updates(test_client):
    client, _, _ = test_client

    with client.websocket_connect("/ws") as ws:
        initial = ws.receive_json()
        assert initial["type"] == "snapshot"
        assert initial["data"]["workers"] == {}
        assert "ml_train" in initial["data"]["plugins"]

        # Registering a worker triggers a live WebSocket broadcast
        reg_resp = client.post(
            "/register",
            json={
                "name": "WSWorker",
                "capabilities": {"cpus": 2, "ram_gb": 4.0, "gpus": 0},
            },
            headers={"X-API-Key": TEST_API_KEY},
        )
        assert reg_resp.status_code == 200
        wid = reg_resp.json()["worker_id"]

        update = ws.receive_json()
        assert update["type"] == "worker_registered"
        assert wid in update["data"]["workers"]
