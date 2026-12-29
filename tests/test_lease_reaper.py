from __future__ import annotations

import asyncio
import time

from tests.conftest import register_test_worker


def test_lease_expiration_requeues_task_and_heartbeat_prevents_requeue(test_client, monkeypatch):
    client, state_store, _ = test_client
    monkeypatch.setenv("TASK_LEASE_SECONDS", "1")

    w1_id, _, w1_headers = register_test_worker(client, name="CrashingWorker")
    w2_id, _, w2_headers = register_test_worker(client, name="HealthyWorker")

    submit_resp = client.post(
        "/submit-job/sort_map",
        files={"file": ("data.txt", b"b\na\nc\n", "text/plain")},
        data={"num_chunks": "1"},
    )
    assert submit_resp.status_code == 200
    job_id = submit_resp.json()["job_id"]

    # Worker 1 claims task then crashes without sending heartbeats
    t_resp = client.post("/get-task", params={"worker_id": w1_id}, headers=w1_headers)
    assert t_resp.status_code == 200
    task_id = t_resp.json()["task"]["task_id"]

    # Wait for 1s lease to expire
    time.sleep(1.2)
    reap_summary = asyncio.run(state_store.reap_expired_leases(worker_offline_seconds=30))
    assert task_id in reap_summary["requeued_tasks"]

    # Worker 2 claims the re-queued task (with attempts == 1)
    monkeypatch.setenv("TASK_LEASE_SECONDS", "2")
    t2_resp = client.post("/get-task", params={"worker_id": w2_id}, headers=w2_headers)
    assert t2_resp.status_code == 200
    t2 = t2_resp.json()["task"]
    assert t2["task_id"] == task_id
    assert t2["attempts"] == 1

    # Worker 2 sends heartbeat after 1s -> extends lease by another 2s
    time.sleep(1.0)
    hb_resp = client.post(
        "/heartbeat",
        json={"worker_id": w2_id, "task_id": task_id},
        headers=w2_headers,
    )
    assert hb_resp.status_code == 200
    assert hb_resp.json()["lease_expires"] is not None

    # Reaper runs immediately -> task must NOT be re-queued because heartbeat extended lease
    reap_after_hb = asyncio.run(state_store.reap_expired_leases(worker_offline_seconds=30))
    assert task_id not in reap_after_hb["requeued_tasks"]

    # Verify job is still active (not failed)
    assert client.get("/tasks").json()["job_status"][job_id]["status"] == "mapping"
