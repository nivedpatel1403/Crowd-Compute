from __future__ import annotations

import asyncio
import time

import fakeredis.aioredis
from fastapi.testclient import TestClient

from core.common.plugin_loader import discover_plugins
from core.common.state import RedisStateStore
from core.common.storage import InMemoryStorageBackend
from core.coordinator.main import WSManager, app
from core.plugins.sort_map import SortMapPlugin
from core.plugins.sort_reduce import SortReducePlugin
from tests.conftest import TEST_API_KEY, register_test_worker


def test_kill_worker_mid_task_requeues_and_completes(test_client, monkeypatch, tmp_path):
    client, state_store, _ = test_client
    monkeypatch.setenv("TASK_LEASE_SECONDS", "1")

    w1_id, _, w1_headers = register_test_worker(client, name="DoomedWorker")
    w2_id, _, w2_headers = register_test_worker(client, name="SurvivorWorker")

    raw_bytes = b"zebra\napple\nmango\n"
    submit_resp = client.post(
        "/submit-job/sort_map",
        files={"file": ("data.txt", raw_bytes, "text/plain")},
        data={"num_chunks": "1"},
    )
    assert submit_resp.status_code == 200
    job_id = submit_resp.json()["job_id"]

    # Worker 1 claims task and is killed mid-task
    t1 = client.post("/get-task", params={"worker_id": w1_id}, headers=w1_headers).json()["task"]
    time.sleep(1.2)
    summary = asyncio.run(state_store.reap_expired_leases(worker_offline_seconds=30))
    assert t1["task_id"] in summary["requeued_tasks"]

    # Worker 2 picks up the re-queued map task and completes it
    monkeypatch.setenv("TASK_LEASE_SECONDS", "15")
    t2 = client.post("/get-task", params={"worker_id": w2_id}, headers=w2_headers).json()["task"]
    assert t2["task_id"] == t1["task_id"]
    assert t2["attempts"] == 1

    chunk_bytes = client.get(
        t2["payload"]["input_files"]["data"].replace("http://testserver", "")
    ).content
    in_file = tmp_path / "in.txt"
    in_file.write_bytes(chunk_bytes)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ok, out_path = SortMapPlugin.execute_task({"data": str(in_file)}, str(out_dir), {})
    assert ok
    client.put(
        t2["payload"]["output_path"].replace("http://testserver", ""),
        content=open(out_path, "rb").read(),
    )
    assert (
        client.post(
            "/release-task",
            params={"worker_id": w2_id, "task_id": t2["task_id"]},
            json={"success": True, "has_result": True},
            headers=w2_headers,
        ).status_code
        == 200
    )

    # Worker 2 also completes the reduce task
    tr = client.post("/get-task", params={"worker_id": w2_id}, headers=w2_headers).json()["task"]
    assert tr["payload"]["job_type"] == "sort_reduce"
    red_in = {}
    for k, url in tr["payload"]["input_files"].items():
        p = tmp_path / f"red_{k}.txt"
        p.write_bytes(client.get(url.replace("http://testserver", "")).content)
        red_in[k] = str(p)
    red_dir = tmp_path / "red_out"
    red_dir.mkdir()
    ok, final_path = SortReducePlugin.execute_task(red_in, str(red_dir), {})
    assert ok
    client.put(
        tr["payload"]["output_path"].replace("http://testserver", ""),
        content=open(final_path, "rb").read(),
    )
    assert (
        client.post(
            "/release-task",
            params={"worker_id": w2_id, "task_id": tr["task_id"]},
            json={"success": True, "has_result": True},
            headers=w2_headers,
        ).status_code
        == 200
    )

    job_doc = client.get("/tasks").json()["job_status"][job_id]
    assert job_doc["status"] == "completed"
    assert job_doc["completed_tasks"] == 1


def test_stale_reaped_worker_release_is_ignored_without_double_counting(test_client, monkeypatch):
    client, state_store, _ = test_client
    monkeypatch.setenv("TASK_LEASE_SECONDS", "1")

    w1_id, _, w1_headers = register_test_worker(client, name="ZombieWorker")
    w2_id, _, w2_headers = register_test_worker(client, name="ActiveWorker")

    submit_resp = client.post(
        "/submit-job/sort_map",
        files={"file": ("data.txt", b"b\na\nc\nd\n", "text/plain")},
        data={"num_chunks": "2"},
    )
    job_id = submit_resp.json()["job_id"]

    # Worker 1 claims task 1, stalls past lease
    t1 = client.post("/get-task", params={"worker_id": w1_id}, headers=w1_headers).json()["task"]
    time.sleep(1.2)
    asyncio.run(state_store.reap_expired_leases(worker_offline_seconds=30))

    # Case A: Zombie Worker 1 tries to release while task is back in queue -> 404, no double count
    zombie_rel_queued = client.post(
        "/release-task",
        params={"worker_id": w1_id, "task_id": t1["task_id"]},
        json={"success": True, "has_result": False},
        headers=w1_headers,
    )
    assert zombie_rel_queued.status_code == 404
    assert client.get("/tasks").json()["job_status"][job_id]["completed_tasks"] == 0

    # Worker 2 claims task 1
    monkeypatch.setenv("TASK_LEASE_SECONDS", "15")
    t2 = client.post("/get-task", params={"worker_id": w2_id}, headers=w2_headers).json()["task"]
    assert t2["task_id"] == t1["task_id"]

    # Case B: Zombie Worker 1 tries to release while Worker 2 owns the lease -> 403, no double count
    zombie_rel_owned = client.post(
        "/release-task",
        params={"worker_id": w1_id, "task_id": t1["task_id"]},
        json={"success": True, "has_result": False},
        headers=w1_headers,
    )
    assert zombie_rel_owned.status_code == 403
    assert client.get("/tasks").json()["job_status"][job_id]["completed_tasks"] == 0

    # Worker 2 legitimately releases task 1 -> completed_tasks == 1 (never 2)
    ok_rel = client.post(
        "/release-task",
        params={"worker_id": w2_id, "task_id": t2["task_id"]},
        json={"success": True, "has_result": False},
        headers=w2_headers,
    )
    assert ok_rel.status_code == 200
    assert client.get("/tasks").json()["job_status"][job_id]["completed_tasks"] == 1


def test_coordinator_restart_resumes_job_from_redis(coordinator_env):
    # Shared Redis & storage instances survive coordinator restart
    shared_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    shared_storage = InMemoryStorageBackend(base_url="http://testserver")

    # Coordinator Boot #1
    app.state.state_store = RedisStateStore(shared_redis)
    app.state.storage = shared_storage
    app.state.ws_manager = WSManager()
    app.state.plugins = discover_plugins()

    with TestClient(app) as client1:
        wid, _, headers = register_test_worker(client1, name="PersistentWorker")
        submit_resp = client1.post(
            "/submit-job/sort_map",
            files={"file": ("data.txt", b"d\nc\nb\na\n", "text/plain")},
            data={"num_chunks": "2"},
        )
        assert submit_resp.status_code == 200
        job_id = submit_resp.json()["job_id"]

        # Complete 1 of 2 map tasks before coordinator "restarts"
        t1 = client1.post("/get-task", params={"worker_id": wid}, headers=headers).json()["task"]
        client1.post(
            "/release-task",
            params={"worker_id": wid, "task_id": t1["task_id"]},
            json={"success": True, "has_result": False},
            headers=headers,
        )

    # Simulate Coordinator Boot #2 reconnecting to the same Redis backend
    app.state.state_store = RedisStateStore(shared_redis)
    app.state.storage = shared_storage
    app.state.ws_manager = WSManager()
    app.state.plugins = discover_plugins()

    with TestClient(app) as client2:
        snapshot = client2.get("/tasks").json()
        assert job_id in snapshot["job_status"]
        assert snapshot["job_status"][job_id]["completed_tasks"] == 1
        assert snapshot["queued_tasks_count"] == 1

        # Existing worker resumes and finishes remaining task using its JWT
        t2 = client2.post("/get-task", params={"worker_id": wid}, headers=headers).json()["task"]
        assert t2["job_id"] == job_id
        assert (
            client2.post(
                "/release-task",
                params={"worker_id": wid, "task_id": t2["task_id"]},
                json={"success": True, "has_result": False},
                headers=headers,
            ).status_code
            == 200
        )

        # Reduce task is now queued in Redis
        assert client2.get("/tasks").json()["job_status"][job_id]["status"] == "reducing"

    app.state.state_store = None
    app.state.storage = None
    app.state.ws_manager = None
    app.state.plugins = None


def test_always_failing_task_marks_job_failed_after_max_retries(test_client):
    client, _, _ = test_client
    wid, _, headers = register_test_worker(client, name="RetryWorker")

    submit_resp = client.post(
        "/submit-job/sort_map",
        files={"file": ("data.txt", b"x\ny\n", "text/plain")},
        data={"num_chunks": "1"},
    )
    job_id = submit_resp.json()["job_id"]

    # Default max_retries=3 => 1 initial attempt + 3 retries = 4 failures
    for attempt in range(4):
        task_resp = client.post("/get-task", params={"worker_id": wid}, headers=headers).json()
        assert "task" in task_resp, f"Expected task on attempt {attempt}, got {task_resp}"
        task = task_resp["task"]
        assert task["attempts"] == attempt

        rel = client.post(
            "/release-task",
            params={"worker_id": wid, "task_id": task["task_id"]},
            json={"success": False, "has_result": False, "error": "simulated crash"},
            headers=headers,
        )
        assert rel.status_code == 200

    # No more tasks should be queued, and job must be marked failed
    final_poll = client.post("/get-task", params={"worker_id": wid}, headers=headers).json()
    assert final_poll["message"] == "No tasks available."

    job_doc = client.get("/tasks").json()["job_status"][job_id]
    assert job_doc["status"] == "failed"
    assert "simulated crash" in (job_doc.get("error") or "")
