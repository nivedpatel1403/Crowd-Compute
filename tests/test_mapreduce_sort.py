from __future__ import annotations

from core.plugins.sort_map import SortMapPlugin
from core.plugins.sort_reduce import SortReducePlugin
from tests.conftest import register_test_worker


def test_mapreduce_sort_end_to_end(test_client, tmp_path):
    client, _, _ = test_client
    worker_id, _, headers = register_test_worker(client, name="SortWorker")

    raw_lines = ["zebra\n", "apple\n", "mango\n", "banana\n", "cherry\n", "date\n"]
    payload_bytes = "".join(raw_lines).encode("utf-8")

    submit_resp = client.post(
        "/submit-job/sort_map",
        files={"file": ("unsorted.txt", payload_bytes, "text/plain")},
        data={"num_chunks": "3"},
    )
    assert submit_resp.status_code == 200, submit_resp.text
    job_id = submit_resp.json()["job_id"]
    assert submit_resp.json()["tasks_created"] == 3

    # Execute all 3 map tasks
    for idx in range(3):
        get_resp = client.post("/get-task", params={"worker_id": worker_id}, headers=headers)
        assert get_resp.status_code == 200
        task = get_resp.json()["task"]
        assert task["payload"]["job_type"] == "sort_map"

        chunk_url = task["payload"]["input_files"]["data"]
        chunk_bytes = client.get(chunk_url.replace("http://testserver", "")).content
        local_in = tmp_path / f"map_in_{idx}.txt"
        local_in.write_bytes(chunk_bytes)

        out_dir = tmp_path / f"map_out_{idx}"
        out_dir.mkdir()
        ok, out_path = SortMapPlugin.execute_task(
            local_input_files={"data": str(local_in)},
            local_output_dir=str(out_dir),
            params={},
        )
        assert ok is True

        put_url = task["payload"]["output_path"].replace("http://testserver", "")
        with open(out_path, "rb") as f:
            put_resp = client.put(put_url, content=f.read())
        assert put_resp.status_code == 200

        rel_resp = client.post(
            "/release-task",
            params={"worker_id": worker_id, "task_id": task["task_id"]},
            json={"success": True, "has_result": True},
            headers=headers,
        )
        assert rel_resp.status_code == 200

    # Reduce task must now be queued
    reduce_resp = client.post("/get-task", params={"worker_id": worker_id}, headers=headers)
    assert reduce_resp.status_code == 200
    reduce_task = reduce_resp.json()["task"]
    assert reduce_task["payload"]["job_type"] == "sort_reduce"

    local_chunks = {}
    for name, url in reduce_task["payload"]["input_files"].items():
        content = client.get(url.replace("http://testserver", "")).content
        p = tmp_path / f"red_in_{name}.txt"
        p.write_bytes(content)
        local_chunks[name] = str(p)

    red_out_dir = tmp_path / "red_out"
    red_out_dir.mkdir()
    ok, final_path = SortReducePlugin.execute_task(
        local_input_files=local_chunks,
        local_output_dir=str(red_out_dir),
        params={},
    )
    assert ok is True

    put_url = reduce_task["payload"]["output_path"].replace("http://testserver", "")
    with open(final_path, "rb") as f:
        assert client.put(put_url, content=f.read()).status_code == 200

    assert (
        client.post(
            "/release-task",
            params={"worker_id": worker_id, "task_id": reduce_task["task_id"]},
            json={"success": True, "has_result": True},
            headers=headers,
        ).status_code
        == 200
    )

    # Verify job_status retained completed job & sorted output matches Python sorted()
    tasks_snapshot = client.get("/tasks").json()
    job_doc = tasks_snapshot["job_status"][job_id]
    assert job_doc["status"] == "completed"
    assert len(job_doc["results"]) == 1

    final_key = job_doc["results"][0]
    downloaded = client.get(f"/download/{final_key}").content.decode("utf-8").splitlines(keepends=True)
    assert downloaded == sorted(raw_lines)
