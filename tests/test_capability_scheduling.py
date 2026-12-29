from __future__ import annotations

from core.worker.main import detect_capabilities
from tests.conftest import register_test_worker


def test_capability_aware_scheduling_skips_gpu_tasks_for_cpu_worker(test_client):
    client, _, _ = test_client

    cpu_id, _, cpu_headers = register_test_worker(
        client, name="CPU-Worker", cpus=4, ram_gb=8.0, gpus=0
    )
    gpu_id, _, gpu_headers = register_test_worker(
        client, name="GPU-Worker", cpus=8, ram_gb=32.0, gpus=1
    )

    # Queue a GPU-required hashcat job first
    gpu_job = client.post(
        "/submit-job/hashcat_crack",
        files={"file": ("wl.txt", b"secret\npassword\n", "text/plain")},
        data={
            "target_hash": "8743b52063cd84097a65d1633f5c74f5",
            "hash_mode": "0",
            "num_chunks": "1",
            "requires_gpu": "true",
        },
    )
    assert gpu_job.status_code == 200
    gpu_job_id = gpu_job.json()["job_id"]

    # Queue a CPU-compatible sort job second
    cpu_job = client.post(
        "/submit-job/sort_map",
        files={"file": ("data.txt", b"b\na\n", "text/plain")},
        data={"num_chunks": "1"},
    )
    assert cpu_job.status_code == 200
    cpu_job_id = cpu_job.json()["job_id"]

    # CPU worker must skip the GPU job and claim the CPU job
    r1 = client.post("/get-task", params={"worker_id": cpu_id}, headers=cpu_headers)
    assert r1.status_code == 200
    assert r1.json()["task"]["job_id"] == cpu_job_id

    # CPU worker polling again must NOT receive the GPU job
    r2 = client.post("/get-task", params={"worker_id": cpu_id}, headers=cpu_headers)
    assert r2.status_code == 200
    assert r2.json()["message"] == "No compatible tasks available."

    # GPU worker claims the GPU job
    r3 = client.post("/get-task", params={"worker_id": gpu_id}, headers=gpu_headers)
    assert r3.status_code == 200
    assert r3.json()["task"]["job_id"] == gpu_job_id


def test_worker_hardware_detection(monkeypatch):
    monkeypatch.delenv("WORKER_CPUS", raising=False)
    monkeypatch.delenv("WORKER_RAM_GB", raising=False)
    monkeypatch.delenv("WORKER_GPUS", raising=False)
    caps = detect_capabilities()
    assert caps.cpus >= 1
    assert caps.ram_gb > 0
    assert caps.gpus >= 0
