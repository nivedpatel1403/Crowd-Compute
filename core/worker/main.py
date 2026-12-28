from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type

import httpx
import psutil
from dotenv import load_dotenv

# Ensure repo root is on sys.path when invoked directly from core/worker/
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

load_dotenv()

from core.common.auth import DEFAULT_DEV_API_KEY
from core.common.plugin_loader import discover_plugins
from core.common.schema import BasePlugin, Capabilities, RegisterForm

COORDINATOR_URL = os.environ.get(
    "COORDINATOR_URL",
    os.environ.get("NOT_TEST_URL", "http://localhost:8000"),
).rstrip("/")
WORKER_API_KEY = os.environ.get("CROWDCOMPUTE_API_KEY", DEFAULT_DEV_API_KEY)
WORKER_NAME = os.environ.get("WORKER_NAME", f"Worker-{socket.gethostname()}")
WORKER_DATA_DIR = os.environ.get("WORKER_DATA_DIR", "worker_data")
POLL_INTERVAL_NO_TASK = float(os.environ.get("POLL_INTERVAL_NO_TASK", "5"))
POLL_INTERVAL_AFTER_TASK = float(os.environ.get("POLL_INTERVAL_AFTER_TASK", "1"))
HEARTBEAT_INTERVAL_SECONDS = float(os.environ.get("HEARTBEAT_INTERVAL_SECONDS", "5"))

PLUGIN_REGISTRY: Dict[str, Type[BasePlugin]] = {}
worker_id: str = ""
worker_token: str = ""


def detect_capabilities() -> Capabilities:
    """Auto-detect host CPU cores, RAM (GB), and NVIDIA GPUs (with env overrides)."""
    cpus = int(os.environ.get("WORKER_CPUS") or (os.cpu_count() or 1))
    ram_gb = float(
        os.environ.get("WORKER_RAM_GB")
        or round(psutil.virtual_memory().total / (1024**3), 2)
    )

    gpu_names: List[str] = []
    env_gpus = os.environ.get("WORKER_GPUS")
    if env_gpus is not None:
        gpus = int(env_gpus)
        if gpus > 0:
            raw_names = os.environ.get("WORKER_GPU_NAMES", "")
            gpu_names = [n.strip() for n in raw_names.split(",") if n.strip()] or [
                f"GPU-{i}" for i in range(gpus)
            ]
    else:
        gpus = 0
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                gpu_names = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
                gpus = len(gpu_names)
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            gpus = 0

    return Capabilities(cpus=cpus, ram_gb=ram_gb, gpus=gpus, gpu_names=gpu_names)


def _auth_headers() -> Dict[str, str]:
    return {"Authorization": f"Bearer {worker_token}"} if worker_token else {}


async def register_worker(client: httpx.AsyncClient) -> bool:
    global worker_id, worker_token
    caps = detect_capabilities()
    form = RegisterForm(name=WORKER_NAME, capabilities=caps)
    try:
        resp = await client.post(
            f"{COORDINATOR_URL}/register",
            json=form.model_dump(),
            headers={"X-API-Key": WORKER_API_KEY},
        )
        resp.raise_for_status()
        data = resp.json()
        worker_id = data["worker_id"]
        worker_token = data["token"]
        print(
            f"Registered worker '{WORKER_NAME}' (id={worker_id}) "
            f"with capabilities: cpus={caps.cpus}, ram_gb={caps.ram_gb}, gpus={caps.gpus}"
        )
        return True
    except Exception as exc:
        print(f"Registration failed: {exc}")
        return False


async def get_task(client: httpx.AsyncClient) -> Optional[dict]:
    try:
        resp = await client.post(
            f"{COORDINATOR_URL}/get-task",
            params={"worker_id": worker_id},
            headers=_auth_headers(),
        )
        if resp.status_code in (401, 404):
            print("Worker session expired or missing; re-registering...")
            await register_worker(client)
            return None
        if resp.status_code == 200:
            data = resp.json()
            if "task" in data:
                return data
        return None
    except Exception as exc:
        print(f"Error polling for task: {exc}")
        return None


async def send_heartbeat(client: httpx.AsyncClient, task_id: Optional[str] = None) -> None:
    try:
        resp = await client.post(
            f"{COORDINATOR_URL}/heartbeat",
            json={"worker_id": worker_id, "task_id": task_id},
            headers=_auth_headers(),
        )
        if resp.status_code >= 400:
            print(f"Heartbeat warning ({resp.status_code}): {resp.text}")
    except Exception as exc:
        print(f"Heartbeat error: {exc}")


async def task_heartbeat_loop(
    client: httpx.AsyncClient,
    task_id: str,
    stop_event: asyncio.Event,
) -> None:
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=HEARTBEAT_INTERVAL_SECONDS)
            break
        except asyncio.TimeoutError:
            await send_heartbeat(client, task_id=task_id)


async def release_task(
    client: httpx.AsyncClient,
    task_id: str,
    success: bool,
    has_result: bool,
    error: Optional[str] = None,
) -> None:
    try:
        resp = await client.post(
            f"{COORDINATOR_URL}/release-task",
            params={"worker_id": worker_id, "task_id": task_id},
            json={
                "success": success,
                "has_result": has_result,
                "error": error,
            },
            headers=_auth_headers(),
        )
        resp.raise_for_status()
    except Exception as exc:
        print(f"Release task error: {exc}")


async def download_file(client: httpx.AsyncClient, url: str, path: str) -> bool:
    try:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(path, "wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=8192):
                    f.write(chunk)
        return True
    except Exception as exc:
        print(f"Download error from {url}: {exc}")
        return False


async def upload_file(client: httpx.AsyncClient, presigned_put_url: str, path: str) -> bool:
    try:
        with open(path, "rb") as f:
            data = f.read()
        resp = await client.put(presigned_put_url, content=data)
        resp.raise_for_status()
        return True
    except Exception as exc:
        print(f"Upload error to {presigned_put_url}: {exc}")
        return False


async def process_task(
    client: httpx.AsyncClient,
    task: dict,
) -> Tuple[bool, bool, Optional[str]]:
    task_id = task["task_id"]
    payload = task["payload"]
    job_type = payload.get("job_type", "unknown")
    params = payload.get("params", {})

    task_dir = os.path.join(WORKER_DATA_DIR, task_id)
    if os.path.exists(task_dir):
        shutil.rmtree(task_dir)
    os.makedirs(task_dir, exist_ok=True)

    print(f"\n--- [TASK {task_id}] Job: {job_type} ---")

    stop_event = asyncio.Event()
    hb_task = asyncio.create_task(task_heartbeat_loop(client, task_id, stop_event))

    try:
        local_input_files: Dict[str, str] = {}
        for name, url in payload.get("input_files", {}).items():
            local_path = os.path.join(task_dir, name)
            if not await download_file(client, url, local_path):
                return False, False, f"Failed to download input '{name}'"
            local_input_files[name] = local_path

        if job_type not in PLUGIN_REGISTRY:
            return False, False, f"Unknown job_type: {job_type}"

        plugin = PLUGIN_REGISTRY[job_type]
        success, local_result_path = await asyncio.to_thread(
            plugin.execute_task,
            local_input_files=local_input_files,
            local_output_dir=task_dir,
            params=params,
        )
        if not success:
            return False, False, f"Plugin {job_type} execution failed"

        has_result = False
        if local_result_path and os.path.exists(local_result_path):
            upload_url = payload.get("output_path")
            if upload_url:
                if not await upload_file(client, upload_url, local_result_path):
                    return False, False, "Failed to upload task result to object storage"
                has_result = True

        return True, has_result, None
    except Exception as exc:
        print(f"  Task execution error: {exc}")
        return False, False, str(exc)
    finally:
        stop_event.set()
        try:
            await hb_task
        except asyncio.CancelledError:
            pass
        shutil.rmtree(task_dir, ignore_errors=True)
        print("--- [TASK COMPLETE] ---\n")


async def main_loop() -> None:
    os.makedirs(WORKER_DATA_DIR, exist_ok=True)
    async with httpx.AsyncClient(timeout=60.0) as client:
        while not await register_worker(client):
            await asyncio.sleep(3)

        while True:
            task_data = await get_task(client)
            if task_data:
                task_object = task_data["task"]
                success, has_result, error = await process_task(client, task_object)
                await release_task(
                    client,
                    task_id=task_object["task_id"],
                    success=success,
                    has_result=has_result,
                    error=error,
                )
                await asyncio.sleep(POLL_INTERVAL_AFTER_TASK)
            else:
                await asyncio.sleep(POLL_INTERVAL_NO_TASK)


if __name__ == "__main__":
    PLUGIN_REGISTRY = discover_plugins()
    print(f"Worker discovered plugins: {list(PLUGIN_REGISTRY.keys())}")
    try:
        asyncio.run(main_loop())
    except KeyboardInterrupt:
        print("Worker stopped.")
