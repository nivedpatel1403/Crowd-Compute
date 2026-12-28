from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from dotenv import load_dotenv
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response

# Ensure repo root is on sys.path when invoked directly from core/coordinator/
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

load_dotenv()

from core.common.auth import (
    assert_worker_identity,
    issue_worker_jwt,
    require_worker_jwt,
    verify_cluster_api_key,
)
from core.common.plugin_loader import discover_plugins
from core.common.schema import (
    BasePlugin,
    HeartbeatRequest,
    RegisterForm,
    ReleaseTaskRequest,
    Task,
    WorkerInfo,
)
from core.common.state import RedisStateStore
from core.common.storage import InMemoryStorageBackend, MinIOStorageBackend, StorageBackend


def get_coordinator_base_url() -> str:
    return os.environ.get(
        "COORDINATOR_BASE_URL",
        os.environ.get("NOT_TEST_URL", "http://localhost:8000"),
    )


def get_lease_seconds() -> int:
    return int(os.environ.get("TASK_LEASE_SECONDS", "15"))


def get_reaper_interval() -> float:
    return float(os.environ.get("REAPER_INTERVAL_SECONDS", "3"))


def get_worker_offline_seconds() -> int:
    return int(os.environ.get("WORKER_OFFLINE_SECONDS", "30"))


class WSManager:
    """Manages active WebSocket dashboard connections."""

    def __init__(self) -> None:
        self.connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.connections:
            self.connections.remove(websocket)

    async def broadcast(self, event_type: str, data: Dict[str, Any]) -> None:
        if not self.connections:
            return
        payload = {"type": event_type, "data": data}
        stale: List[WebSocket] = []
        for ws in list(self.connections):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


async def _ensure_bucket_with_retry(storage: StorageBackend, retries: int = 10) -> None:
    for attempt in range(retries):
        try:
            await asyncio.to_thread(storage.ensure_bucket)
            return
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"Waiting for object storage ({attempt + 1}/{retries}): {exc}")
            await asyncio.sleep(1.5)


async def _lease_reaper_loop(app: FastAPI) -> None:
    """Periodically scan assigned tasks for expired leases and stale workers."""
    while True:
        try:
            await asyncio.sleep(get_reaper_interval())
            state: RedisStateStore = app.state.state_store
            summary = await state.reap_expired_leases(
                worker_offline_seconds=get_worker_offline_seconds()
            )
            if (
                summary["requeued_tasks"]
                or summary["failed_tasks"]
                or summary["offline_workers"]
            ):
                print(f"[LeaseReaper] {summary}")
                await broadcast_snapshot(app, event_type="reaper_update")
        except asyncio.CancelledError:
            break
        except Exception as exc:
            print(f"[LeaseReaper] Error: {exc}")


async def broadcast_snapshot(app: FastAPI, event_type: str = "state_update") -> None:
    ws_manager: WSManager = app.state.ws_manager
    if not ws_manager.connections:
        return
    state: RedisStateStore = app.state.state_store
    snapshot = await state.get_snapshot()
    snapshot["plugins"] = _serialize_plugins(app.state.plugins)
    await ws_manager.broadcast(event_type, snapshot)


def _serialize_plugins(plugins: Dict[str, Type[BasePlugin]]) -> Dict[str, Any]:
    schemas: Dict[str, Any] = {}
    for job_type, plugin_cls in plugins.items():
        ui_schema = plugin_cls.get_ui_schema()
        if ui_schema is not None:
            schemas[job_type] = ui_schema
    return schemas


@asynccontextmanager
async def lifespan(app: FastAPI):
    owns_state = not getattr(app.state, "state_store", None)
    if owns_state:
        app.state.state_store = RedisStateStore.from_url()

    if not getattr(app.state, "storage", None):
        app.state.storage = MinIOStorageBackend.from_env()

    if not getattr(app.state, "ws_manager", None):
        app.state.ws_manager = WSManager()

    if not getattr(app.state, "plugins", None):
        app.state.plugins = discover_plugins()

    await _ensure_bucket_with_retry(app.state.storage)

    reaper_task = asyncio.create_task(_lease_reaper_loop(app))
    print(f"Coordinator started with plugins: {list(app.state.plugins.keys())}")
    try:
        yield
    finally:
        reaper_task.cancel()
        try:
            await reaper_task
        except asyncio.CancelledError:
            pass
        if owns_state:
            await app.state.state_store.close()


app = FastAPI(title="CrowdCompute Coordinator", lifespan=lifespan)

cors_origins = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:3000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root(request: Request):
    plugins = getattr(request.app.state, "plugins", {})
    return {
        "message": "CrowdCompute Coordinator Running...",
        "plugins": list(plugins.keys()),
    }


@app.get("/plugins")
def get_plugins(request: Request):
    plugins: Dict[str, Type[BasePlugin]] = request.app.state.plugins
    return {"plugins": _serialize_plugins(plugins)}


@app.get("/workers")
async def get_workers(request: Request):
    state: RedisStateStore = request.app.state.state_store
    return {"workers": await state.list_workers()}


@app.post("/register")
async def register_worker(
    data: RegisterForm,
    request: Request,
    _: str = Depends(verify_cluster_api_key),
):
    state: RedisStateStore = request.app.state.state_store
    worker_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    worker = WorkerInfo(
        worker_id=worker_id,
        name=data.name,
        capabilities=data.capabilities,
        status="online",
        active_task_id=None,
        registered_at=now,
        last_heartbeat=now,
    )
    await state.register_worker(worker)
    token = issue_worker_jwt(worker_id)
    await broadcast_snapshot(request.app, event_type="worker_registered")
    return {
        "worker_id": worker_id,
        "status": "registered",
        "token": token,
    }


@app.post("/get-task")
async def assign_task(
    worker_id: str,
    request: Request,
    claims: Dict[str, Any] = Depends(require_worker_jwt),
):
    assert_worker_identity(claims, worker_id)
    state: RedisStateStore = request.app.state.state_store
    storage: StorageBackend = request.app.state.storage

    status_code, task, lease_expires = await state.claim_next_task(
        worker_id=worker_id,
        lease_seconds=get_lease_seconds(),
    )

    if status_code == "worker_not_found":
        raise HTTPException(status_code=404, detail="Worker not found")
    if status_code == "empty":
        return {"message": "No tasks available."}
    if status_code == "incompatible":
        return {"message": "No compatible tasks available."}

    assert task is not None and lease_expires is not None
    worker_task = task.model_copy(deep=True)
    worker_task.payload.input_files = {
        name: storage.generate_presigned_get(obj_key, public=False)
        for name, obj_key in task.payload.input_files.items()
    }
    worker_task.payload.output_path = storage.generate_presigned_put(task.payload.output_path)

    await broadcast_snapshot(request.app, event_type="task_assigned")
    return {
        "task": worker_task,
        "lease_expires": lease_expires.isoformat(),
    }


@app.post("/heartbeat")
async def heartbeat(
    body: HeartbeatRequest,
    request: Request,
    claims: Dict[str, Any] = Depends(require_worker_jwt),
):
    assert_worker_identity(claims, body.worker_id)
    state: RedisStateStore = request.app.state.state_store

    status_code, new_expires = await state.extend_lease(
        worker_id=body.worker_id,
        task_id=body.task_id,
        lease_seconds=get_lease_seconds(),
    )
    if status_code == "worker_not_found":
        raise HTTPException(status_code=404, detail="Worker not found")
    if status_code == "task_not_found":
        raise HTTPException(status_code=404, detail="Task not found or lease already expired")
    if status_code == "forbidden":
        raise HTTPException(status_code=403, detail="Worker does not own this task")

    return {
        "status": "ok",
        "lease_expires": new_expires.isoformat() if new_expires else None,
    }


@app.post("/release-task")
async def release_task(
    worker_id: str,
    task_id: str,
    request: Request,
    body: Optional[ReleaseTaskRequest] = Body(default=None),
    claims: Dict[str, Any] = Depends(require_worker_jwt),
):
    assert_worker_identity(claims, worker_id)
    state: RedisStateStore = request.app.state.state_store
    storage: StorageBackend = request.app.state.storage
    plugins: Dict[str, Type[BasePlugin]] = request.app.state.plugins

    status_code, task = await state.release_assigned_task(worker_id=worker_id, task_id=task_id)
    if status_code == "task_not_found":
        raise HTTPException(status_code=404, detail="Task not found or already released")
    if status_code == "forbidden":
        raise HTTPException(status_code=403, detail="Worker not authorized to release this task")

    assert task is not None
    plugin = plugins.get(task.payload.job_type)
    release_info = body or ReleaseTaskRequest(success=True, has_result=False)

    if not release_info.success:
        requeued, updated_task = await state.requeue_task(task)
        if not requeued and plugin is not None:
            await plugin.on_task_failed(updated_task, state, error=release_info.error)
    elif plugin is not None:
        result_key = task.payload.output_path
        has_result = bool(release_info.has_result) and storage.object_exists(result_key)
        await plugin.on_task_complete(
            task=task,
            state=state,
            storage=storage,
            coordinator_base_url=get_coordinator_base_url(),
            result_meta={
                "has_result": has_result,
                "result_key": result_key,
                "metrics": release_info.metrics,
            },
        )

    await broadcast_snapshot(request.app, event_type="task_released")
    return {"message": f"Task {task_id} released successfully."}


@app.get("/tasks")
async def get_all_tasks(request: Request):
    state: RedisStateStore = request.app.state.state_store
    return await state.get_snapshot()


@app.post("/submit-job/{job_type}")
async def submit_job(
    job_type: str,
    request: Request,
    file: UploadFile = File(...),
):
    plugins: Dict[str, Type[BasePlugin]] = request.app.state.plugins
    if job_type not in plugins:
        raise HTTPException(status_code=404, detail=f"Job type '{job_type}' not found.")

    plugin = plugins[job_type]
    state: RedisStateStore = request.app.state.state_store
    storage: StorageBackend = request.app.state.storage

    try:
        form_data = await request.form()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid form data: {exc}")

    params: Dict[str, Any] = {
        key: value for key, value in form_data.items() if key != "file"
    }

    job_id = f"{job_type}_{str(uuid.uuid4())[:8]}"

    try:
        with tempfile.TemporaryDirectory(prefix=f"cc_{job_id}_") as job_dir:
            task_payloads, initial_status = plugin.create_job_tasks(
                job_id=job_id,
                job_dir=job_dir,
                storage=storage,
                uploaded_file=file,
                params=params,
            )

        tasks: List[Task] = []
        for payload in task_payloads:
            task_id = str(uuid.uuid4())
            suffix = payload.output_path.lstrip("/") if payload.output_path else "result.dat"
            if not suffix.startswith(f"results/{job_id}/"):
                payload.output_path = f"results/{job_id}/{task_id}/{suffix}"
            tasks.append(Task(task_id=task_id, job_id=job_id, payload=payload))

        await state.create_job(job_id=job_id, initial_status=initial_status, tasks=tasks)
        await broadcast_snapshot(request.app, event_type="job_submitted")
        return {
            "message": "Job submitted successfully",
            "job_id": job_id,
            "tasks_created": len(tasks),
        }
    except NotImplementedError:
        raise HTTPException(
            status_code=400,
            detail=f"Plugin '{job_type}' does not support job creation via file upload.",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to create job: {exc}")


@app.get("/download/{object_key:path}")
async def download_object(object_key: str, request: Request):
    storage: StorageBackend = request.app.state.storage
    if not storage.object_exists(object_key):
        raise HTTPException(status_code=404, detail="Object not found")

    if isinstance(storage, InMemoryStorageBackend):
        data = storage.download_bytes(object_key)
        filename = object_key.split("/")[-1]
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    presigned_url = storage.generate_presigned_get(object_key, public=True)
    return RedirectResponse(url=presigned_url, status_code=307)


@app.put("/storage/presigned-put/{object_key:path}")
async def in_memory_presigned_put(object_key: str, request: Request):
    """Test-only PUT handler when InMemoryStorageBackend is active."""
    storage: StorageBackend = request.app.state.storage
    if not isinstance(storage, InMemoryStorageBackend):
        raise HTTPException(status_code=404, detail="Direct upload endpoint disabled with MinIO")
    body = await request.body()
    storage.upload_bytes(object_key, body)
    return {"status": "uploaded", "key": object_key}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    ws_manager: WSManager = websocket.app.state.ws_manager
    state: RedisStateStore = websocket.app.state.state_store
    await ws_manager.connect(websocket)
    try:
        snapshot = await state.get_snapshot()
        snapshot["plugins"] = _serialize_plugins(websocket.app.state.plugins)
        await websocket.send_json({"type": "snapshot", "data": snapshot})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)
