from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import redis.asyncio as aioredis
from redis.exceptions import WatchError

from core.common.schema import (
    Capabilities,
    ResourceRequirements,
    Task,
    WorkerInfo,
)

WORKERS_KEY = "cc:workers"
TASKS_KEY = "cc:tasks"
QUEUE_KEY = "cc:tasks_queue"
ASSIGNED_KEY = "cc:assigned_tasks"
JOB_IDS_KEY = "cc:job_ids"


def _job_key(job_id: str) -> str:
    return f"cc:job:{job_id}"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utc_now().isoformat()


def capabilities_match(caps: Capabilities, req: ResourceRequirements) -> bool:
    """Return True if worker capabilities satisfy task resource requirements."""
    if caps.cpus < req.min_cpus:
        return False
    if caps.ram_gb < req.min_ram_gb:
        return False
    if req.requires_gpu and caps.gpus < max(1, req.min_gpus):
        return False
    if caps.gpus < req.min_gpus:
        return False
    return True


class RedisStateStore:
    """Async Redis-backed control plane state store."""

    def __init__(self, client: aioredis.Redis):
        self.client = client

    @classmethod
    def from_url(cls, redis_url: Optional[str] = None) -> "RedisStateStore":
        url = redis_url or os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        client = aioredis.from_url(url, decode_responses=True)
        return cls(client)

    async def ping(self) -> bool:
        return bool(await self.client.ping())

    async def close(self) -> None:
        await self.client.aclose()

    # --- Workers ---

    async def register_worker(self, worker: WorkerInfo) -> WorkerInfo:
        await self.client.hset(WORKERS_KEY, worker.worker_id, worker.model_dump_json())
        return worker

    async def get_worker(self, worker_id: str) -> Optional[WorkerInfo]:
        raw = await self.client.hget(WORKERS_KEY, worker_id)
        if not raw:
            return None
        return WorkerInfo.model_validate_json(raw)

    async def list_workers(self) -> Dict[str, Dict[str, Any]]:
        raw_map = await self.client.hgetall(WORKERS_KEY)
        return {wid: json.loads(raw) for wid, raw in raw_map.items()}

    async def touch_worker(
        self,
        worker_id: str,
        status: str = "online",
        active_task_id: Optional[str] = None,
        clear_active_task: bool = False,
    ) -> Optional[WorkerInfo]:
        raw = await self.client.hget(WORKERS_KEY, worker_id)
        if not raw:
            return None
        worker = WorkerInfo.model_validate_json(raw)
        worker.last_heartbeat = _iso_now()
        worker.status = status
        if clear_active_task:
            worker.active_task_id = None
        elif active_task_id is not None:
            worker.active_task_id = active_task_id
        await self.client.hset(WORKERS_KEY, worker_id, worker.model_dump_json())
        return worker

    # --- Jobs ---

    async def create_job(
        self,
        job_id: str,
        initial_status: Dict[str, Any],
        tasks: List[Task],
    ) -> None:
        now = _iso_now()
        status_doc = {
            **initial_status,
            "created_at": initial_status.get("created_at", now),
            "updated_at": now,
        }
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.set(_job_key(job_id), json.dumps(status_doc))
            pipe.rpush(JOB_IDS_KEY, job_id)
            for task in tasks:
                pipe.hset(TASKS_KEY, task.task_id, task.model_dump_json())
                pipe.rpush(QUEUE_KEY, task.task_id)
            await pipe.execute()

    async def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        raw = await self.client.get(_job_key(job_id))
        return json.loads(raw) if raw else None

    async def list_jobs(self) -> Dict[str, Dict[str, Any]]:
        job_ids = await self.client.lrange(JOB_IDS_KEY, 0, -1)
        if not job_ids:
            return {}
        raw_jobs = await self.client.mget([_job_key(jid) for jid in job_ids])
        jobs: Dict[str, Dict[str, Any]] = {}
        for jid, raw in zip(job_ids, raw_jobs):
            if raw:
                jobs[jid] = json.loads(raw)
        return jobs

    async def update_job_status(
        self,
        job_id: str,
        mutator: Callable[[Dict[str, Any]], Dict[str, Any]],
        max_attempts: int = 20,
    ) -> Optional[Dict[str, Any]]:
        """Atomically update a job status document using Redis WATCH/MULTI."""
        key = _job_key(job_id)
        for _ in range(max_attempts):
            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return None
                    current = json.loads(raw)
                    updated = mutator(dict(current))
                    updated["updated_at"] = _iso_now()
                    pipe.multi()
                    pipe.set(key, json.dumps(updated))
                    await pipe.execute()
                    return updated
                except WatchError:
                    continue
        raise RuntimeError(f"Failed to update job {job_id} after {max_attempts} optimistic retries")

    # --- Tasks & Scheduling ---

    async def enqueue_task(self, task: Task, front: bool = False) -> None:
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.hset(TASKS_KEY, task.task_id, task.model_dump_json())
            if front:
                pipe.lpush(QUEUE_KEY, task.task_id)
            else:
                pipe.rpush(QUEUE_KEY, task.task_id)
            await pipe.execute()

    async def get_task(self, task_id: str) -> Optional[Task]:
        raw = await self.client.hget(TASKS_KEY, task_id)
        return Task.model_validate_json(raw) if raw else None

    async def claim_next_task(
        self,
        worker_id: str,
        lease_seconds: int,
        max_attempts: int = 20,
    ) -> Tuple[str, Optional[Task], Optional[datetime]]:
        """
        Atomically find and claim the first queued task compatible with worker's capabilities.
        Returns (status_code, task, lease_expires) where status_code is one of:
        'ok', 'empty', 'incompatible', 'worker_not_found'.
        """
        worker = await self.get_worker(worker_id)
        if not worker:
            return "worker_not_found", None, None

        for _ in range(max_attempts):
            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(QUEUE_KEY)
                    queued_ids = await pipe.lrange(QUEUE_KEY, 0, -1)
                    if not queued_ids:
                        await pipe.unwatch()
                        await self.touch_worker(worker_id, status="online", clear_active_task=True)
                        return "empty", None, None

                    raw_tasks = await pipe.hmget(TASKS_KEY, queued_ids)
                    matched_task: Optional[Task] = None
                    for raw_task in raw_tasks:
                        if not raw_task:
                            continue
                        candidate = Task.model_validate_json(raw_task)
                        if capabilities_match(worker.capabilities, candidate.payload.requirements):
                            matched_task = candidate
                            break

                    if not matched_task:
                        await pipe.unwatch()
                        await self.touch_worker(worker_id, status="online", clear_active_task=True)
                        return "incompatible", None, None

                    now = _utc_now()
                    lease_expires = now + timedelta(seconds=lease_seconds)
                    assigned_record = {
                        "task_id": matched_task.task_id,
                        "job_id": matched_task.job_id,
                        "worker_id": worker_id,
                        "assigned_at": now.isoformat(),
                        "lease_expires": lease_expires.isoformat(),
                        "task": matched_task.model_dump(),
                    }
                    worker.last_heartbeat = now.isoformat()
                    worker.status = "busy"
                    worker.active_task_id = matched_task.task_id

                    pipe.multi()
                    pipe.lrem(QUEUE_KEY, 1, matched_task.task_id)
                    pipe.hset(ASSIGNED_KEY, matched_task.task_id, json.dumps(assigned_record))
                    pipe.hset(WORKERS_KEY, worker_id, worker.model_dump_json())
                    await pipe.execute()
                    return "ok", matched_task, lease_expires
                except WatchError:
                    continue

        raise RuntimeError("Failed to claim task due to concurrent queue contention")

    async def extend_lease(
        self,
        worker_id: str,
        task_id: Optional[str],
        lease_seconds: int,
    ) -> Tuple[str, Optional[datetime]]:
        """
        Extend worker heartbeat and optionally an assigned task's lease.
        Returns (status, new_lease_expires) where status in {'ok', 'worker_not_found', 'task_not_found', 'forbidden'}.
        """
        worker = await self.get_worker(worker_id)
        if not worker:
            return "worker_not_found", None

        if not task_id:
            await self.touch_worker(worker_id, status="online")
            return "ok", None

        for _ in range(10):
            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(ASSIGNED_KEY)
                    raw_assigned = await pipe.hget(ASSIGNED_KEY, task_id)
                    if not raw_assigned:
                        await pipe.unwatch()
                        return "task_not_found", None
                    record = json.loads(raw_assigned)
                    if record.get("worker_id") != worker_id:
                        await pipe.unwatch()
                        return "forbidden", None

                    now = _utc_now()
                    new_expires = now + timedelta(seconds=lease_seconds)
                    record["lease_expires"] = new_expires.isoformat()
                    worker.last_heartbeat = now.isoformat()
                    worker.status = "busy"
                    worker.active_task_id = task_id

                    pipe.multi()
                    pipe.hset(ASSIGNED_KEY, task_id, json.dumps(record))
                    pipe.hset(WORKERS_KEY, worker_id, worker.model_dump_json())
                    await pipe.execute()
                    return "ok", new_expires
                except WatchError:
                    continue

        return "task_not_found", None

    async def release_assigned_task(
        self,
        worker_id: str,
        task_id: str,
    ) -> Tuple[str, Optional[Task]]:
        """
        Atomically remove an assigned task if owned by worker_id.
        Returns (status, Task) where status in {'ok', 'task_not_found', 'forbidden'}.
        """
        for _ in range(10):
            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(ASSIGNED_KEY)
                    raw_assigned = await pipe.hget(ASSIGNED_KEY, task_id)
                    if not raw_assigned:
                        await pipe.unwatch()
                        return "task_not_found", None
                    record = json.loads(raw_assigned)
                    if record.get("worker_id") != worker_id:
                        await pipe.unwatch()
                        return "forbidden", None

                    task = Task.model_validate(record["task"])
                    pipe.multi()
                    pipe.hdel(ASSIGNED_KEY, task_id)
                    await pipe.execute()
                    await self.touch_worker(worker_id, status="online", clear_active_task=True)
                    return "ok", task
                except WatchError:
                    continue
        return "task_not_found", None

    async def requeue_task(self, task: Task) -> Tuple[bool, Task]:
        """
        Increment attempts and re-queue task at the front if under max_retries.
        Returns (requeued, updated_task).
        """
        task.attempts += 1
        if task.attempts > task.max_retries:
            return False, task
        await self.enqueue_task(task, front=True)
        return True, task

    async def cancel_job_tasks(self, job_id: str) -> int:
        """Remove all queued tasks belonging to job_id (e.g. Hashcat kill switch)."""
        cancelled = 0
        for _ in range(15):
            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(QUEUE_KEY)
                    queued_ids = await pipe.lrange(QUEUE_KEY, 0, -1)
                    if not queued_ids:
                        await pipe.unwatch()
                        return 0
                    raw_tasks = await pipe.hmget(TASKS_KEY, queued_ids)
                    to_remove: List[str] = []
                    for tid, raw in zip(queued_ids, raw_tasks):
                        if not raw:
                            continue
                        task = Task.model_validate_json(raw)
                        if task.job_id == job_id:
                            to_remove.append(tid)
                    if not to_remove:
                        await pipe.unwatch()
                        return 0
                    pipe.multi()
                    for tid in to_remove:
                        pipe.lrem(QUEUE_KEY, 1, tid)
                    await pipe.execute()
                    cancelled = len(to_remove)
                    return cancelled
                except WatchError:
                    continue
        return cancelled

    async def reap_expired_leases(
        self,
        worker_offline_seconds: int = 30,
    ) -> Dict[str, List[str]]:
        """
        Scan assigned tasks for expired leases, re-queuing or failing them,
        and mark stale workers as offline.
        """
        now = _utc_now()
        requeued: List[str] = []
        failed_tasks: List[Task] = []
        offline_workers: List[str] = []

        raw_assigned = await self.client.hgetall(ASSIGNED_KEY)
        for task_id, raw_record in raw_assigned.items():
            record = json.loads(raw_record)
            lease_expires = datetime.fromisoformat(record["lease_expires"])
            if lease_expires.tzinfo is None:
                lease_expires = lease_expires.replace(tzinfo=timezone.utc)
            if now <= lease_expires:
                continue

            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(ASSIGNED_KEY, QUEUE_KEY)
                    current_raw = await pipe.hget(ASSIGNED_KEY, task_id)
                    if not current_raw:
                        await pipe.unwatch()
                        continue
                    current_record = json.loads(current_raw)
                    current_expires = datetime.fromisoformat(current_record["lease_expires"])
                    if current_expires.tzinfo is None:
                        current_expires = current_expires.replace(tzinfo=timezone.utc)
                    if now <= current_expires:
                        await pipe.unwatch()
                        continue

                    task = Task.model_validate(current_record["task"])
                    task.attempts += 1
                    pipe.multi()
                    pipe.hdel(ASSIGNED_KEY, task_id)
                    if task.attempts <= task.max_retries:
                        pipe.hset(TASKS_KEY, task_id, task.model_dump_json())
                        pipe.lpush(QUEUE_KEY, task_id)
                        await pipe.execute()
                        requeued.append(task_id)
                    else:
                        await pipe.execute()
                        failed_tasks.append(task)
                except WatchError:
                    continue

        for task in failed_tasks:
            await self.update_job_status(
                task.job_id,
                lambda job: {
                    **job,
                    "status": "failed",
                    "error": f"Task {task.task_id} exceeded max_retries ({task.max_retries}) after lease expiration",
                },
            )

        # Mark stale workers offline
        raw_workers = await self.client.hgetall(WORKERS_KEY)
        for wid, raw_w in raw_workers.items():
            worker = WorkerInfo.model_validate_json(raw_w)
            last_hb = datetime.fromisoformat(worker.last_heartbeat)
            if last_hb.tzinfo is None:
                last_hb = last_hb.replace(tzinfo=timezone.utc)
            if (now - last_hb).total_seconds() > worker_offline_seconds and worker.status != "offline":
                worker.status = "offline"
                worker.active_task_id = None
                await self.client.hset(WORKERS_KEY, wid, worker.model_dump_json())
                offline_workers.append(wid)

        return {
            "requeued_tasks": requeued,
            "failed_tasks": [t.task_id for t in failed_tasks],
            "offline_workers": offline_workers,
        }

    async def get_snapshot(self) -> Dict[str, Any]:
        queued_ids = await self.client.lrange(QUEUE_KEY, 0, -1)
        queued_tasks: Dict[str, Any] = {}
        if queued_ids:
            raw_q = await self.client.hmget(TASKS_KEY, queued_ids)
            for tid, raw in zip(queued_ids, raw_q):
                if raw:
                    queued_tasks[tid] = json.loads(raw)

        raw_assigned = await self.client.hgetall(ASSIGNED_KEY)
        assigned_tasks = {tid: json.loads(raw) for tid, raw in raw_assigned.items()}

        jobs = await self.list_jobs()
        workers = await self.list_workers()

        return {
            "queued_tasks_count": len(queued_tasks),
            "assigned_tasks_count": len(assigned_tasks),
            "queued_tasks": queued_tasks,
            "assigned_tasks": assigned_tasks,
            "job_status": jobs,
            "workers": workers,
        }
