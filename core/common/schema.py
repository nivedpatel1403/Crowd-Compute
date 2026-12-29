from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from fastapi import UploadFile
from pydantic import BaseModel, Field


class Capabilities(BaseModel):
    """Hardware capabilities reported by a worker node."""

    cpus: int
    ram_gb: float = Field(alias="ram_gb")
    gpus: int
    gpu_names: List[str] = Field(default_factory=list)


class ResourceRequirements(BaseModel):
    """Minimum hardware requirements declared by a task or plugin."""

    min_cpus: int = 1
    min_ram_gb: float = 0.0
    requires_gpu: bool = False
    min_gpus: int = 0


class RegisterForm(BaseModel):
    """Payload sent by a worker when registering with the coordinator."""

    name: str
    capabilities: Capabilities


class WorkerInfo(BaseModel):
    """Tracked worker state stored in Redis."""

    worker_id: str
    name: str
    capabilities: Capabilities
    status: str = "online"
    active_task_id: Optional[str] = None
    registered_at: str
    last_heartbeat: str


class TaskPayload(BaseModel):
    """Execution payload for a single distributed task."""

    job_type: str
    input_files: Dict[str, str]
    output_path: str
    params: Dict[str, Any] = Field(default_factory=dict)
    requirements: ResourceRequirements = Field(default_factory=ResourceRequirements)


class Task(BaseModel):
    """Canonical task unit queued, leased, and completed by workers."""

    task_id: str
    job_id: str
    payload: TaskPayload
    attempts: int = 0
    max_retries: int = 3


class HeartbeatRequest(BaseModel):
    """Heartbeat payload sent by workers to keep registration and task leases alive."""

    worker_id: str
    task_id: Optional[str] = None


class ReleaseTaskRequest(BaseModel):
    """Optional completion metadata sent by a worker on /release-task."""

    success: bool = True
    has_result: bool = False
    error: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None


class BasePlugin(ABC):
    """Abstract base class for CrowdCompute job plugins."""

    @staticmethod
    @abstractmethod
    def get_job_type() -> str:
        pass

    @staticmethod
    def get_ui_schema() -> Optional[Dict[str, Any]]:
        """Return UI form schema for user-submittable plugins, or None for internal plugins."""
        return None

    @staticmethod
    def get_requirements(params: Optional[Dict[str, Any]] = None) -> ResourceRequirements:
        """Return resource requirements for tasks created by this plugin."""
        return ResourceRequirements()

    @staticmethod
    @abstractmethod
    def create_job_tasks(
        job_id: str,
        job_dir: str,
        storage: Any,
        uploaded_file: Optional[UploadFile],
        params: Dict[str, Any],
    ) -> Tuple[List[TaskPayload], Dict[str, Any]]:
        pass

    @staticmethod
    @abstractmethod
    def execute_task(
        local_input_files: Dict[str, str],
        local_output_dir: str,
        params: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Execute a single task on a worker and return (success, local_result_path)."""
        pass

    @staticmethod
    @abstractmethod
    async def on_task_complete(
        task: Task,
        state: Any,
        storage: Any,
        coordinator_base_url: str,
        result_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        pass

    @staticmethod
    async def on_task_failed(
        task: Task,
        state: Any,
        error: Optional[str] = None,
    ) -> None:
        """Handle permanent task failure after retries are exhausted."""
        await state.update_job_status(
            task.job_id,
            lambda job: {
                **job,
                "status": "failed",
                "error": error or "Task failed after maximum retries",
            },
        )
