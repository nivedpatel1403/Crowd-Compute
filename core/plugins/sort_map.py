from __future__ import annotations

import os
import shutil
import uuid
from typing import Any, Dict, List, Optional, Tuple

from fastapi import UploadFile

from core.common.schema import BasePlugin, ResourceRequirements, Task, TaskPayload


class SortMapPlugin(BasePlugin):
    """Plugin for the Map step of a distributed text sort."""

    @staticmethod
    def get_job_type() -> str:
        return "sort_map"

    @staticmethod
    def get_ui_schema() -> Optional[Dict[str, Any]]:
        return {
            "job_type": "sort_map",
            "name": "Distributed Sort",
            "description": "Sort large text files using MapReduce across workers",
            "file_label": "Text File (.txt)",
            "params": [
                {
                    "key": "num_chunks",
                    "label": "Number of Chunks",
                    "type": "number",
                    "default": 4,
                    "min": 1,
                    "max": 100,
                }
            ],
        }

    @staticmethod
    def get_requirements(params: Optional[Dict[str, Any]] = None) -> ResourceRequirements:
        return ResourceRequirements(min_cpus=1, min_ram_gb=0.25, requires_gpu=False)

    @staticmethod
    def create_job_tasks(
        job_id: str,
        job_dir: str,
        storage: Any,
        uploaded_file: Optional[UploadFile],
        params: Dict[str, Any],
    ) -> Tuple[List[TaskPayload], Dict[str, Any]]:
        if not uploaded_file:
            raise ValueError("SortMapPlugin requires a file upload.")

        num_chunks = max(1, int(params.get("num_chunks", 4)))

        unsorted_file_path = os.path.join(job_dir, uploaded_file.filename or "UNSORTED.txt")
        try:
            with open(unsorted_file_path, "wb") as buffer:
                shutil.copyfileobj(uploaded_file.file, buffer)
        finally:
            uploaded_file.file.close()

        chunk_file_paths = SortMapPlugin._shard(unsorted_file_path, job_dir, num_chunks)
        if not chunk_file_paths:
            raise ValueError("Uploaded file is empty or could not be sharded.")

        reqs = SortMapPlugin.get_requirements(params)
        task_payloads: List[TaskPayload] = []
        for chunk_path in chunk_file_paths:
            chunk_filename = os.path.basename(chunk_path)
            chunk_key = f"jobs/{job_id}/{chunk_filename}"
            storage.upload_file(chunk_key, chunk_path)

            task_payloads.append(
                TaskPayload(
                    job_type="sort_map",
                    input_files={"data": chunk_key},
                    output_path="sorted_chunk.txt",
                    params={},
                    requirements=reqs,
                )
            )

        initial_job_status: Dict[str, Any] = {
            "job_type": "sort",
            "status": "mapping",
            "total_tasks": len(task_payloads),
            "completed_tasks": 0,
            "map_results": [],
            "results": [],
        }
        return task_payloads, initial_job_status

    @staticmethod
    def execute_task(
        local_input_files: Dict[str, str],
        local_output_dir: str,
        params: Dict[str, Any],
    ) -> Tuple[bool, str]:
        input_file = local_input_files.get("data")
        if not input_file:
            return False, ""

        local_result_path = os.path.join(local_output_dir, "sorted_chunk.txt")
        success = SortMapPlugin._execute_map(input_file, local_result_path)
        return (True, local_result_path) if success else (False, "")

    @staticmethod
    async def on_task_complete(
        task: Task,
        state: Any,
        storage: Any,
        coordinator_base_url: str,
        result_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        job_id = task.job_id
        result_key = (result_meta or {}).get("result_key")
        has_result = bool((result_meta or {}).get("has_result", False))

        def _advance(job: Dict[str, Any]) -> Dict[str, Any]:
            completed = int(job.get("completed_tasks", 0)) + 1
            map_results = list(job.get("map_results", []))
            if has_result and result_key:
                map_results.append(result_key)
            status = "reducing" if completed >= int(job.get("total_tasks", 0)) else "mapping"
            return {
                **job,
                "completed_tasks": completed,
                "map_results": map_results,
                "status": status,
            }

        updated = await state.update_job_status(job_id, _advance)
        if not updated:
            return

        if updated["completed_tasks"] == updated["total_tasks"]:
            reduce_task_id = str(uuid.uuid4())
            reduce_payload = TaskPayload(
                job_type="sort_reduce",
                input_files={
                    f"chunk_{i}": key for i, key in enumerate(updated.get("map_results", []))
                },
                output_path=f"results/{job_id}/{reduce_task_id}/FINAL_SORTED.txt",
                params={},
                requirements=ResourceRequirements(min_cpus=1, min_ram_gb=0.25),
            )
            reduce_task = Task(
                task_id=reduce_task_id,
                job_id=job_id,
                payload=reduce_payload,
            )
            await state.enqueue_task(reduce_task)

    @staticmethod
    def _shard(input_file_path: str, output_dir: str, num_chunks: int) -> List[str]:
        chunk_files: List[str] = []
        try:
            with open(input_file_path, "r", encoding="utf-8", errors="replace") as f:
                total_lines = sum(1 for _ in f)
            if total_lines == 0:
                return []

            effective_chunks = min(num_chunks, total_lines)
            lines_per_chunk = max(1, (total_lines + effective_chunks - 1) // effective_chunks)

            with open(input_file_path, "r", encoding="utf-8", errors="replace") as f_in:
                chunk_index = 0
                lines_written = 0
                chunk_path = os.path.join(output_dir, f"chunk_{chunk_index}.txt")
                chunk_files.append(chunk_path)
                f_out = open(chunk_path, "w", encoding="utf-8", newline="\n")

                try:
                    for line in f_in:
                        f_out.write(line)
                        lines_written += 1
                        if lines_written >= lines_per_chunk and chunk_index < effective_chunks - 1:
                            f_out.close()
                            chunk_index += 1
                            lines_written = 0
                            chunk_path = os.path.join(output_dir, f"chunk_{chunk_index}.txt")
                            chunk_files.append(chunk_path)
                            f_out = open(chunk_path, "w", encoding="utf-8", newline="\n")
                finally:
                    f_out.close()
            return chunk_files
        except Exception as exc:
            print(f"Failed to shard file: {exc}")
            return []

    @staticmethod
    def _execute_map(local_input_path: str, local_output_path: str) -> bool:
        try:
            with open(local_input_path, "r", encoding="utf-8", errors="replace") as f_in:
                lines = [
                    line if line.endswith("\n") else f"{line}\n"
                    for line in f_in
                ]
            lines.sort()
            with open(local_output_path, "w", encoding="utf-8", newline="\n") as f_out:
                f_out.writelines(lines)
            return True
        except Exception:
            return False
