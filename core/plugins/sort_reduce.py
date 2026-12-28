from __future__ import annotations

import heapq
import os
from typing import Any, Dict, List, Optional, Tuple

from fastapi import UploadFile

from core.common.schema import BasePlugin, Task, TaskPayload


class SortReducePlugin(BasePlugin):
    """Plugin for the Reduce step of a distributed text sort."""

    @staticmethod
    def get_job_type() -> str:
        return "sort_reduce"

    @staticmethod
    def create_job_tasks(
        job_id: str,
        job_dir: str,
        storage: Any,
        uploaded_file: Optional[UploadFile],
        params: Dict[str, Any],
    ) -> Tuple[List[TaskPayload], Dict[str, Any]]:
        raise NotImplementedError("SortReducePlugin does not create top-level jobs.")

    @staticmethod
    def execute_task(
        local_input_files: Dict[str, str],
        local_output_dir: str,
        params: Dict[str, Any],
    ) -> Tuple[bool, str]:
        input_chunks = list(local_input_files.values())
        if not input_chunks:
            return False, ""

        local_result_path = os.path.join(local_output_dir, "FINAL_SORTED.txt")
        success = SortReducePlugin._execute_reduce(input_chunks, local_result_path)
        return (True, local_result_path) if success else (False, "")

    @staticmethod
    async def on_task_complete(
        task: Task,
        state: Any,
        storage: Any,
        coordinator_base_url: str,
        result_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        result_key = (result_meta or {}).get("result_key")
        has_result = bool((result_meta or {}).get("has_result", False))

        def _finish(job: Dict[str, Any]) -> Dict[str, Any]:
            results = list(job.get("results", []))
            if has_result and result_key:
                results.append(result_key)
            return {
                **job,
                "status": "completed",
                "results": results,
            }

        await state.update_job_status(task.job_id, _finish)

    @staticmethod
    def _execute_reduce(local_input_files: List[str], local_output_path: str) -> bool:
        open_files = []
        try:
            for f_path in local_input_files:
                open_files.append(open(f_path, "r", encoding="utf-8", errors="replace"))
            with open(local_output_path, "w", encoding="utf-8", newline="\n") as f_out:
                for line in heapq.merge(*open_files):
                    f_out.write(line)
            return True
        except Exception as exc:
            print(f"Sort reduce execution failed: {exc}")
            return False
        finally:
            for f in open_files:
                f.close()
