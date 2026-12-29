from __future__ import annotations

import io
import os
import re
import shutil
import tarfile
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from fastapi import UploadFile

from core.common.schema import BasePlugin, ResourceRequirements, Task, TaskPayload

if TYPE_CHECKING:
    import docker
    from docker.errors import ImageNotFound as DockerImageNotFound
else:
    try:
        import docker
        from docker.errors import ImageNotFound as DockerImageNotFound
    except ImportError:
        docker = None

        class DockerImageNotFound(Exception):  # type: ignore
            pass


_HASH_RE = re.compile(r"^[A-Za-z0-9$./:+_-]{1,256}$")
_MODE_RE = re.compile(r"^\d{1,6}$")


def _validate_hash_inputs(target_hash: Optional[str], hash_mode: Any) -> Tuple[str, str]:
    if not target_hash or not _HASH_RE.fullmatch(target_hash.strip()):
        raise ValueError("Invalid target_hash format")
    mode_str = str(hash_mode).strip()
    if not _MODE_RE.fullmatch(mode_str):
        raise ValueError("Invalid hash_mode; must be numeric")
    return target_hash.strip(), mode_str


def parse_cracked_password(raw_output: str, target_hash: Optional[str] = None) -> str:
    """Extract only the password from hashcat output by stripping '<target_hash>:' case-insensitively."""
    prefix = f"{target_hash.strip()}:" if target_hash else None
    prefix_lower = prefix.lower() if prefix else None

    for line in raw_output.splitlines():
        cleaned = line.rstrip("\r\n")
        if not cleaned:
            continue
        if prefix_lower and cleaned.lower().startswith(prefix_lower):
            return cleaned[len(prefix_lower) :]
        if ":" in cleaned:
            return cleaned.split(":", 1)[1]
        return cleaned
    return ""


class HashcatPlugin(BasePlugin):
    """Plugin for distributed password cracking using hardened DooD Hashcat containers."""

    @staticmethod
    def get_job_type() -> str:
        return "hashcat_crack"

    @staticmethod
    def get_ui_schema() -> Optional[Dict[str, Any]]:
        return {
            "job_type": "hashcat_crack",
            "name": "Password Cracking",
            "description": "Crack password hashes using distributed Hashcat containers",
            "file_label": "Wordlist (.txt)",
            "params": [
                {
                    "key": "target_hash",
                    "label": "Target Hash",
                    "type": "text",
                    "required": True,
                },
                {
                    "key": "hash_mode",
                    "label": "Hash Mode",
                    "type": "text",
                    "default": "0",
                },
                {
                    "key": "num_chunks",
                    "label": "Number of Chunks",
                    "type": "number",
                    "default": 5,
                    "min": 1,
                    "max": 100,
                },
                {
                    "key": "requires_gpu",
                    "label": "Require GPU Workers",
                    "type": "boolean",
                    "default": False,
                },
            ],
        }

    @staticmethod
    def get_requirements(params: Optional[Dict[str, Any]] = None) -> ResourceRequirements:
        params = params or {}
        req_gpu = str(params.get("requires_gpu", "false")).lower() in {"1", "true", "yes"}
        return ResourceRequirements(
            min_cpus=1,
            min_ram_gb=0.5,
            requires_gpu=req_gpu,
            min_gpus=1 if req_gpu else 0,
        )

    @staticmethod
    def create_job_tasks(
        job_id: str,
        job_dir: str,
        storage: Any,
        uploaded_file: Optional[UploadFile],
        params: Dict[str, Any],
    ) -> Tuple[List[TaskPayload], Dict[str, Any]]:
        if not uploaded_file:
            raise ValueError("Hashcat job requires a wordlist file upload.")

        target_hash, hash_mode = _validate_hash_inputs(
            params.get("target_hash"),
            params.get("hash_mode", "0"),
        )
        num_chunks = max(1, int(params.get("num_chunks", 5)))

        wordlist_path = os.path.join(job_dir, "wordlist.txt")
        try:
            with open(wordlist_path, "wb") as buffer:
                shutil.copyfileobj(uploaded_file.file, buffer)
        finally:
            uploaded_file.file.close()

        chunk_paths = HashcatPlugin._shard_wordlist(wordlist_path, job_dir, num_chunks)
        if not chunk_paths:
            raise ValueError("Wordlist is empty or could not be sharded.")

        reqs = HashcatPlugin.get_requirements(params)
        task_payloads: List[TaskPayload] = []
        for chunk_path in chunk_paths:
            chunk_filename = os.path.basename(chunk_path)
            chunk_key = f"jobs/{job_id}/{chunk_filename}"
            storage.upload_file(chunk_key, chunk_path)

            task_payloads.append(
                TaskPayload(
                    job_type="hashcat_crack",
                    input_files={"wordlist_chunk": chunk_key},
                    output_path="cracked.txt",
                    params={
                        "target_hash": target_hash,
                        "hash_mode": hash_mode,
                    },
                    requirements=reqs,
                )
            )

        initial_status: Dict[str, Any] = {
            "job_type": "hashcat",
            "status": "running",
            "cracked_password": None,
            "total_tasks": len(task_payloads),
            "completed_tasks": 0,
            "map_results": [],
            "results": [],
        }
        return task_payloads, initial_status

    @staticmethod
    def execute_task(
        local_input_files: Dict[str, str],
        local_output_dir: str,
        params: Dict[str, Any],
    ) -> Tuple[bool, str]:
        if not docker:
            print("Error: Docker SDK not installed on this worker.")
            return False, ""

        wordlist_path = local_input_files.get("wordlist_chunk")
        if not wordlist_path:
            return False, ""

        target_hash, hash_mode = _validate_hash_inputs(
            params.get("target_hash"),
            params.get("hash_mode", "0"),
        )

        mem_limit = os.environ.get("DOOD_MEM_LIMIT", "1g")
        nano_cpus = int(float(os.environ.get("DOOD_CPUS", "2")) * 1_000_000_000)
        pids_limit = int(os.environ.get("DOOD_PIDS_LIMIT", "128"))

        container = None
        try:
            client = docker.from_env()
            image_name = os.environ.get("HASHCAT_IMAGE", "crowd-hashcat-cpu:latest")

            try:
                client.images.get(image_name)
            except DockerImageNotFound:
                print(f"[DooD] ERROR: Image '{image_name}' not found. Run ./build_images.sh")
                return False, ""

            session_id = f"sess_{uuid.uuid4().hex[:8]}"
            container_name = f"hashcat_worker_{uuid.uuid4().hex[:8]}"

            cmd_args = [
                "-m",
                hash_mode,
                "-a",
                "0",
                "-D",
                "1,2",
                "--force",
                "-O",
                "--self-test-disable",
                "--session",
                session_id,
                "--outfile",
                "/root/result.txt",
                "--potfile-disable",
                target_hash,
                "/root/wordlist.txt",
            ]

            container = client.containers.create(
                image=image_name,
                entrypoint=["hashcat"],
                command=cmd_args,
                name=container_name,
                detach=True,
                privileged=False,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges:true"],
                network_disabled=True,
                mem_limit=mem_limit,
                memswap_limit=mem_limit,
                nano_cpus=nano_cpus,
                pids_limit=pids_limit,
                volumes={
                    "crowdcompute_hashcat_cache": {
                        "bind": "/root/.hashcat",
                        "mode": "rw",
                    }
                },
            )

            with open(wordlist_path, "rb") as f:
                data = f.read()

            tar_stream = io.BytesIO()
            with tarfile.open(fileobj=tar_stream, mode="w") as tar:
                tar_info = tarfile.TarInfo(name="wordlist.txt")
                tar_info.size = len(data)
                tar.addfile(tar_info, io.BytesIO(data))
            tar_stream.seek(0)
            container.put_archive("/root/", tar_stream)

            container.start()
            container.wait()

            cracked_content = None
            try:
                bits, _ = container.get_archive("/root/result.txt")
                file_obj = io.BytesIO()
                for chunk in bits:
                    file_obj.write(chunk)
                file_obj.seek(0)
                with tarfile.open(fileobj=file_obj) as tar:
                    member = tar.getmember("result.txt")
                    extracted = tar.extractfile(member)
                    if extracted:
                        cracked_content = extracted.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass

            container.remove()
            container = None

            if cracked_content:
                local_result_path = os.path.join(local_output_dir, "cracked.txt")
                with open(local_result_path, "w", encoding="utf-8") as f:
                    f.write(cracked_content)
                return True, local_result_path

            return True, ""

        except Exception as exc:
            print(f"[DooD] Error: {exc}")
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass
            return False, ""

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

        cracked_password: Optional[str] = None
        if has_result and result_key:
            try:
                raw_text = storage.download_bytes(result_key).decode("utf-8", errors="replace")
                cracked_password = (
                    parse_cracked_password(raw_text, target_hash=task.payload.params.get("target_hash"))
                    or "See results"
                )
            except Exception:
                cracked_password = "See results"

        def _update(job: Dict[str, Any]) -> Dict[str, Any]:
            completed = int(job.get("completed_tasks", 0)) + 1
            map_results = list(job.get("map_results", []))
            results = list(job.get("results", []))
            status = job.get("status", "running")
            cracked_pw = job.get("cracked_password")

            if has_result and result_key:
                map_results.append(result_key)
                results.append(result_key)
                status = "cracked"
                cracked_pw = cracked_password
            elif status != "cracked" and completed >= int(job.get("total_tasks", 0)):
                status = "completed"

            return {
                **job,
                "completed_tasks": completed,
                "map_results": map_results,
                "results": results,
                "status": status,
                "cracked_password": cracked_pw,
            }

        updated = await state.update_job_status(job_id, _update)
        if updated and updated.get("status") == "cracked":
            await state.cancel_job_tasks(job_id)

    @staticmethod
    def _shard_wordlist(path: str, job_dir: str, num_chunks: int) -> List[str]:
        chunk_files: List[str] = []
        try:
            with open(path, "r", encoding="latin-1") as f:
                lines = f.readlines()
            total_lines = len(lines)
            if total_lines == 0:
                return []

            effective_chunks = min(num_chunks, total_lines)
            chunk_size = max(1, (total_lines + effective_chunks - 1) // effective_chunks)

            for i in range(0, total_lines, chunk_size):
                chunk = lines[i : i + chunk_size]
                chunk_name = f"chunk_{len(chunk_files)}.txt"
                chunk_path = os.path.join(job_dir, chunk_name)
                with open(chunk_path, "w", encoding="latin-1") as out:
                    out.writelines(chunk)
                chunk_files.append(chunk_path)
            return chunk_files
        except Exception:
            return []
