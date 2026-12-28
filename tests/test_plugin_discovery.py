from __future__ import annotations

import sys

from core.common.plugin_loader import discover_plugins


def test_builtin_plugins_auto_discovered():
    registry = discover_plugins("core.plugins")
    assert set(registry.keys()) == {"sort_map", "sort_reduce", "hashcat_crack", "ml_train"}


def test_dynamic_plugin_drop_in_discovery(tmp_path, monkeypatch):
    pkg_dir = tmp_path / "temp_plugins"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "custom_echo.py").write_text(
        """
from core.common.schema import BasePlugin

class CustomEchoPlugin(BasePlugin):
    @staticmethod
    def get_job_type():
        return "custom_echo"

    @staticmethod
    def create_job_tasks(job_id, job_dir, storage, uploaded_file, params):
        return [], {"job_type": "custom_echo", "status": "completed"}

    @staticmethod
    def execute_task(local_input_files, local_output_dir, params):
        return True, ""

    @staticmethod
    async def on_task_complete(task, state, storage, coordinator_base_url, result_meta=None):
        return None
""",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        discovered = discover_plugins("temp_plugins")
        assert "custom_echo" in discovered
    finally:
        sys.modules.pop("temp_plugins.custom_echo", None)
        sys.modules.pop("temp_plugins", None)


def test_plugins_endpoint_exposes_submittable_schemas(test_client):
    client, _, _ = test_client
    resp = client.get("/plugins")
    assert resp.status_code == 200
    plugins = resp.json()["plugins"]
    assert "sort_map" in plugins
    assert "hashcat_crack" in plugins
    assert "ml_train" in plugins
    assert "sort_reduce" not in plugins
