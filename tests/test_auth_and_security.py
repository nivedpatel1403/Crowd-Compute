from __future__ import annotations

import types
from unittest.mock import MagicMock

import pytest

from core.plugins.hashcat import HashcatPlugin, _validate_hash_inputs, parse_cracked_password
from tests.conftest import TEST_API_KEY, register_test_worker


def test_register_requires_valid_api_key(test_client):
    client, _, _ = test_client

    # Missing key
    resp = client.post(
        "/register",
        json={"name": "Rogue", "capabilities": {"cpus": 2, "ram_gb": 4, "gpus": 0}},
    )
    assert resp.status_code == 401

    # Wrong key
    resp = client.post(
        "/register",
        json={"name": "Rogue", "capabilities": {"cpus": 2, "ram_gb": 4, "gpus": 0}},
        headers={"X-API-Key": "wrong-key"},
    )
    assert resp.status_code == 401

    # Valid key
    wid, token, _ = register_test_worker(client, name="TrustedWorker")
    assert wid
    assert token


def test_worker_endpoints_require_jwt_and_enforce_identity(test_client):
    client, _, _ = test_client
    w1_id, _, w1_headers = register_test_worker(client, name="Worker-A")
    w2_id, _, w2_headers = register_test_worker(client, name="Worker-B")

    # No token
    assert client.post("/get-task", params={"worker_id": w1_id}).status_code == 401
    assert (
        client.post("/heartbeat", json={"worker_id": w1_id}).status_code == 401
    )
    assert (
        client.post("/release-task", params={"worker_id": w1_id, "task_id": "t1"}).status_code
        == 401
    )

    # Worker B cannot impersonate Worker A
    assert (
        client.post("/get-task", params={"worker_id": w1_id}, headers=w2_headers).status_code
        == 403
    )
    assert (
        client.post(
            "/heartbeat",
            json={"worker_id": w1_id},
            headers=w2_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/release-task",
            params={"worker_id": w1_id, "task_id": "t1"},
            headers=w2_headers,
        ).status_code
        == 403
    )

    # Worker A with its own JWT succeeds
    ok_resp = client.post("/get-task", params={"worker_id": w1_id}, headers=w1_headers)
    assert ok_resp.status_code == 200
    assert ok_resp.json()["message"] == "No tasks available."


def test_hashcat_rejects_shell_injection():
    with pytest.raises(ValueError):
        _validate_hash_inputs("abc123; rm -rf /", "0")
    with pytest.raises(ValueError):
        _validate_hash_inputs("abc123 && whoami", "0")
    with pytest.raises(ValueError):
        _validate_hash_inputs("8743b52063cd84097a65d1633f5c74f5", "0;id")

    valid_hash, valid_mode = _validate_hash_inputs("8743b52063cd84097a65d1633f5c74f5", "0")
    assert valid_hash == "8743b52063cd84097a65d1633f5c74f5"
    assert valid_mode == "0"


def test_hashcat_dood_container_hardening(tmp_path, monkeypatch):
    wordlist = tmp_path / "chunk.txt"
    wordlist.write_text("password\nhashcat\n", encoding="utf-8")

    mock_container = MagicMock()
    mock_container.wait.return_value = {"StatusCode": 0}
    mock_container.get_archive.side_effect = Exception("No result file")

    mock_client = MagicMock()
    mock_client.images.get.return_value = MagicMock()
    mock_client.containers.create.return_value = mock_container

    fake_docker = types.SimpleNamespace(from_env=lambda: mock_client)
    monkeypatch.setattr("core.plugins.hashcat.docker", fake_docker)

    success, result_path = HashcatPlugin.execute_task(
        local_input_files={"wordlist_chunk": str(wordlist)},
        local_output_dir=str(tmp_path),
        params={"target_hash": "8743b52063cd84097a65d1633f5c74f5", "hash_mode": "0"},
    )

    assert success is True
    assert result_path == ""
    mock_client.containers.create.assert_called_once()
    kwargs = mock_client.containers.create.call_args.kwargs

    assert kwargs["privileged"] is False
    assert kwargs["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in kwargs["security_opt"]
    assert kwargs["network_disabled"] is True
    assert kwargs["mem_limit"] == "1g"
    assert kwargs["nano_cpus"] > 0
    assert kwargs["pids_limit"] > 0
    assert kwargs["entrypoint"] == ["hashcat"]
    assert isinstance(kwargs["command"], list)


def test_parse_cracked_password_handles_colons_and_strips_hash(test_client):
    # Unsalted (case-insensitive target_hash prefix)
    assert (
        parse_cracked_password(
            "8743b52063cd84097a65d1633f5c74f5:hashcat\n",
            target_hash="8743B52063CD84097A65D1633F5C74F5",
        )
        == "hashcat"
    )
    # Salted (hash_mode 10: "<hash>:<salt>:<password>")
    salted_target = "5e884898da28047151d0e56f8dc6292773603d0d:mysalt"
    assert (
        parse_cracked_password(
            "5E884898DA28047151D0E56F8DC6292773603D0D:mysalt:secretpw\n",
            target_hash=salted_target,
        )
        == "secretpw"
    )
    # Password containing ":" (unsalted and salted)
    assert (
        parse_cracked_password(
            "8743b52063cd84097a65d1633f5c74f5:my:pass:123\r\n",
            target_hash="8743b52063cd84097a65d1633f5c74f5",
        )
        == "my:pass:123"
    )
    assert (
        parse_cracked_password(
            "5e884898da28047151d0e56f8dc6292773603d0d:mysalt:my:pass:123\r\n",
            target_hash=salted_target,
        )
        == "my:pass:123"
    )
    assert parse_cracked_password("") == ""

    client, _, storage = test_client
    wid, _, headers = register_test_worker(client, name="HashcatParseWorker")
    submit = client.post(
        "/submit-job/hashcat_crack",
        files={"file": ("wl.txt", b"my:pass:123\n", "text/plain")},
        data={"target_hash": salted_target, "hash_mode": "10", "num_chunks": "1"},
    )
    assert submit.status_code == 200
    job_id = submit.json()["job_id"]
    task = client.post("/get-task", params={"worker_id": wid}, headers=headers).json()["task"]
    put_url = task["payload"]["output_path"].replace("http://testserver", "")
    client.put(put_url, content=b"5E884898DA28047151D0E56F8DC6292773603D0D:mysalt:my:pass:123\n")
    client.post(
        "/release-task",
        params={"worker_id": wid, "task_id": task["task_id"]},
        json={"success": True, "has_result": True},
        headers=headers,
    )
    job_doc = client.get("/tasks").json()["job_status"][job_id]
    assert job_doc["status"] == "cracked"
    assert job_doc["cracked_password"] == "my:pass:123"
