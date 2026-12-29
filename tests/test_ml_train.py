from __future__ import annotations

import io
import json
import zipfile

import joblib

from core.plugins.ml_train import MlTrainPlugin
from tests.conftest import register_test_worker


def _make_classification_csv() -> bytes:
    lines = ["f1,f2,label"]
    for i in range(15):
        lines.append(f"{i * 0.1:.2f},{i * 0.2:.2f},class_a")
        lines.append(f"{10 + i * 0.1:.2f},{10 + i * 0.2:.2f},class_b")
    return "\n".join(lines).encode("utf-8")


def test_ml_train_hyperparameter_sweep_end_to_end(test_client, tmp_path):
    client, _, _ = test_client
    worker_id, _, headers = register_test_worker(client, name="MLWorker")

    csv_bytes = _make_classification_csv()
    submit_resp = client.post(
        "/submit-job/ml_train",
        files={"file": ("train.csv", csv_bytes, "text/csv")},
        data={
            "task_mode": "classification",
            "model_family": "auto",
            "num_trials": "3",
            "cv_folds": "3",
        },
    )
    assert submit_resp.status_code == 200, submit_resp.text
    job_id = submit_resp.json()["job_id"]
    assert submit_resp.json()["tasks_created"] == 3

    for idx in range(3):
        get_resp = client.post("/get-task", params={"worker_id": worker_id}, headers=headers)
        assert get_resp.status_code == 200
        task = get_resp.json()["task"]
        assert task["payload"]["job_type"] == "ml_train"

        dataset_url = task["payload"]["input_files"]["dataset"].replace("http://testserver", "")
        local_csv = tmp_path / f"dataset_{idx}.csv"
        local_csv.write_bytes(client.get(dataset_url).content)

        out_dir = tmp_path / f"ml_out_{idx}"
        out_dir.mkdir()
        ok, zip_path = MlTrainPlugin.execute_task(
            local_input_files={"dataset": str(local_csv)},
            local_output_dir=str(out_dir),
            params=task["payload"]["params"],
        )
        assert ok is True

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            assert {"model.joblib", "metrics.json"}.issubset(names)

        put_url = task["payload"]["output_path"].replace("http://testserver", "")
        with open(zip_path, "rb") as f:
            assert client.put(put_url, content=f.read()).status_code == 200

        rel_resp = client.post(
            "/release-task",
            params={"worker_id": worker_id, "task_id": task["task_id"]},
            json={"success": True, "has_result": True},
            headers=headers,
        )
        assert rel_resp.status_code == 200

    job_doc = client.get("/tasks").json()["job_status"][job_id]
    assert job_doc["status"] == "completed"
    assert len(job_doc["trials"]) == 3
    assert job_doc["best_trial"] is not None
    assert job_doc["best_trial"]["score"] >= 0.9

    # Download promoted best_model.joblib and report
    model_key = next(k for k in job_doc["results"] if k.endswith("best_model.joblib"))
    report_key = next(k for k in job_doc["results"] if k.endswith("best_model_report.json"))

    model_bytes = client.get(f"/download/{model_key}").content
    loaded = joblib.load(io.BytesIO(model_bytes))
    assert "pipeline" in loaded
    assert loaded["task_mode"] == "classification"

    report_json = json.loads(client.get(f"/download/{report_key}").content.decode("utf-8"))
    assert report_json["best_trial"]["score"] == job_doc["best_trial"]["score"]
