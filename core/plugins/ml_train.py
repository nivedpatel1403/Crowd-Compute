from __future__ import annotations

import csv
import io
import json
import os
import shutil
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from fastapi import UploadFile

from core.common.schema import BasePlugin, ResourceRequirements, Task, TaskPayload


def _generate_trial_configs(
    task_mode: str,
    model_family: str,
    num_trials: int,
) -> List[Dict[str, Any]]:
    """Build deterministic hyperparameter configurations across requested model families."""
    candidates: List[Dict[str, Any]] = []

    if task_mode == "classification":
        rf_pool = [
            {"estimator": "random_forest", "n_estimators": 25, "max_depth": 4, "min_samples_split": 2},
            {"estimator": "random_forest", "n_estimators": 50, "max_depth": 8, "min_samples_split": 2},
            {"estimator": "random_forest", "n_estimators": 100, "max_depth": None, "min_samples_split": 4},
        ]
        linear_pool = [
            {"estimator": "logistic", "C": 0.1, "max_iter": 300},
            {"estimator": "logistic", "C": 1.0, "max_iter": 300},
            {"estimator": "logistic", "C": 10.0, "max_iter": 500},
        ]
        mlp_pool = [
            {"estimator": "mlp", "hidden_layer_sizes": [32], "alpha": 0.001, "max_iter": 300},
            {"estimator": "mlp", "hidden_layer_sizes": [64, 32], "alpha": 0.01, "max_iter": 400},
        ]
    else:
        rf_pool = [
            {"estimator": "random_forest", "n_estimators": 25, "max_depth": 4, "min_samples_split": 2},
            {"estimator": "random_forest", "n_estimators": 50, "max_depth": 8, "min_samples_split": 2},
            {"estimator": "random_forest", "n_estimators": 100, "max_depth": None, "min_samples_split": 4},
        ]
        linear_pool = [
            {"estimator": "ridge", "alpha": 0.1},
            {"estimator": "ridge", "alpha": 1.0},
            {"estimator": "ridge", "alpha": 10.0},
        ]
        mlp_pool = [
            {"estimator": "mlp", "hidden_layer_sizes": [32], "alpha": 0.001, "max_iter": 300},
            {"estimator": "mlp", "hidden_layer_sizes": [64, 32], "alpha": 0.01, "max_iter": 400},
        ]

    family_map = {
        "random_forest": rf_pool,
        "linear": linear_pool,
        "mlp": mlp_pool,
        "auto": rf_pool + linear_pool + mlp_pool,
    }
    pool = family_map.get(model_family, family_map["auto"])

    for idx in range(num_trials):
        cfg = dict(pool[idx % len(pool)])
        cfg["random_state"] = 42 + idx
        candidates.append(cfg)
    return candidates


class MlTrainPlugin(BasePlugin):
    """Plugin for distributed scikit-learn hyperparameter sweep training."""

    @staticmethod
    def get_job_type() -> str:
        return "ml_train"

    @staticmethod
    def get_ui_schema() -> Optional[Dict[str, Any]]:
        return {
            "job_type": "ml_train",
            "name": "ML Hyperparameter Sweep",
            "description": "Fan out scikit-learn hyperparameter trials across workers and select the best model",
            "file_label": "Training Dataset (.csv)",
            "params": [
                {
                    "key": "task_mode",
                    "label": "Task Mode",
                    "type": "select",
                    "default": "classification",
                    "options": ["classification", "regression"],
                },
                {
                    "key": "model_family",
                    "label": "Model Family",
                    "type": "select",
                    "default": "auto",
                    "options": ["auto", "random_forest", "linear", "mlp"],
                },
                {
                    "key": "num_trials",
                    "label": "Number of Trials",
                    "type": "number",
                    "default": 4,
                    "min": 1,
                    "max": 50,
                },
                {
                    "key": "cv_folds",
                    "label": "CV Folds",
                    "type": "number",
                    "default": 3,
                    "min": 2,
                    "max": 10,
                },
                {
                    "key": "target_column",
                    "label": "Target Column (blank = last)",
                    "type": "text",
                    "default": "",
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
            raise ValueError("ML training job requires a CSV dataset upload.")

        task_mode = str(params.get("task_mode", "classification")).strip().lower()
        if task_mode not in {"classification", "regression"}:
            raise ValueError("task_mode must be 'classification' or 'regression'")

        model_family = str(params.get("model_family", "auto")).strip().lower()
        num_trials = max(1, min(50, int(params.get("num_trials", 4))))
        cv_folds = max(2, min(10, int(params.get("cv_folds", 3))))
        target_column = str(params.get("target_column", "")).strip() or None

        dataset_path = os.path.join(job_dir, "dataset.csv")
        try:
            with open(dataset_path, "wb") as buffer:
                shutil.copyfileobj(uploaded_file.file, buffer)
        finally:
            uploaded_file.file.close()

        with open(dataset_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            rows = [r for r in reader if any(cell.strip() for cell in r)]

        if not header or len(header) < 2:
            raise ValueError("CSV must contain a header with at least 1 feature column and 1 target column.")
        if len(rows) < 4:
            raise ValueError("CSV dataset must contain at least 4 data rows.")
        if target_column and target_column not in header:
            raise ValueError(f"Target column '{target_column}' not found in CSV header: {header}")

        dataset_key = f"jobs/{job_id}/dataset.csv"
        storage.upload_file(dataset_key, dataset_path)

        configs = _generate_trial_configs(task_mode, model_family, num_trials)
        reqs = MlTrainPlugin.get_requirements(params)

        task_payloads: List[TaskPayload] = []
        for idx, cfg in enumerate(configs):
            task_payloads.append(
                TaskPayload(
                    job_type="ml_train",
                    input_files={"dataset": dataset_key},
                    output_path=f"trial_{idx}.zip",
                    params={
                        "trial_id": idx,
                        "task_mode": task_mode,
                        "cv_folds": cv_folds,
                        "target_column": target_column or header[-1],
                        "hyperparams": cfg,
                    },
                    requirements=reqs,
                )
            )

        metric_name = "accuracy" if task_mode == "classification" else "r2"
        initial_status: Dict[str, Any] = {
            "job_type": "ml_train",
            "status": "running",
            "task_mode": task_mode,
            "metric_name": metric_name,
            "total_tasks": len(task_payloads),
            "completed_tasks": 0,
            "trials": [],
            "best_trial": None,
            "results": [],
        }
        return task_payloads, initial_status

    @staticmethod
    def execute_task(
        local_input_files: Dict[str, str],
        local_output_dir: str,
        params: Dict[str, Any],
    ) -> Tuple[bool, str]:
        import joblib
        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
        from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

        dataset_path = local_input_files.get("dataset")
        if not dataset_path or not os.path.exists(dataset_path):
            return False, ""

        start_time = time.perf_counter()
        trial_id = int(params.get("trial_id", 0))
        task_mode = params.get("task_mode", "classification")
        cv_folds = int(params.get("cv_folds", 3))
        target_col = params.get("target_column")
        hyperparams = dict(params.get("hyperparams", {}))

        with open(dataset_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)

        if not fieldnames or not rows:
            return False, ""

        if not target_col or target_col not in fieldnames:
            target_col = fieldnames[-1]
        feature_cols = [c for c in fieldnames if c != target_col]

        # Separate numeric vs categorical feature columns
        numeric_idx: List[int] = []
        cat_idx: List[int] = []
        raw_X: List[List[Any]] = []
        raw_y: List[Any] = []

        for col_i, col_name in enumerate(feature_cols):
            is_num = True
            for r in rows:
                val = (r.get(col_name) or "").strip()
                if val == "":
                    continue
                try:
                    float(val)
                except ValueError:
                    is_num = False
                    break
            if is_num:
                numeric_idx.append(col_i)
            else:
                cat_idx.append(col_i)

        for r in rows:
            row_vals: List[Any] = []
            for col_i, col_name in enumerate(feature_cols):
                val = (r.get(col_name) or "").strip()
                if col_i in numeric_idx:
                    row_vals.append(float(val) if val != "" else np.nan)
                else:
                    row_vals.append(val)
            raw_X.append(row_vals)
            raw_y.append((r.get(target_col) or "").strip())

        X_arr = np.array(raw_X, dtype=object if cat_idx else float)

        label_encoder: Optional[LabelEncoder] = None
        if task_mode == "classification":
            label_encoder = LabelEncoder()
            y_arr = label_encoder.fit_transform(raw_y)
        else:
            y_arr = np.array([float(v) for v in raw_y], dtype=float)

        transformers = []
        if numeric_idx:
            transformers.append(
                (
                    "num",
                    Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                    numeric_idx,
                )
            )
        if cat_idx:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    cat_idx,
                )
            )

        preprocessor = ColumnTransformer(transformers=transformers)
        est_name = hyperparams.get("estimator", "random_forest")
        rs = hyperparams.get("random_state", 42)

        if task_mode == "classification":
            if est_name == "logistic":
                estimator = LogisticRegression(
                    C=float(hyperparams.get("C", 1.0)),
                    max_iter=int(hyperparams.get("max_iter", 300)),
                    random_state=rs,
                )
            elif est_name == "mlp":
                estimator = MLPClassifier(
                    hidden_layer_sizes=tuple(hyperparams.get("hidden_layer_sizes", [32])),
                    alpha=float(hyperparams.get("alpha", 0.001)),
                    max_iter=int(hyperparams.get("max_iter", 300)),
                    random_state=rs,
                )
            else:
                estimator = RandomForestClassifier(
                    n_estimators=int(hyperparams.get("n_estimators", 50)),
                    max_depth=hyperparams.get("max_depth"),
                    min_samples_split=int(hyperparams.get("min_samples_split", 2)),
                    random_state=rs,
                )
        else:
            if est_name == "ridge":
                estimator = Ridge(alpha=float(hyperparams.get("alpha", 1.0)))
            elif est_name == "mlp":
                estimator = MLPRegressor(
                    hidden_layer_sizes=tuple(hyperparams.get("hidden_layer_sizes", [32])),
                    alpha=float(hyperparams.get("alpha", 0.001)),
                    max_iter=int(hyperparams.get("max_iter", 300)),
                    random_state=rs,
                )
            else:
                estimator = RandomForestRegressor(
                    n_estimators=int(hyperparams.get("n_estimators", 50)),
                    max_depth=hyperparams.get("max_depth"),
                    min_samples_split=int(hyperparams.get("min_samples_split", 2)),
                    random_state=rs,
                )

        pipeline = Pipeline([("prep", preprocessor), ("model", estimator)])

        n_samples = len(y_arr)
        if task_mode == "classification":
            _, counts = np.unique(y_arr, return_counts=True)
            safe_splits = max(2, min(cv_folds, int(counts.min()), n_samples))
            cv = StratifiedKFold(n_splits=safe_splits, shuffle=True, random_state=42)
            scoring = "accuracy"
            metric_name = "accuracy"
        else:
            safe_splits = max(2, min(cv_folds, n_samples))
            cv = KFold(n_splits=safe_splits, shuffle=True, random_state=42)
            scoring = "r2"
            metric_name = "r2"

        cv_scores = cross_val_score(pipeline, X_arr, y_arr, cv=cv, scoring=scoring)
        primary_score = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

        # Fit final model on full dataset and capture training metrics
        pipeline.fit(X_arr, y_arr)
        preds = pipeline.predict(X_arr)
        if task_mode == "classification":
            extra_metrics = {
                "train_accuracy": round(float(accuracy_score(y_arr, preds)), 4),
                "train_f1_macro": round(float(f1_score(y_arr, preds, average="macro")), 4),
            }
        else:
            extra_metrics = {
                "train_r2": round(float(r2_score(y_arr, preds)), 4),
                "train_rmse": round(float(np.sqrt(mean_squared_error(y_arr, preds))), 4),
                "train_mae": round(float(mean_absolute_error(y_arr, preds)), 4),
            }

        elapsed = round(time.perf_counter() - start_time, 4)

        model_path = os.path.join(local_output_dir, "model.joblib")
        joblib.dump(
            {
                "pipeline": pipeline,
                "label_encoder": label_encoder,
                "feature_columns": feature_cols,
                "target_column": target_col,
                "task_mode": task_mode,
                "hyperparams": hyperparams,
            },
            model_path,
        )

        metrics_payload = {
            "trial_id": trial_id,
            "hyperparams": hyperparams,
            "score": round(primary_score, 4),
            "metric_name": metric_name,
            "cv_std": round(cv_std, 4),
            "elapsed_sec": elapsed,
            "metrics": extra_metrics,
        }

        zip_path = os.path.join(local_output_dir, f"trial_{trial_id}.zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(model_path, arcname="model.joblib")
            zf.writestr("metrics.json", json.dumps(metrics_payload, indent=2))

        return True, zip_path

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

        trial_record: Optional[Dict[str, Any]] = None
        if has_result and result_key:
            try:
                zip_bytes = storage.download_bytes(result_key)
                with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                    metrics_data = json.loads(zf.read("metrics.json").decode("utf-8"))
                trial_record = {**metrics_data, "artifact_key": result_key}
            except Exception as exc:
                print(f"Failed to parse ML trial artifact {result_key}: {exc}")

        def _update(job: Dict[str, Any]) -> Dict[str, Any]:
            completed = int(job.get("completed_tasks", 0)) + 1
            trials = list(job.get("trials", []))
            best_trial = job.get("best_trial")

            if trial_record is not None:
                trials.append(trial_record)
                if best_trial is None or float(trial_record["score"]) > float(best_trial["score"]):
                    best_trial = trial_record

            return {
                **job,
                "completed_tasks": completed,
                "trials": sorted(trials, key=lambda t: float(t.get("score", -1e9)), reverse=True),
                "best_trial": best_trial,
            }

        updated = await state.update_job_status(job_id, _update)
        if not updated:
            return

        if updated["completed_tasks"] >= updated["total_tasks"]:
            best = updated.get("best_trial")
            result_keys: List[str] = []

            if best and best.get("artifact_key"):
                try:
                    best_zip = storage.download_bytes(best["artifact_key"])
                    with zipfile.ZipFile(io.BytesIO(best_zip), "r") as zf:
                        model_bytes = zf.read("model.joblib")
                    best_model_key = f"results/{job_id}/best_model.joblib"
                    storage.upload_bytes(best_model_key, model_bytes)
                    result_keys.append(best_model_key)
                except Exception as exc:
                    print(f"Failed to promote best model for job {job_id}: {exc}")

            report_key = f"results/{job_id}/best_model_report.json"
            report_bytes = json.dumps(
                {
                    "job_id": job_id,
                    "task_mode": updated.get("task_mode"),
                    "metric_name": updated.get("metric_name"),
                    "best_trial": best,
                    "trials": updated.get("trials", []),
                },
                indent=2,
            ).encode("utf-8")
            storage.upload_bytes(report_key, report_bytes, content_type="application/json")
            result_keys.append(report_key)

            await state.update_job_status(
                job_id,
                lambda job: {
                    **job,
                    "status": "completed",
                    "results": result_keys,
                },
            )
