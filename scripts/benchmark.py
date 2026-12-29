from __future__ import annotations

import argparse
import os
import platform
import statistics
import subprocess
import time
from typing import Any, Dict, List

import httpx
import psutil


def build_benchmark_csv(num_rows: int = 600) -> bytes:
    """Generate a deterministic synthetic binary classification CSV."""
    lines = ["f1,f2,f3,f4,f5,f6,label"]
    half = num_rows // 2
    for i in range(half):
        v = i * 0.05
        lines.append(f"{v:.3f},{v*1.3:.3f},{v*0.7:.3f},{v*0.2:.3f},{v*0.9:.3f},{v*1.1:.3f},class_0")
        lines.append(
            f"{25+v:.3f},{25+v*1.3:.3f},{v*0.7:.3f},{v*0.2:.3f},{25+v*0.9:.3f},{v*1.1:.3f},class_1"
        )
    return "\n".join(lines).encode("utf-8")


def wait_for_workers(client: httpx.Client, target_count: int, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = client.get("/workers")
            if resp.status_code == 200:
                workers = resp.json().get("workers", {})
                online = [w for w in workers.values() if w.get("status") != "offline"]
                if len(online) == target_count:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {target_count} online workers")


def run_single_trial(
    client: httpx.Client,
    csv_bytes: bytes,
    num_trials: int,
    cv_folds: int,
    model_family: str,
) -> Dict[str, float]:
    start = time.perf_counter()
    resp = client.post(
        "/submit-job/ml_train",
        files={"file": ("benchmark.csv", csv_bytes, "text/csv")},
        data={
            "task_mode": "classification",
            "model_family": model_family,
            "num_trials": str(num_trials),
            "cv_folds": str(cv_folds),
        },
    )
    resp.raise_for_status()
    job_id = resp.json()["job_id"]

    while True:
        job = client.get("/tasks").json()["job_status"][job_id]
        if job.get("status") == "completed":
            elapsed = time.perf_counter() - start
            return {
                "elapsed_sec": round(elapsed, 2),
                "best_score": float(job["best_trial"]["score"]),
            }
        if job.get("status") == "failed":
            raise RuntimeError(f"Benchmark job {job_id} failed: {job.get('error')}")
        time.sleep(0.25)


def benchmark_worker_count(
    client: httpx.Client,
    worker_count: int,
    runs: int,
    csv_bytes: bytes,
    num_trials: int,
    cv_folds: int,
    model_family: str,
) -> Dict[str, Any]:
    subprocess.run(["docker", "compose", "exec", "-T", "redis", "redis-cli", "FLUSHDB"], check=True)
    subprocess.run(
        [
            "docker",
            "compose",
            "up",
            "-d",
            "--scale",
            f"worker={worker_count}",
            "--force-recreate",
            "worker",
        ],
        check=True,
    )
    wait_for_workers(client, worker_count)

    times: List[float] = []
    scores: List[float] = []
    for run_idx in range(1, runs + 1):
        res = run_single_trial(client, csv_bytes, num_trials, cv_folds, model_family)
        times.append(res["elapsed_sec"])
        scores.append(res["best_score"])
        print(f"  Workers={worker_count} Run {run_idx}/{runs}: {res['elapsed_sec']:.2f}s (score={res['best_score']})")

    median_sec = round(statistics.median(times), 2)
    return {
        "workers": worker_count,
        "runs": times,
        "median_sec": median_sec,
        "best_score": max(scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CrowdCompute ML sweep across worker counts")
    parser.add_argument("--coordinator-url", default="http://localhost:8000")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--model-family", default="mlp")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    args = parser.parse_args()

    csv_bytes = build_benchmark_csv(args.rows)
    client = httpx.Client(base_url=args.coordinator_url, timeout=30.0)

    print("=== Machine Specs & Limits ===")
    print(f"OS: {platform.platform()}")
    print(f"Processor: {platform.processor()}")
    print(f"Logical CPUs (Host): {os.cpu_count()}")
    print(f"Total RAM (Host): {round(psutil.virtual_memory().total / (1024**3), 2)} GB")
    print("Per-worker limits: cpus=2.0, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1")
    print(
        f"Workload: ml_train ({args.trials} trials, {args.cv_folds}-fold CV, "
        f"{args.rows} rows, family={args.model_family}, runs={args.runs} per count)\n"
    )

    results: List[Dict[str, Any]] = []
    for n in args.workers:
        res = benchmark_worker_count(
            client=client,
            worker_count=n,
            runs=args.runs,
            csv_bytes=csv_bytes,
            num_trials=args.trials,
            cv_folds=args.cv_folds,
            model_family=args.model_family,
        )
        results.append(res)

    baseline = results[0]["median_sec"]
    print("\n| Workers | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) | Speedup vs 1x | Best CV Accuracy |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        speedup = round(baseline / r["median_sec"], 2)
        runs_fmt = " | ".join(f"{t:.2f}" for t in r["runs"])
        print(
            f"| {r['workers']} | {runs_fmt} | {r['median_sec']:.2f} | {speedup:.2f}x | {r['best_score']:.4f} |"
        )


if __name__ == "__main__":
    main()
