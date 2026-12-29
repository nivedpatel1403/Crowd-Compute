# **CrowdCompute: Distributed Task Execution Framework**

CrowdCompute is a modular, plugin-based distributed computing framework that offloads heavy processing workloads—distributed MapReduce sorting, scikit-learn ML hyperparameter sweeps, and hardened Docker-outside-of-Docker (DooD) password cracking—to a cluster of authenticated worker nodes.

![CrowdCompute Dashboard](docs/screenshots/dashboard.png)

---

## **Architecture**

```mermaid
flowchart TB
    UI["React Dashboard (Vite :5173)\nWebSocket /ws + REST"]
    Coord["Coordinator (FastAPI :8000)\nAPI-Key/JWT Auth | Lifespan Lease Reaper | WS Broadcaster"]
    Redis[("Redis :6379\nWorkers, Queue, Leases, Job State")]
    MinIO[("MinIO S3 :9000 / :9001\nChunks, Datasets, Models, Results")]
    W1["Worker Node 1\nAuto-HW Detect + Heartbeat Loop"]
    W2["Worker Node N\nAuto-HW Detect + Heartbeat Loop"]
    DooD["Hardened Sibling Container\nprivileged=False, cap_drop=ALL, mem/cpu limits"]

    UI <-->|"WS /ws + POST /submit-job + GET /download"| Coord
    Coord <-->|"redis.asyncio (WATCH/MULTI)"| Redis
    Coord <-->|"boto3 S3v4 (internal minio:9000)"| MinIO
    W1 <-->|"X-API-Key / Bearer JWT\n/register, /get-task, /heartbeat, /release-task"| Coord
    W2 <-->|"X-API-Key / Bearer JWT"| Coord
    W1 <-->|"Direct Pre-signed GET/PUT"| MinIO
    W2 <-->|"Direct Pre-signed GET/PUT"| MinIO
    W1 -->|"Docker SDK"| DooD
```

---

## **Key Features**

* **Redis-Backed Control Plane:** Worker registrations, FIFO task queues (`cc:tasks_queue`), leased tasks (`cc:assigned_tasks`), and per-job state (`cc:job:{job_id}`) persist in Redis (`redis.asyncio`) with optimistic `WATCH`/`MULTI` transactions.
* **`asyncio` Lease Reaper & Heartbeats:** Long-running tasks renew leases via `POST /heartbeat` in a background `asyncio` task while `plugin.execute_task` runs in `asyncio.to_thread`. A FastAPI `lifespan` reaper automatically re-queues expired tasks (up to `max_retries`) and marks stale workers offline.
* **MinIO / S3 Pre-Signed Object Storage:** Job chunks, datasets, and model artifacts live in MinIO; workers download/upload directly via S3v4 pre-signed URLs without routing payload bytes through the Coordinator.
* **Capability-Aware Scheduling:** Workers auto-detect host CPUs, RAM (`psutil`), and NVIDIA GPUs (`nvidia-smi`), and `/get-task` atomically matches tasks against plugin `ResourceRequirements`.
* **Dynamic Plugin Discovery:** Drop any `BasePlugin` subclass into `core/plugins/` and it is automatically registered in Coordinator, Worker, and `GET /plugins` UI schema discovery.
* **ML Hyperparameter Sweep (`ml_train`):** Fans out scikit-learn classification/regression trials across workers, runs K-fold CV, and promotes `best_model.joblib` + `best_model_report.json`.
* **Security & DooD Hardening:** `/register` enforces `X-API-Key` and issues a worker-bound HS256 JWT (`sub == worker_id`) required on `/get-task`, `/heartbeat`, and `/release-task`. Sibling DooD containers run with `privileged=False`, `cap_drop=["ALL"]`, `no-new-privileges:true`, `network_disabled=True`, `mem_limit`, `nano_cpus`, `pids_limit`, and list-based `hashcat` args.
* **Real-Time WebSocket Dashboard:** React + TypeScript + Vite UI connects over `WS /ws` for live job progress, ML leaderboards, and worker status.

---

## **Quick Start (Docker Compose)**

1. **Build the Hashcat CPU plugin image** (required for `hashcat_crack` jobs):

```bash
bash build_images.sh
```

2. **Start Redis, MinIO, Coordinator, and 3 Workers:**

```bash
docker compose up --build --scale worker=3
```

Services:
* **Coordinator API & WebSocket:** `http://localhost:8000`
* **MinIO S3 API / Console:** `http://localhost:9000` / `http://localhost:9001` (`minioadmin` / `minioadmin`)
* **Redis:** `localhost:6379`

3. **Start the Frontend Dashboard:**

```bash
cd crowdcompute-client
npm install
npm run dev
```

Open `http://localhost:5173`.

4. **Run Automated Tests (`pytest`):**

```bash
pip install -r tests/requirements.txt
pytest tests/ -v
```

---

## **Benchmark (`ml_train` Hyperparameter Sweep)**

Measured with [scripts/benchmark.py](file:///c:/Works/CrowdCompute/scripts/benchmark.py) running the identical **12-trial, 5-fold CV MLP classification sweep** on a 600-row synthetic dataset across 3 runs per worker count.

> **Notes:**
> * All worker containers ran on **one physical machine** (Docker Desktop Linux VM) with per-worker resource caps (`cpus: "2.0"`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) so workers do not oversubscribe host cores or thrash BLAS threads.
> * The `1.0000` CV accuracy reflects an **easy synthetic linearly-separable dataset** used solely to keep CPU compute deterministic across runs.

**Machine Specs:**
* **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
* **CPU:** 13th Gen Intel Core i5-1334U (12 logical CPUs)
* **RAM:** 15.69 GB host RAM

| Workers | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) | Speedup vs 1x | Best CV Accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23.50 | 23.12 | 21.96 | 23.12 | 1.00x | 1.0000 |
| 2 | 14.75 | 14.55 | 13.07 | 14.55 | 1.59x | 1.0000 |
| 4 | 9.36 | 6.86 | 9.49 | 9.36 | 2.47x | 1.0000 |

---

## **Design Decisions & Trade-Offs**

1. **Optimistic Redis `WATCH`/`MULTI` over Server-Side Lua Scripts:**
   Capability-aware dequeuing (`claim_next_task`) and per-job state updates (`update_job_status`) use `WATCH`/`MULTI` pipelines rather than custom Lua scripts. This keeps logic in typed Python, avoids maintaining Lua strings, and runs identically against both real Redis and `fakeredis` in CI without requiring `lupa`. Trade-off: under very high contention (>50 concurrent workers), retries can increase compared to a single-round-trip Lua script.
2. **Dual MinIO S3v4 Clients (Internal vs Public Endpoint):**
   Inside Docker Compose, Coordinator and Workers reach MinIO at `http://minio:9000`, whereas a browser on the host only reaches `http://localhost:9000`. Because rewriting the host in an S3v4 pre-signed URL invalidates the `Host` signature, Coordinator uses a dedicated public `boto3` client (`S3_PUBLIC_ENDPOINT_URL`) and serves `GET /download/{object_key}` as a `307` redirect to a fresh browser-valid pre-signed URL.
3. **API-Key Bootstrap + Per-Worker JWT:**
   `POST /register` validates a shared cluster `X-API-Key` and issues an HS256 JWT bound to `sub == worker_id`. `/get-task`, `/heartbeat`, and `/release-task` verify both the JWT signature and `sub == worker_id`, preventing an authenticated worker from releasing or hijacking another worker's lease.
4. **Hardened Docker-outside-of-Docker (DooD) over Docker-in-Docker (DinD):**
   Workers spawn sibling containers via the host Docker socket with `privileged=False`, `cap_drop=["ALL"]`, `no-new-privileges:true`, `network_disabled=True`, and strict CPU/RAM/PID limits. This avoids nested overlay filesystems while isolating untrusted compute workloads.

---

## **Known Limitations**

* **Single-Coordinator WebSocket & Reaper Loop:** Task/job state lives in Redis (surviving coordinator restarts), but WebSocket connections and the lease reaper run inside a single Coordinator process. Running multiple Coordinator replicas behind a load balancer would require Redis Pub/Sub for WebSocket fan-out and a distributed lock on the reaper loop.
* **Pull-Based Worker Polling:** Idle workers poll `/get-task` every 5 seconds (`POLL_INTERVAL_NO_TASK`), adding up to 5s pickup latency when a cluster is idle.
* **`joblib` / `scikit-learn` Version Coupling:** `ml_train` serializes models with `joblib`. Clients loading `best_model.joblib` must use the pinned versions in [core/worker/requirements.txt](file:///c:/Works/CrowdCompute/core/worker/requirements.txt) and [tests/requirements.txt](file:///c:/Works/CrowdCompute/tests/requirements.txt): `scikit-learn==1.9.1`, `numpy==2.4.6`, and `joblib==1.6.0`.
* **Docker Socket Trust Boundary:** Although sibling Hashcat containers are unprivileged and resource-capped, the Worker container itself mounts `/var/run/docker.sock`, so worker hosts should only run trusted plugin code.

---

## **Environment Variables**

See [core/coordinator/.env.example](file:///c:/Works/CrowdCompute/core/coordinator/.env.example):

| Variable | Description | Default |
|---|---|---|
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379/0` |
| `S3_ENDPOINT_URL` | Internal S3/MinIO URL | `http://localhost:9000` |
| `S3_PUBLIC_ENDPOINT_URL` | Browser-facing MinIO URL | `http://localhost:9000` |
| `S3_ACCESS_KEY` / `S3_SECRET_KEY` | MinIO credentials | `minioadmin` |
| `CROWDCOMPUTE_API_KEY` | Shared cluster key for `/register` | `crowdcompute-dev-api-key` |
| `CROWDCOMPUTE_JWT_SECRET` | HS256 secret for worker JWTs | `crowdcompute-dev-jwt-secret` |
| `TASK_LEASE_SECONDS` | Lease duration before reaper re-queues | `15` |
