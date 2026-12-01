<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="frontend/public/assets/doppel-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="frontend/public/assets/doppel.svg" />
    <img src="frontend/public/assets/doppel.svg" alt="Doppel" width="260" />
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/html/2404.17310v1"><img src="https://img.shields.io/badge/Paper-D2PRL%20(arXiv%3A2404.17310)-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="D2PRL Research Paper" /></a>
  <a href="https://github.com/byc33/D2PRL"><img src="https://img.shields.io/badge/Model%20Weights-byc33%2FD2PRL-181717?style=flat-square&logo=github" alt="D2PRL Repository and Weights" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs" alt="Next.js 16" />
  <img src="https://img.shields.io/badge/Queue-Postgres%20%2B%20RabbitMQ%20%2B%20Celery-4169e1?style=flat-square" alt="Postgres + RabbitMQ + Celery" />
</p>

**Doppel** is an image copy-move forgery detection and localization service that fuses **DCT**, **SIFT**, and **D2PRL** (GPU inference on Modal). A FastAPI backend backed by **PostgreSQL**, **RabbitMQ**, and **Celery** accepts uploads asynchronously and serves binary localization masks and five fusion rules to a **Next.js** inspection workspace.

---

## Detection pipeline & fusion

Each uploaded image is EXIF-oriented, composited onto white if it contains an alpha channel, and analyzed by three complementary detectors:

| Detector | Method | Execution |
|---|---|---|
| **DCT** | Overlapping block matching in frequency space | Local CPU |
| **SIFT** | Keypoint matching with geometric verification (rotation, scaling, shear, reflection) | Local CPU |
| **D2PRL** | Learned patch-matching neural network ([paper](https://arxiv.org/html/2404.17310v1), [weights](https://github.com/byc33/D2PRL)) | Modal GPU (or `DETECTOR_BACKEND=fake` locally/CI) |

Detector outputs are combined into five selectable fusion rules:

| Rule | Definition |
|---|---|
| **F1** *(default)* | `DCT OR SIFT` — either classical detector flags the image |
| **F2** | `DCT AND SIFT` — both classical detectors agree |
| **F3** | `DCT OR SIFT OR D2PRL` — any of the three detectors flags the image |
| **F4** | Majority vote — at least two of the three detectors agree |
| **F5** | `(DCT OR SIFT) AND D2PRL` — D2PRL plus at least one classical detector |

---

## Durable job architecture

Instead of holding a single-request lock during GPU inference, Doppel separates **accepting** an image from **analyzing** it:

1. **Upload & Admission (`POST /api/v1/jobs`):** Streams the upload to a temporary file, validates format (`JPEG`, `PNG`, `WEBP`) and pixel/dimension limits with Pillow, computes a `request_hash`, enforces `Idempotency-Key` and per-session (`429`) / global (`503`) quotas under a PostgreSQL advisory lock, writes the `queued` job row, and publishes the job ID to RabbitMQ.
2. **Execution (`jobs/worker.py`):** A Celery worker (prefetch 1, `acks_late=True`) atomically claims the `queued` row with a 10-minute lease, runs DCT + SIFT + D2PRL + fusion, writes the result JSON with `fsync`, and marks the job `succeeded` (or retries transient Modal errors within the job deadline).
3. **Recovery (`jobs/maintenance.py`):** A periodic sweeper republishes jobs whose broker publish was missed, re-queues or marks `worker_lost` when a worker lease expires, and deletes expired job files and rows after the 24-hour retention window.
4. **Frontend Recovery (`frontend/`):** Stores the active job ID in `localStorage` with an `HttpOnly` session cookie (`doppel_session`), restoring progress (`Uploading…` → `Queued…` → `Analyzing…` → `Complete`), preview image, expiry timestamp, and mask overlay across page refreshes.

---

## Detector benchmarks

Historical spot checks measuring individual detectors (classical settings tuned on CoMoFoD; CASIA2 sample of 20 copy-move and 20 authentic images from the test split):

| Sample | Detector | Forged flagged (recall) | Authentic flagged (false alarm rate) |
|---|---|---:|---:|
| CoMoFoD translation | DCT | 9/10 (90%) | 0/10 (0%) |
| CoMoFoD translation | SIFT | 8/10 (80%) | 4/10 (40%) |
| CoMoFoD translation | D2PRL | 10/10 (100%) | 6/10 (60%) |
| CoMoFoD all five transformations | SIFT | 41/50 (82%) | 9/50 (18%) |
| CoMoFoD all five transformations | D2PRL | 47/50 (94%) | 16/50 (32%) |
| CASIA2 | DCT | 5/20 (25%) | 0/20 (0%) |
| CASIA2 | SIFT | 14/20 (70%) | 3/20 (15%) |
| CASIA2 | D2PRL | 16/20 (80%) | 2/20 (10%) |

On mixed CoMoFoD forgeries, mean mask IoU was `0.444` for SIFT and `0.727` for D2PRL. These spot checks do not establish production accuracy or evaluate the five fusion rules.

---

## Repository layout

```text
api/            FastAPI app, validation, sync & queued job endpoints
detector/       DCT, SIFT, D2PRL (Modal + fake backend), and fusion pipeline
jobs/           PostgreSQL store, Celery/polling worker, lease/expiry sweeper
alembic/        Database schema migrations (sessions, jobs)
configs/        Locked classical detector configuration and SHA-256 checksum
frontend/       Next.js 16 workspace, mask overlay viewer, job polling & recovery
scripts/        Dataset manifest, classical evaluation, and load test scripts
tests/          Unit, baseline parity, and Postgres job pipeline tests
compose.yaml    Multi-service Docker Compose stack
```

---

## Quickstart (Docker Compose)

Run PostgreSQL, RabbitMQ, Alembic migrations, FastAPI, Celery worker, sweeper, and Next.js together:

```bash
cp .env.example .env
docker compose up --build
```

Open **`http://localhost:3000`**.

- `.env.example` defaults to `DETECTOR_BACKEND=fake` so you can run the full queue without Modal GPU credentials.
- For real GPU inference, deploy the Modal worker and set `DETECTOR_BACKEND=modal`, `MODAL_TOKEN_ID`, and `MODAL_TOKEN_SECRET` in `.env` (credentials are passed only to the `worker` service).
- Only `frontend` (`3000`) is exposed externally; Next.js proxies `/api/v1/*` internally to `api:8000` so session cookies share one origin.

---

## Local development & Modal setup

```bash
# 1. Install Python dependencies
uv sync --locked --group api --group dev

# 2. (Optional) Deploy the D2PRL Modal worker using the volume containing /pretrain.pth
.venv/bin/modal setup
.venv/bin/modal deploy detector/d2prl/modal_worker.py

# 3. Run the API locally (set DETECTOR_BACKEND=fake if not using Modal)
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1

# 4. Run the Next.js frontend (Node.js 24)
cd frontend && npm ci && npm run dev
```

---

## API endpoints

All `/api/v1/jobs/*` endpoints are scoped to the caller's `doppel_session` cookie (wrong or missing session returns `404`).

| Method & Path | Purpose |
|---|---|
| `POST /api/v1/jobs` | Upload image (`mask`, `mode`, `Idempotency-Key`); returns `202` with `job_id` and `status_url` |
| `GET /api/v1/jobs/{id}` | Job status, timestamps, `failure_code`, `failure_detail`, `expires_at` |
| `GET /api/v1/jobs/{id}/result` | Full analysis JSON (`detectors`, `fusion`, base64 PNG `masks`) when `succeeded` |
| `GET /api/v1/jobs/{id}/preview` | Authorized original image preview for session recovery |
| `GET /api/v1/stats` | Queue depth, active jobs, p50/p95 stage timings, and failure counts |
| `GET /healthz`, `GET /readyz` | Liveness and readiness probes |
| `GET /api/v1/capabilities` | Supported formats, file/pixel limits, detectors, and fusion rules |

Default image limits: **10 MiB** file size, **2,000,000** pixels, **4,096 px** longest side (`DOPPEL_MAX_FILE_BYTES`, `DOPPEL_MAX_PIXELS`, `DOPPEL_MAX_SIDE`).

---

## Testing

```bash
# Unit & baseline parity tests
uv run pytest -v

# Postgres job integration tests
DATABASE_URL=postgresql://doppel:doppel@127.0.0.1:5432/doppel uv run pytest tests/test_jobs.py -v

# Load test against a running stack
uv run python scripts/load_test.py --url http://localhost:3000 --count 50 --overload 70

# Frontend typecheck & production build
npm --prefix frontend run typecheck
npx --prefix frontend next build --webpack
```

The sample photo is adapted from SpaceX's public-domain [DSCOVR launch photo](https://www.flickr.com/photos/spacexphotos/16511594820/) with a duplicated tower for illustration.
