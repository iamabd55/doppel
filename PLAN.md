# Doppel Implementation Plan

## Goal

One promise: **once the site accepts an image, the user gets a job ID and can retrieve the result or a specific failure, even after a refresh.** If capacity is full, say so immediately with a clear error.

Problem today: FastAPI holds one process-local lock from decode through DCT, SIFT, Modal, and mask generation. A second user gets `503 busy`. Fix: separate accepting an image from analyzing it.

## Scope tiers

| Tier | Phases | Why |
|---|---|---|
| **Core (course project)** | 0, 1, 2 | Fixes the real bug, keeps focus on detection work |
| **Resume depth** | 3, 4, 5, 6 | Celery/RabbitMQ, Docker, CI, load test numbers |
| **Stretch** | 7 | SSE, webhooks, multi-host storage |

You can stop at any phase boundary with a working system.

## Key decisions

- Postgres is the source of truth for job state. No Celery result backend.
- All three detectors (DCT, SIFT, D2PRL) plus fusion run in one task.
- No separate dispatcher service. Publish after commit, plus a sweeper that re-publishes stale jobs.
- Polling first. SSE only as a later upgrade.
- One origin for API and frontend (Next.js rewrites or Caddy) so session cookies just work.
- Keep the old sync endpoint behind a feature flag until cutover.
- Only claim on the resume what you built and measured.

## Data model

`jobs` table:

| Column | Notes |
|---|---|
| `id` | UUID, public job ID |
| `session_id` | Owner (FK to sessions) |
| `idempotency_key` | Unique with `session_id` |
| `request_hash` | Hash of file bytes + options, for 409 on mismatch |
| `status` | `queued`, `running`, `succeeded`, `failed`, `expired` |
| `failure_code` | `bad_image`, `modal_unavailable`, `timeout`, `malformed_mask`, `worker_lost`, `internal` |
| `failure_detail` | Short human-readable reason |
| `mode`, `options` | Existing request params |
| `input_path`, `result_path` | Files on shared volume, private generated names |
| `attempts`, `max_attempts` | Retry bounds |
| `lease_expires_at` | Set when a worker claims the job |
| `published_at` | Null means not yet sent to the broker |
| `modal_call_id` | Saved as soon as available |
| `created_at`, `started_at`, `finished_at`, `expires_at` | Timestamps |
| `queue_wait_ms`, `cpu_ms`, `modal_ms` | Stage timings for stats |

`sessions` table: `id`, `token_hash`, `created_at`. The raw token lives only in an HttpOnly, SameSite cookie.

## State machine

```
queued -> running -> succeeded
                  -> failed(code)
queued/running -> expired (cleanup)
running (lease expired) -> queued (if attempts < max) or failed(worker_lost)
```

An incomplete analysis must never be shown as a clean image. D2PRL failure means `failed`, not "no forgery found".

## API

- `POST /api/v1/jobs`: multipart image + mode + mask options, header `Idempotency-Key`. Returns `202` with `{job_id, status_url}` after the file and DB row are durable.
  - `409` if key reused with different inputs
  - `429` per-session outstanding job limit
  - `503` with `Retry-After` when global capacity is full
  - `400` for bad or oversized images
- `GET /api/v1/jobs/{id}`: lightweight status, timestamps, failure code, expiry.
- `GET /api/v1/jobs/{id}/result`: existing analysis schema when `succeeded`.
- `GET /api/v1/jobs/{id}/preview`: authorized preview image.
- `GET /api/v1/stats`: queue depth, oldest waiting job, p50/p95 stage timings, failure counts.
- `GET /healthz`: API up. `GET /readyz`: DB reachable and accepting jobs. Worker health checked separately.

All job endpoints check the session cookie. A job ID alone never grants access. Wrong session returns `404`.

---

## Phase 0: Baseline

- [x] Add a [GitHub Actions workflow](.github/workflows/ci.yml) that installs locked Python and frontend dependencies and runs pytest, TypeScript, and the Next.js build.
- [x] Run the isolated baseline Python suite and frontend type check. All 33 baseline tests passed.
- [x] Verify a local Next.js production build with webpack.
- [x] Confirm both jobs passed in [GitHub Actions](https://github.com/iamabd55/doppel/actions/runs/46372089806) for the Phase 0 implementation commit `d49e9eb`. CI installed from both lockfiles, ran pytest and TypeScript, and built the frontend with webpack.
- [x] Add [parity tests](tests/test_pipeline_baseline.py) for synthetic forged and authentic images in both analysis modes. The tests pin detector decisions, F1 to F5 masks, dimensions, and EXIF orientation through the synchronous API with real DCT and SIFT and a fixed D2PRL response.
- [x] Add [`DETECTOR_BACKEND=fake`](detector/d2prl/fake.py) with configurable D2PRL latency and simulated timeout, unavailability, and malformed masks. [Backend tests](tests/test_fake_detector.py)

**Done when:** CI is green and the parity test pins current outputs.

## Phase 1: Job API with a plain worker (core fix)

- [ ] Postgres + migrations (Alembic), `jobs` table
- [ ] `POST /jobs`: stream upload to temp file, validate by decoding with Pillow, set a pixel limit, finalize under a generated name
- [ ] Status and result endpoints
- [ ] Simple worker process that polls Postgres for `queued` jobs and runs the existing pipeline
- [ ] Atomic claim:
  ```sql
  UPDATE jobs
  SET status='running', attempts=attempts+1,
      lease_expires_at=now()+interval '10 min', started_at=now()
  WHERE id=:id AND status='queued'
  RETURNING *;
  ```
  Zero rows means someone else has it, so skip.
- [ ] Store the result file before marking `succeeded`
- [ ] Frontend: submit, then poll `GET /jobs/{id}` with backoff and jitter, pause in hidden tabs
- [ ] Feature flag `NEXT_PUBLIC_USE_JOBS`, old sync path stays

**Done when:** two concurrent uploads both get job IDs, no `503 busy`, both results come back correct.

## Phase 2: Sessions, quotas, idempotency, failure codes

- [ ] Session cookie (random token, hash stored, HttpOnly, SameSite)
- [ ] Ownership checks on every job endpoint
- [ ] Idempotency: unique `(session_id, idempotency_key)`, `request_hash` check, `409` on mismatch
- [ ] Admission control: take `pg_advisory_xact_lock`, count `queued + running` jobs, enforce global cap and per-session cap in the same transaction
- [ ] Semaphore per API process to cap uploads still being staged
- [ ] Failure codes wired through to the UI with readable messages
- [ ] Frontend generates one idempotency key per submission and reuses it on retry

**Done when:** a retried POST returns the same job, another session gets `404`, and the cap returns `429`/`503` correctly under parallel requests.

## Phase 3: RabbitMQ + Celery + sweeper (resume depth)

- [ ] Celery app, RabbitMQ broker, `acks_late`, prefetch 1, one worker slot to start
- [ ] After DB commit, publish the job ID, set `published_at`. Enable `confirm_publish`.
- [ ] Task = atomic claim, then run pipeline. Duplicate delivery hits zero rows and is acked and dropped.
- [ ] Set RabbitMQ `consumer_timeout` above the longest job time
- [ ] Sweeper (Celery beat or a loop):
  - republish jobs where `published_at` is null or stale
  - expired lease with `attempts < max` goes back to `queued`, otherwise `failed(worker_lost)`
  - delete expired files and rows
- [ ] Bounded retries for transient Modal errors within a job deadline
- [ ] Save `modal_call_id` as soon as the call is spawned, reconnect to it on retry
- [ ] Replace the Phase 1 plain worker

**Done when:** killing a worker mid-job recovers or fails explicitly within the deadline, and sending the same message twice produces exactly one result.

## Phase 4: Frontend recovery and UX

- [ ] Show `Uploading -> Queued -> Analyzing -> Complete` or a specific failure
- [ ] Store job ID in browser storage after `202`
- [ ] On refresh, restore the job and authorized preview, fetch result immediately if complete
- [ ] Show the expiry time in the UI
- [ ] Preserve the existing viewer and all five fusion mask choices

**Done when:** refresh while queued, then reopen the finished overlay and switch masks, all working.

## Phase 5: Docker Compose

- [ ] One backend Dockerfile, different commands for API, worker, beat/sweeper
- [ ] Separate production Dockerfile for Next.js
- [ ] Compose services: api, worker, sweeper, frontend, postgres, rabbitmq, one-shot `migrate`, proxy (if used)
- [ ] Named volumes for Postgres, RabbitMQ, analysis files
- [ ] Private network, only the proxy or frontend exposed
- [ ] `.dockerignore`: datasets, venv, credentials, D2PRL checkpoint
- [ ] Only the worker gets Modal credentials
- [ ] Health checks for API, readiness, worker
- [ ] `.env.example`, README quickstart

**Done when:** `docker compose up` works from a clean clone and accepted jobs survive `docker compose restart`.

## Phase 6: Tests, load test, CI tiers

Tests (use the fake detector, real Postgres and RabbitMQ):

| Test | Passes when |
|---|---|
| Parity | Queued result matches the old detector output |
| Simultaneous submissions | 5 overlapping uploads all get IDs, each gets its own result |
| Lost response | Retry returns same job |
| Duplicate delivery | Same message twice gives one result, completed job never overwritten |
| Worker crash | Job recovers or fails with `worker_lost` |
| Modal failure | Timeout, unavailable, malformed mask: bounded retries, correct failure code, later jobs continue |
| Overload | Cap hit gives right status, accepted jobs survive, status endpoints stay responsive |
| Isolation | Other session cannot read job, preview, or result |
| Cleanup | Expired files and results are inaccessible and deleted |

Load test (k6 or Locust, fake GPU, documented host):

- [ ] Target: 50 simultaneous valid submissions under capacity, zero lost accepted jobs
- [ ] Target: p95 status latency under 500 ms, p95 accept latency under 1 s after upload body arrives
- [ ] Ramp past capacity, stop, verify queue drains and every accepted ID is accounted for
- [ ] Compare 1 vs 2 worker slots, record jobs per minute and memory
- [ ] Record results and host spec in the README

CI tiers:

- **Every PR:** lint, Python tests, type check, build. After Phase 3, an integration job with Postgres and RabbitMQ service containers and a real Celery worker.
- **Deployment file changes:** build images, start Compose, Playwright smoke test (upload to result).
- **Manual `workflow_dispatch`:** load test and a small real-Modal check with a known forged image and its authentic counterpart. Keep paid GPU calls and credentials out of routine PRs.

**Done when:** all tests pass in CI and load test numbers are recorded from your own runs.

## Phase 7: Stretch (only if time)

- **SSE:** `GET /jobs/{id}/events`. Send current state on connect, then stream changes. The API handler checks the job row about once a second (or uses Postgres `LISTEN/NOTIFY`). Heartbeat every 15 to 30 s, disable proxy buffering, cap streams per session. Keep the plain GET endpoint as fallback.
- **Webhooks:** optional `callback_url` for server clients. Needs retries, signing, SSRF protection.
- **Object storage:** replace the shared volume when workers run on multiple hosts.
- **Metrics:** Prometheus/Grafana instead of the `/stats` endpoint.

## Privacy

Retention is new: queuing and refresh recovery need temporary storage. Proposed 24-hour retrieval window after completion, shown in the UI, enforced by the sweeper. Session-scoped access only.

## Resume rules

1. Only list what you built and ran. Be ready to answer "what happens if the worker dies mid-job?"
2. Numbers come from your own recorded runs. The targets above are not results until measured.
3. Keep the detection work first: DCT + SIFT + D2PRL fusion is the interesting part, the queue is the supporting story.

Draft bullet (fill N after Phase 6):

> Built Doppel, an image forgery detection service fusing DCT, SIFT, and D2PRL (GPU on Modal). Replaced a single-request lock with a Celery/RabbitMQ job pipeline backed by Postgres, sustaining N concurrent uploads with zero lost jobs; containerized with Docker Compose and tested in GitHub Actions CI.

## Order of work

Phase 0 -> 1 -> 2 (course-ready) -> 3 -> 4 -> 5 -> 6 (resume-ready) -> 7 (optional). Cut over the frontend to jobs only after Phase 4 passes, then retire the sync endpoint.