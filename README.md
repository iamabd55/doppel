<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="frontend/public/assets/doppel-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="frontend/public/assets/doppel.svg" />
    <img src="frontend/public/assets/doppel.svg" alt="Doppel" width="260" />
  </picture>
</p>

<p align="center">
  <a href="https://doppel-livid.vercel.app/"><b>Live demo</b></a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#architecture">Architecture</a> |
  <a href="#detectors-and-fusion">Detectors</a> |
  <a href="#d2prl-pretrained-model-weights">D2PRL weights</a> |
  <a href="#api">API</a> |
  <a href="#benchmarks">Benchmarks</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2404.17310"><img src="https://img.shields.io/badge/Paper-D2PRL%20(arXiv%3A2404.17310)-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="D2PRL paper" /></a>
  <a href="https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf"><img src="https://img.shields.io/badge/Paper-SIFT-6941a5?style=flat-square" alt="SIFT paper" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs" alt="Next.js 16" />
  <img src="https://img.shields.io/badge/Queue-Postgres%20%2B%20RabbitMQ%20%2B%20Celery-4169e1?style=flat-square" alt="Postgres + RabbitMQ + Celery" />
</p>

# Doppel

Doppel detects **copy-move forgery**: regions of a photo that were copied and pasted elsewhere in the same image.

Upload a photo (or try the built-in sample), then switch between the original and each detector's overlay. It runs three detectors and five fusion rules so you can see exactly which evidence triggered a flag.

## Features

- Three detectors: DCT, SIFT, and D2PRL (deep learning)
- Five fusion rules to combine detector outputs
- Mask overlays with adjustable opacity and zoom
- Hosted mode (synchronous) and Docker mode (queued with workers)
- Same detection code in both modes

## Quick start

You need Git and Docker with the Compose plugin.

```bash
git clone https://github.com/iamabd55/doppel.git
cd doppel
cp .env.example .env
docker compose up -d --build
docker compose ps
```

Open [localhost:3000](http://localhost:3000), choose **Try a sample**, then **Analyze image**. The results screen lets you select a detector, change overlay opacity, zoom, and compare fusion rules.

> [!NOTE]
> The example `.env` sets `DETECTOR_BACKEND=fake`. DCT and SIFT run for real on CPU, but the simulated D2PRL returns an empty mask. For a meaningful three-detector comparison, [enable D2PRL](#enable-d2prl).

Useful commands:

```bash
# Watch a job move through the API and worker
docker compose logs -f api worker

# Check API readiness from inside the Compose network
docker compose exec api python -c "from urllib.request import urlopen; print(urlopen('http://localhost:8000/readyz').read().decode())"

# Stop the stack and preserve its named volumes
docker compose down
```

## Architecture

Doppel has two execution paths that share the same detection and fusion code.

### Hosted demo (synchronous)

Next.js runs on Vercel and FastAPI on Railway. One analysis runs at a time per API process, and the result comes back in the same request.

```mermaid
flowchart LR
    B[Browser] --> V[Next.js<br/>Vercel]
    V -->|POST /api/v1/analyze| R[FastAPI<br/>Railway]
    R --> P[Detection pipeline]
    P -->|result| R
    R -->|result in same request| V
```

### Docker Compose (queued)

Many users can submit jobs while a worker is busy.

![Queued mode architecture](docs/images/queued-mode.png)

1. The web app uploads the photo to FastAPI.
2. FastAPI validates it, saves the photo and job to storage (PostgreSQL for job status and ownership, a shared volume for photos and results), and returns a job ID with HTTP `202`.
3. FastAPI sends the job ID to RabbitMQ.
4. RabbitMQ delivers it to a Celery worker.
5. The worker reads the photo, runs the detection pipeline, and saves the result.
6. The browser polls with a session cookie, so results survive a refresh.

A background sweeper recovers expired worker leases, republishes stale jobs, and deletes uploads and results after expiry (normally 24 hours after completion). Default limits are five active jobs per session and 50 globally.

## Detectors and fusion

Before analysis, Doppel applies EXIF orientation and composites transparency onto white. Each detector produces an image-level flag and a binary mask aligned to the oriented photo.

![Detection pipeline](docs/images/detection-pipeline.png)

| Detector | What it looks for |
| --- | --- |
| **DCT** (Discrete Cosine Transform) | Overlapping blocks with similar frequency patterns and consistent displacement. Best suited to translated copies. |
| **SIFT** (Scale-Invariant Feature Transform) | Distinctive keypoints with geometrically consistent matches. Can recover copies after rotation, resizing, or reflection. |
| **D2PRL** (Deep PatchMatch and Pairwise Ranking Learning) | Learned cross-scale patch correspondences. The Modal worker runs the pretrained network at 448 x 448 and maps its mask back to the photo. |

| Rule | When the image is flagged | Overlay |
| --- | --- | --- |
| **F1** (default) | DCT or SIFT | Union of classical masks |
| **F2** | DCT and SIFT | Intersection of classical masks |
| **F3** (sensitive) | Any detector | Union of all flagged masks |
| **F4** (strict) | At least two detectors flag the image | Union of flagged masks once the image passes the vote |
| **F5** | D2PRL and at least one classical detector | Overlap of D2PRL with the combined classical mask |

F4 votes at the image level, so two detectors can flag different regions and still pass the vote. The API's `mode=sensitive` and `mode=calibrated` settings control classical detector parameters separately from the fusion overlay. D2PRL coverage is the fraction of highlighted pixels.

Use the overlays to guide inspection, not as proof. In the launch sample, the tower lattice creates natural matches and the dark lower section of the copied tower is missed. A flag can reflect repeated scenery, and an edit can extend beyond its mask.

## D2PRL pretrained model weights

Doppel uses the D2PRL authors' pretrained checkpoint, `pretrain.pth` (about 516 MiB). The authors distribute it through Baidu Netdisk, which requires a Baidu account. Their repository lists the download link and extraction code: [official D2PRL weights](https://github.com/byc33/D2PRL#pretrained-models).

If you cannot access Baidu, request a download link for the D2PRL pretrained weights (`pretrain.pth`) by email: [arehmanali000@gmail.com](mailto:arehmanali000@gmail.com?subject=Doppel%20D2PRL%20weights)

### Enable D2PRL

1. Place the checkpoint at `d2prl_weights/pretrain.pth` in your local checkout.
2. With Python 3.11 and `uv` installed, authenticate to your Modal workspace. Create the volume once, upload the checkpoint, and deploy the GPU worker:

   ```bash
   uv sync --locked --group api
   .venv/bin/modal setup
   .venv/bin/modal volume create d2prl-weights
   .venv/bin/modal volume put d2prl-weights d2prl_weights/pretrain.pth /pretrain.pth
   .venv/bin/modal deploy detector/d2prl/modal_worker.py
   ```

3. In the root `.env`, set `DETECTOR_BACKEND=modal`, `DOPPEL_D2PRL_APP=doppel-d2prl`, and the `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` for that workspace. Keep these values outside Git. Compose passes them to the API and worker. The GPU container mounts the volume at `/models` and loads `/models/pretrain.pth`.
4. Run `docker compose up -d` to apply the settings. Analyze the sample and open **D2PRL > View mask** to inspect the model output.

## Run without Docker

For frontend or detector development, start the synchronous API and frontend in separate terminals. Use Python 3.11, `uv`, and Node.js 24. On Debian or Ubuntu, OpenCV may also need the system libraries listed in [Dockerfile.backend](Dockerfile.backend).

**Terminal 1: API**, from the repository root:

```bash
uv sync --locked --group api --group dev
DETECTOR_BACKEND=fake .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**Terminal 2: frontend**, from the repository root:

```bash
cd frontend
npm ci
NEXT_PUBLIC_USE_JOBS=false NEXT_PUBLIC_API_ORIGIN=http://127.0.0.1:8000 npm run dev
```

Visit [localhost:3000](http://localhost:3000). Synchronous mode uses a single HTTP request and needs only the frontend and API. For real inference, start the API with `DETECTOR_BACKEND=modal` and credentials available to its process.

## Hosted deployment

| Service | Setup |
| --- | --- |
| **Railway** (FastAPI) | Build from the repo root with `RAILWAY_DOCKERFILE_PATH=Dockerfile.backend`. Set the start command to `/bin/sh -c 'exec uvicorn api.main:app --host 0.0.0.0 --port "$PORT"'` and health check to `/readyz`. Set the four Modal variables from the setup above and `DOPPEL_CORS_ORIGINS` to the exact production frontend origin, including HTTPS and without a trailing slash. |
| **Vercel** (Next.js) | Set the project root to `frontend`, use Node.js 24, and build with `npx next build --webpack`. Set `NEXT_PUBLIC_USE_JOBS=false`, `NEXT_PUBLIC_API_ORIGIN` to the Railway HTTPS origin, and `DOPPEL_SITE_ORIGIN` to the frontend origin. Redeploy after changing build-time variables. |
| **Modal** (D2PRL) | Deploy the GPU class and weight volume in the same Modal workspace used by Railway. Each real analysis sends the photo to Modal for inference. |

For a **queued deployment**, provision the services and shared storage in [compose.yaml](compose.yaml). Build the frontend with `NEXT_PUBLIC_USE_JOBS=true` and `DOPPEL_INTERNAL_API_ORIGIN` pointing to the API. Next.js proxies requests under `/api/v1` so the session cookie stays on the frontend origin.

## API

Uploads use a multipart field named `image`. The defaults accept JPEG, PNG, and WebP up to **10 MiB**, **2,000,000 pixels**, and **4,096 pixels on the longest side**. Query `/api/v1/capabilities` to read the limits of a running instance.

| Method and path | Purpose |
| --- | --- |
| `GET /healthz`, `GET /readyz` | Process liveness and detector pipeline readiness |
| `GET /api/v1/capabilities` | Formats, upload limits, available masks, and default rule |
| `POST /api/v1/analyze` | Synchronous analysis. Returns decisions and requested masks, or `503` if the process is busy. |
| `POST /api/v1/jobs` | Queued analysis. Returns `202` and a job ID. Reuse an `Idempotency-Key` for retries of the same submission in the same session. |
| `GET /api/v1/jobs/{id}` | Job state and timestamps |
| `GET /api/v1/jobs/{id}/preview`, `GET /api/v1/jobs/{id}/result` | Session-owned photo and completed analysis |
| `GET /api/v1/stats` | Queue depth, wait time, processing times, and failure counts in queued mode |

A minimal smoke test against the standalone API, run from the repository root:

```bash
curl --fail http://127.0.0.1:8000/readyz
curl --fail -F 'image=@frontend/public/assets/launch-study.png' \
  'http://127.0.0.1:8000/api/v1/analyze?mask=none'
```

Use repeated query parameters such as `?mask=sift&mask=F4` to retrieve base64-encoded PNG masks with the decisions. For the Compose stack, use `http://localhost:3000/api/v1/...` from the host.

## Benchmarks

These checks score each detector separately. End-to-end accuracy for the fusion rules has not been measured.

- **CASIA2 test:** 20 copy-move and 20 authentic images.
- **CoMoFoD translation:** 10 forged and 10 authentic images.
- **CoMoFoD mixed:** 50 forged and 50 authentic images covering translation, rotation, scaling, distortion, and combined transformations.

CoMoFoD also informed classical detector tuning.

| Sample | Detector | False alarms on authentic | Precision among flags | Recall on forged |
| --- | --- | ---: | ---: | ---: |
| CASIA2 test | DCT | 0/20 (0%) | 5/5 (100%) | 5/20 (25%) |
| CASIA2 test | SIFT | 3/20 (15%) | 14/17 (82.4%) | 14/20 (70%) |
| CASIA2 test | D2PRL | 2/20 (10%) | 16/18 (88.9%) | 16/20 (80%) |
| CoMoFoD translation | DCT | 0/10 (0%) | 9/9 (100%) | 9/10 (90%) |
| CoMoFoD translation | SIFT | 4/10 (40%) | 8/12 (66.7%) | 8/10 (80%) |
| CoMoFoD translation | D2PRL | 6/10 (60%) | 10/16 (62.5%) | 10/10 (100%) |
| CoMoFoD mixed | SIFT | 9/50 (18%) | 41/50 (82%) | 41/50 (82%) |
| CoMoFoD mixed | D2PRL | 16/50 (32%) | 47/63 (74.6%) | 47/50 (94%) |

On the mixed forged images, mean mask IoU was **0.444 for SIFT** and **0.727 for D2PRL**. IoU measures overlap with the annotated region. Precision depends on how common edits are in the sample.

[Recorded benchmark counts](https://github.com/iamabd55/doppel/blob/d2prl-hybrid-baseline/README.md#detector-benchmarks) | [Methodology and confidence intervals](https://doppel-livid.vercel.app/methodology#benchmarks)

## Tests and CI

From the root, run the Python tests, then check and build the frontend:

```bash
uv sync --locked --group api --group dev
uv run --no-sync python -m pytest -q
(cd frontend && npm ci && npm run typecheck && npx next build --webpack)
```

PostgreSQL integration tests truncate the jobs and sessions tables, so use a dedicated test database. With its `DATABASE_URL` exported, run:

```bash
uv run --no-sync alembic upgrade head
uv run --no-sync python -m pytest tests/test_jobs.py -v
```

To exercise admission limits against the running Compose stack, use the simulated backend and run:

```bash
uv run --no-sync python scripts/load_test.py --url http://localhost:3000 --count 50 --overload 70
```

GitHub Actions checks Python behavior, frontend types and production builds, database integration with PostgreSQL and RabbitMQ, and Docker builds. A manual workflow run also exercises the queue under load. See the [CI workflow](.github/workflows/ci.yml).

## Repository map

| Path | Contents |
| --- | --- |
| [frontend/](frontend/) | Next.js landing page, upload flow, analysis progress, mask viewer, and methodology |
| [api/](api/) | FastAPI routes, image validation, synchronous analysis, and job admission |
| [detector/](detector/) | DCT, SIFT, D2PRL clients and GPU worker, detection pipeline, and fusion |
| [jobs/](jobs/), [alembic/](alembic/) | Job storage, workers, recovery, cleanup, and database migrations |
| [configs/](configs/) | Calibrated classical parameters and checksum |
| [scripts/](scripts/), [tests/](tests/) | Dataset and evaluation tools, load testing, and automated checks |

## Credits

The sample uses a duplicated tower added to SpaceX's public-domain [DSCOVR launch photograph](https://www.flickr.com/photos/spacexphotos/16511594820/).
