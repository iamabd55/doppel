# Doppel

Doppel detects and localizes copy-move forgery in natural images. The pipeline runs DCT and SIFT locally and D2PRL on Modal. FastAPI exposes their decisions, masks, and five fusion rules to Next.js.

## Release baseline

Tag `d2prl-hybrid-baseline` captures the synchronous pipeline before the queued-job migration. Each FastAPI process accepts one active analysis. An overlapping analysis receives HTTP 503 with code `busy` and `Retry-After: 1`. A D2PRL wait exceeding 120 seconds triggers a cancellation attempt and an explicit timeout response. [Implementation roadmap](PLAN.md)

The default viewer rule F1 flags an image if DCT or SIFT flags it. Select **F3 (any detector)** to include a D2PRL-only finding. F2 requires both classical detectors, F4 requires at least two of the three detectors, and F5 requires D2PRL plus at least one classical detector.

## Detector benchmarks

These historical spot checks measure individual detectors. CoMoFoD contributed ten forged/original pairs for each of translation, rotation, scaling, distortion, and combination. It is a development dataset because the classical detectors were tuned on it. The CASIA2 sample contains 20 copy-move images and 20 authentic images from the test split. Counts below show forged images correctly flagged and authentic images falsely flagged.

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

On mixed CoMoFoD forgeries, mean mask intersection-over-union was 0.444 for SIFT and 0.727 for D2PRL. D2PRL localized more of the marked region on average and also flagged more authentic images. The translation rows describe a subset of the same 100 CoMoFoD images. These small samples do not establish production accuracy or measure the five fusion rules. The original per-image benchmark outputs and one-off evaluation scripts were removed during repository cleanup.

## Repository layout

- `api/` serves uploads and returns detector decisions, fusion decisions, and PNG masks.
- `detector/dct/`, `detector/sift/`, and `detector/d2prl/` contain the three detectors. `detector/natural.py` runs the shared pipeline and fusion.
- `configs/` contains the classical detector settings.
- `scripts/` contains reusable dataset and classical evaluation tools.
- `frontend/` contains the Next.js interface.

## FastAPI backend for Next.js

The natural-image API runs locally without a database and returns all five fusion decisions. F1 (DCT OR SIFT) is the default display rule. The default sensitive mode uses an additional SIFT pass for transformed copies that the grayscale pass misses. Use `mode=calibrated` to use the locked DCT and SIFT settings from the earlier evaluation.

From the repository root, install the API dependencies and authenticate the Modal CLI. Deploy the D2PRL worker using the volume containing `/pretrain.pth`. The default volume is `d2prl-weights`. Set `D2PRL_MODAL_VOLUME` before deployment if you used another name.

```bash
uv sync --locked --group api
.venv/bin/modal setup
.venv/bin/modal deploy detector/d2prl/modal_worker.py
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

The worker loads the checkpoint once per GPU container. Analysis uploads are decoded and sent as an RGB PNG to the authenticated Modal worker, and the backend receives the resulting binary mask. To connect FastAPI to a differently named deployment, set `DOPPEL_D2PRL_APP`.

The server verifies the classical configuration and looks up the Modal worker during startup. A failed load leaves `/readyz` unavailable and prints the cause in the server log. Visit `http://127.0.0.1:8000/docs` for the typed API contract.

```bash
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/api/v1/capabilities
curl -fsS -F 'image=@photo.jpg' 'http://127.0.0.1:8000/api/v1/analyze?mask=F1&mask=d2prl'
```

For Next.js, send a `FormData` field named `image` and let the browser set the multipart header. Decode `masks[rule].data_base64` as a PNG and render it over the oriented image using the dimensions in the response. Use `mask=none` for decisions alone. JPEG, PNG, and single-frame WebP are supported. Images with transparency are composited on white. The default limits are 10 MiB per file, two million pixels, and 4,096 pixels on the longest side. Configure `DOPPEL_CORS_ORIGINS` as a comma-separated allowlist and the image limits with `DOPPEL_MAX_FILE_BYTES`, `DOPPEL_MAX_PIXELS`, and `DOPPEL_MAX_SIDE`. The default allowlist contains the localhost Next.js origins on port 3000. Direct analysis responses are not cached and the direct endpoint keeps no upload history.

Run `.venv/bin/python -m pytest -q` to check the API contract, fusion decisions and masks, and classical detectors.

## Next.js frontend

Start the FastAPI server as above. In a second terminal with Node.js 24, run:

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:3000 to upload a photo or try the edited sample. The browser sends the image to FastAPI only when you select **Analyze image**. The viewer keeps the photo and returned masks in memory. Switching layers or fusion rules uses the same response.

For deployment, set `NEXT_PUBLIC_API_ORIGIN` to the browser-accessible HTTPS API origin before `npm run build`, allow the frontend origin in `DOPPEL_CORS_ORIGINS`, and serve the built frontend with `npm start`. The sample is adapted from SpaceX’s public-domain [DSCOVR launch photo](https://www.flickr.com/photos/spacexphotos/16511594820/). The second tower was copied for this example. The annotated example uses the actual DCT and SIFT masks and matched SIFT points from the default detector settings. Both detectors flagged the supplied PNG and JPEG in a local check.

## Docker Compose quickstart (queued jobs)

Run the full stack (PostgreSQL, RabbitMQ, Alembic migrations, FastAPI, Celery worker, sweeper, and Next.js frontend) with Docker Compose:

```bash
cp .env.example .env
docker compose up --build
```

Open `http://localhost:3000`. By default `.env.example` uses `DETECTOR_BACKEND=fake` so you can test the full job queue without Modal GPU credentials. Set `DETECTOR_BACKEND=modal` and provide `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` in `.env` for real D2PRL inference. Only the `worker` service receives Modal credentials, and only `frontend` is exposed on port 3000 (proxying `/api/v1/*` internally to `api:8000` so session cookies share one origin).

Queued analysis stores the uploaded photo and its result for access from the same browser session. The default retention is 24 hours after the job finishes. The sweeper deletes expired files and job records. With Modal enabled, the worker sends a decoded copy to Modal for D2PRL inference.
