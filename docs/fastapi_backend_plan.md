# Doppel FastAPI backend plan

**Status** Implemented. See the [README](../README.md) for local launch and Modal setup.

## Scope and database decision

Build a Python JSON API for analyzing one natural image at a time. The later Next.js frontend can upload a file, choose a fusion rule to display, and render a localization overlay. The original Flask demo was later retired during repository cleanup and remains available in Git history.

**No database for v1.** Analysis starts and finishes within one request. The response carries the decisions and requested masks, and the service does not retain uploads or results after sending it. The request ID correlates logs and errors. It is not a result lookup key. A browser that needs to display the result again can keep it in application state. Revisit storage if the product adds analysis history, accounts, sharing, or durable background jobs. A future implementation can store metadata in a relational database and image blobs in object storage if those features require persistence.

## API contract

Use `/api/v1` for frontend-facing routes. Return typed JSON and publish the schema through FastAPI's built-in OpenAPI endpoint.

| Method and path | Purpose | Success |
|---|---|---|
| `GET /healthz` | Check whether the server responds | `200` with `status: "ok"` |
| `GET /readyz` | Check whether the pipeline is loaded and ready | `200` with `status: "ready"` |
| `GET /api/v1/capabilities` | Discover formats, input limits, detector names, fusion rules, mask options, and the active model version | `200` with the capabilities object |
| `POST /api/v1/analyze` | Upload one image as multipart field `image` and run DCT, SIFT, D2PRL, and F1–F5 | `200` with decisions and requested masks |
| `GET /openapi.json`, `GET /docs` | Machine-readable contract and interactive API reference | Built-in FastAPI responses |

### Analysis request

- Upload one JPEG, PNG, or WebP image. Support grayscale and RGB and normalize them to a single RGB representation. Reject animated and multipage inputs. Convert alpha images to RGB with one documented conversion policy. Apply EXIF orientation before inference.
- Accept repeated optional `mask` query parameters from `dct`, `sift`, `d2prl`, and `F1` through `F5`. Default to `F1`. Allow `mask=none` by itself for decisions only. Deduplicate mask requests.
- Start with configurable limits of 10 MiB per file, 2 million decoded pixels, and 4,096 pixels on the longest side. Allow a bounded amount of multipart overhead. Check decoded dimensions before loading pixel data. Keep images at their accepted decoded size for classical inference. Measure latency and peak resource use before changing limits.

### Analysis response

| Field | Meaning |
|---|---|
| `request_id` | Opaque request identifier, also returned in `X-Request-ID` |
| `width`, `height` | Dimensions in the oriented image used for inference and masks |
| `pipeline_version` | Identifier for the implementation and locked detector configuration |
| `default_rule` | `F1`, calibrated DCT OR SIFT |
| `detectors` | Decisions for `dct`, `sift`, and `d2prl`, each with a boolean `flagged`. D2PRL also returns `mask_area_fraction`, the fraction of the image highlighted by its final binary mask. |
| `fusion` | Decisions for every rule from `F1` to `F5`, each with a boolean `flagged` |
| `masks` | Object keyed by the requested IDs. Each entry contains `media_type: "image/png"` and a base64-encoded grayscale binary PNG at the returned dimensions. Pixel values are 0 and 255. |

Return an all-zero mask when requested and the result has no localized pixels. Preserve the pipeline's distinction between an image-level flag and mask overlap. For example, F2 can flag an image when DCT and SIFT both vote positive even if their masks do not intersect. The frontend can decode PNGs to browser blobs and draw them against the oriented upload. The service should use `Cache-Control: no-store` on analysis responses.

### Error contract

Use a stable JSON envelope with `request_id`, `error.code`, and `error.message`. Return 413 for byte or dimension limits, 415 for unsupported image formats, 422 for missing fields, invalid options or unreadable images, and 503 for unready or saturated inference. A busy response should include `Retry-After`. Return a generic 500 to clients on unexpected failures and log the details server-side without image contents or upload filenames.

## Detector and runtime decisions

- Run DCT and SIFT locally through `detector.natural.NaturalPipeline`. Call the authenticated Modal D2PRL worker for an aligned binary mask. Return all five fusion decisions and default the viewer to F1.
- Initialize the pipeline in the FastAPI lifespan. Use one Uvicorn worker and one in-flight request slot. Run decoding, local detectors, remote inference, and mask encoding off the event loop.
- Deploy `detector/d2prl/modal_worker.py` with the volume that holds `pretrain.pth`. The worker loads the checkpoint once per GPU container.
- Enforce the request-body limit at the ASGI boundary before multipart parsing. Validate the decoded format and pixel budget rather than trusting the extension or MIME header. Close upload handles and discard temporary data on success and error. Accept uploaded bytes only. Log request ID, status, dimensions, pipeline version, and elapsed time.
- Bind to localhost for the first integration. Configure an explicit CORS origin allowlist for direct browser calls in development. A later Next.js server proxy can forward requests over a private connection. Public hosting would require a separate access-control and rate-limit decision. [FastAPI file uploads](https://fastapi.tiangolo.com/tutorial/request-files/) · [FastAPI CORS](https://fastapi.tiangolo.com/tutorial/cors/) · [FastAPI body limits](https://fastapi.tiangolo.com/advanced/request-body-limits/)

## Implementation and acceptance

1. Add an `api/` package with a FastAPI app factory, typed schemas, settings, image handling, and the routes above. Document setup, local launch, a sample upload request, and the contract for Next.js in the README.
2. Add API tests for health, readiness, capabilities, OpenAPI, upload validation, stable errors, byte and dimension limits, invalid mask IDs, busy handling, and mask encoding. Use a stub only in contract and failure-path tests to keep them deterministic. [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/) · [Testing lifespan](https://fastapi.tiangolo.com/advanced/testing-events/)
3. Upload a forged image and its authentic counterpart through Next.js. Check the three detector cards, all five fusion choices, and the alignment of returned masks.
4. Verify that the frontend reports worker failure as an unavailable analysis. Check cold and warm request timings before public deployment.
