"""Unit and Postgres integration tests for the durable job pipeline."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
import os
from pathlib import Path
from uuid import uuid4

from httpx import ASGITransport, AsyncClient
import numpy as np
from PIL import Image
import pytest

from api.main import Settings, create_app
from detector.d2prl import D2PRLMalformedMask, D2PRLTimeout, D2PRLUnavailable
from detector.d2prl.fake import connect_fake
from detector.natural import NaturalPipeline
from jobs import maintenance, worker
from jobs.store import connection

HAS_POSTGRES = bool(os.getenv("DATABASE_URL"))


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _png_bytes(size=(64, 64), forged=False) -> bytes:
    rng = np.random.default_rng(7)
    pixels = rng.integers(10, 235, size=(size[1], size[0], 3), dtype=np.uint8)
    if forged:
        pixels[32:52, 32:52] = pixels[4:24, 4:24]
    out = BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    return out.getvalue()


@asynccontextmanager
async def _api_client(settings=None):
    app = create_app(
        settings=settings or Settings(),
        pipeline_factory=lambda: NaturalPipeline(connect_fake(latency_ms=0, failure="none")),
    )
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            yield client


def test_run_analysis_maps_failures(tmp_path, monkeypatch):
    """Verify worker failure code mapping and retry vs terminal failure behavior."""
    monkeypatch.setenv("DOPPEL_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("DETECTOR_BACKEND", "fake")
    worker.get_pipeline.cache_clear()

    recorded = []

    def fake_finish(job, status, *, result_path=None, code=None, cpu_ms=None, modal_ms=None):
        recorded.append((status, code, result_path))
        return 1

    monkeypatch.setattr(worker, "finish_job", fake_finish)

    # 1. Bad image -> bad_image (terminal)
    bad_file = tmp_path / "bad.png"
    bad_file.write_bytes(b"not-an-image")
    job = {
        "id": uuid4(),
        "input_path": str(bad_file),
        "options": ["F1"],
        "mode": "sensitive",
        "attempts": 1,
        "max_attempts": 3,
        "modal_call_id": None,
        "created_at": datetime.now(timezone.utc),
    }
    worker.run_analysis(job)
    assert recorded[-1][:2] == ("failed", "bad_image")

    # 2. Transient timeout with attempts < max_attempts -> re-queued
    good_file = tmp_path / "good.png"
    good_file.write_bytes(_png_bytes())
    job["input_path"] = str(good_file)

    class TimeoutPipeline:
        def infer(self, *args, **kwargs):
            raise D2PRLTimeout("timeout")

        def predict_sensitive(self, rgb):
            self.infer({})

    monkeypatch.setattr(worker, "get_pipeline", lambda: TimeoutPipeline())
    worker.run_analysis(job)
    assert recorded[-1][:2] == ("queued", None)

    # 3. Exhausted attempts -> failed(timeout)
    job["attempts"] = 3
    worker.run_analysis(job)
    assert recorded[-1][:2] == ("failed", "timeout")

    # 4. Malformed mask -> terminal failed(malformed_mask)
    class MalformedPipeline:
        def infer(self, *args, **kwargs):
            raise D2PRLMalformedMask("bad mask")

        def predict_sensitive(self, rgb):
            self.infer({})

    job["attempts"] = 1
    monkeypatch.setattr(worker, "get_pipeline", lambda: MalformedPipeline())
    worker.run_analysis(job)
    assert recorded[-1][:2] == ("failed", "malformed_mask")

    # 5. Modal unavailable -> terminal when attempts == max_attempts
    class UnavailablePipeline:
        def infer(self, *args, **kwargs):
            raise D2PRLUnavailable("down")

        def predict_sensitive(self, rgb):
            self.infer({})

    job["attempts"] = 3
    monkeypatch.setattr(worker, "get_pipeline", lambda: UnavailablePipeline())
    worker.run_analysis(job)
    assert recorded[-1][:2] == ("failed", "modal_unavailable")


@pytest.fixture
def clean_db(tmp_path, monkeypatch):
    if not HAS_POSTGRES:
        pytest.skip("DATABASE_URL is not set; skipping Postgres integration tests")
    monkeypatch.setenv("DOPPEL_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("DOPPEL_JOB_DISPATCH", "poll")
    monkeypatch.setenv("DETECTOR_BACKEND", "fake")
    monkeypatch.setenv("DOPPEL_FAKE_LATENCY_MS", "0")
    monkeypatch.setenv("DOPPEL_FAKE_FAILURE", "none")
    worker.get_pipeline.cache_clear()
    with connection() as conn:
        conn.execute("TRUNCATE TABLE jobs, sessions CASCADE")
    yield tmp_path
    with connection() as conn:
        conn.execute("TRUNCATE TABLE jobs, sessions CASCADE")
    worker.get_pipeline.cache_clear()


@pytest.mark.anyio
async def test_parity_and_simultaneous_submissions(clean_db):
    image = _png_bytes(forged=True)
    async with _api_client() as client:
        sync_resp = await client.post(
            "/api/v1/analyze?mask=F1&mask=d2prl",
            files={"image": ("sample.png", image, "image/png")},
        )
        assert sync_resp.status_code == 200
        sync_body = sync_resp.json()

        # Submit 5 overlapping uploads
        responses = await asyncio.gather(
            *[
                client.post(
                    "/api/v1/jobs?mask=F1&mask=d2prl",
                    files={"image": (f"sample-{i}.png", image, "image/png")},
                )
                for i in range(5)
            ]
        )
        assert all(r.status_code == 202 for r in responses)
        job_ids = [r.json()["job_id"] for r in responses]
        assert len(set(job_ids)) == 5

        while worker.poll_once():
            pass

        for r in responses:
            jid = r.json()["job_id"]
            cookies = r.cookies
            status_resp = await client.get(f"/api/v1/jobs/{jid}", cookies=cookies)
            assert status_resp.status_code == 200
            assert status_resp.json()["status"] == "succeeded"

            result_resp = await client.get(f"/api/v1/jobs/{jid}/result", cookies=cookies)
            assert result_resp.status_code == 200
            body = result_resp.json()
            assert body["detectors"] == sync_body["detectors"]
            assert body["fusion"] == sync_body["fusion"]
            assert body["masks"] == sync_body["masks"]

            preview_resp = await client.get(f"/api/v1/jobs/{jid}/preview", cookies=cookies)
            assert preview_resp.status_code == 200
            assert preview_resp.content == image


@pytest.mark.anyio
async def test_idempotency_and_session_isolation(clean_db):
    img_a = _png_bytes(size=(64, 64))
    img_b = _png_bytes(size=(48, 48))

    async with _api_client() as client_a, _api_client() as client_b:
        r1 = await client_a.post(
            "/api/v1/jobs",
            files={"image": ("a.png", img_a, "image/png")},
            headers={"Idempotency-Key": "key-1"},
        )
        assert r1.status_code == 202
        job_id = r1.json()["job_id"]

        # Retry with same key & same image returns same job_id
        r2 = await client_a.post(
            "/api/v1/jobs",
            files={"image": ("a.png", img_a, "image/png")},
            headers={"Idempotency-Key": "key-1"},
        )
        assert r2.status_code == 202
        assert r2.json()["job_id"] == job_id

        # Same key with different image returns 409
        r3 = await client_a.post(
            "/api/v1/jobs",
            files={"image": ("b.png", img_b, "image/png")},
            headers={"Idempotency-Key": "key-1"},
        )
        assert r3.status_code == 409

        # Other session gets 404 on status, result, preview
        assert (await client_b.get(f"/api/v1/jobs/{job_id}")).status_code == 404
        assert (await client_b.get(f"/api/v1/jobs/{job_id}/result")).status_code == 404
        assert (await client_b.get(f"/api/v1/jobs/{job_id}/preview")).status_code == 404


@pytest.mark.anyio
async def test_duplicate_delivery_and_worker_crash_recovery(clean_db):
    image = _png_bytes()
    async with _api_client() as client:
        resp = await client.post("/api/v1/jobs", files={"image": ("a.png", image, "image/png")})
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        # Duplicate delivery: running twice produces one result and second call is a no-op
        worker.run_job(job_id)
        worker.run_job(job_id)

        assert (await client.get(f"/api/v1/jobs/{job_id}")).json()["status"] == "succeeded"

        # Simulate crashed worker with expired lease
        r2 = await client.post("/api/v1/jobs", files={"image": ("b.png", image, "image/png")})
        crashed_id = r2.json()["job_id"]
        with connection() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'running', attempts = 1,
                    lease_expires_at = now() - interval '1 minute'
                WHERE id = %s
                """,
                (crashed_id,),
            )
        maintenance.recover_expired_leases()
        assert (await client.get(f"/api/v1/jobs/{crashed_id}")).json()["status"] == "queued"

        # Exhausted attempts -> failed(worker_lost)
        with connection() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'running', attempts = max_attempts,
                    lease_expires_at = now() - interval '1 minute'
                WHERE id = %s
                """,
                (crashed_id,),
            )
        maintenance.recover_expired_leases()
        status_body = (await client.get(f"/api/v1/jobs/{crashed_id}")).json()
        assert status_body["status"] == "failed"
        assert status_body["failure_code"] == "worker_lost"


@pytest.mark.anyio
async def test_overload_caps_and_cleanup(clean_db, monkeypatch):
    monkeypatch.setenv("DOPPEL_SESSION_MAX_JOBS", "2")
    monkeypatch.setenv("DOPPEL_GLOBAL_MAX_JOBS", "3")
    image = _png_bytes()

    async with _api_client() as client_a, _api_client() as client_b:
        r1 = await client_a.post("/api/v1/jobs", files={"image": ("1.png", image, "image/png")})
        r2 = await client_a.post("/api/v1/jobs", files={"image": ("2.png", image, "image/png")})
        assert r1.status_code == 202 and r2.status_code == 202

        # 3rd active job in same session -> 429
        r3 = await client_a.post("/api/v1/jobs", files={"image": ("3.png", image, "image/png")})
        assert r3.status_code == 429

        # Different session takes the 3rd global slot -> 202, 4th -> 503 with Retry-After
        r4 = await client_b.post("/api/v1/jobs", files={"image": ("4.png", image, "image/png")})
        assert r4.status_code == 202
        r5 = await client_b.post("/api/v1/jobs", files={"image": ("5.png", image, "image/png")})
        assert r5.status_code == 503
        assert "retry-after" in r5.headers

        # Expire job 1 and verify cleanup deletes files and row
        jid = r1.json()["job_id"]
        with connection() as conn:
            row = conn.execute("SELECT input_path FROM jobs WHERE id = %s", (jid,)).fetchone()
            input_path = Path(row["input_path"])
            assert input_path.exists()
            conn.execute(
                "UPDATE jobs SET expires_at = %s WHERE id = %s",
                (datetime.now(timezone.utc) - timedelta(seconds=10), jid),
            )
        maintenance.expire_stale_jobs()
        assert not input_path.exists()
        assert (await client_a.get(f"/api/v1/jobs/{jid}")).status_code == 404
