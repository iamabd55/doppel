"""Durable analysis job endpoints with sessions, idempotency, and admission control."""

import asyncio
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
from typing import Annotated
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, File, Header, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from api.main import (
    DEFAULT_RULE,
    FORMATS,
    AnalysisError,
    ErrorResponse,
    MaskId,
    ModeId,
    Settings,
    error_response,
)
from jobs.store import connection, fsync_dir, storage_root

logger = logging.getLogger("uvicorn.error")
CHUNK_BYTES = 64 * 1024
FORMAT_EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
SESSION_COOKIE = "doppel_session"
ADMISSION_LOCK_KEY = "doppel_admission"


def _int_env(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


class JobAccepted(BaseModel):
    job_id: str
    status_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    failure_code: str | None = None
    failure_detail: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    expires_at: datetime | None = None


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_and_hash_file(temp_path: Path, settings: Settings) -> tuple[str, str]:
    """Decode and validate an uploaded image file, returning (format, sha256)."""
    try:
        with Image.open(temp_path) as image:
            fmt = image.format
            if fmt not in FORMATS:
                raise AnalysisError(415, "unsupported_format", "Upload a JPEG, PNG, or WebP image.")
            width, height = image.size
            if max(width, height) > settings.max_side or width * height > settings.max_pixels:
                raise AnalysisError(413, "image_too_large", "Image dimensions exceed the decoded size limit.")
            if getattr(image, "n_frames", 1) != 1:
                raise AnalysisError(415, "unsupported_format", "Upload a single-frame image.")
            ImageOps.exif_transpose(image).load()
    except AnalysisError:
        raise
    except Image.DecompressionBombError as exc:
        raise AnalysisError(413, "image_too_large", "Image dimensions exceed the decoded size limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise AnalysisError(422, "invalid_image", "The uploaded image could not be decoded.") from exc

    digest = hashlib.sha256()
    with temp_path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return fmt, digest.hexdigest()


async def _stage_upload(image: UploadFile, settings: Settings, job_id: UUID) -> tuple[Path, str, str]:
    """Stream upload to a temp file, validate with Pillow, and finalize under a private name."""
    root = storage_root()
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = tmp_dir / f"upload-{job_id}-{uuid4().hex}.part"
    total = 0
    try:
        with temp_path.open("wb") as out:
            while chunk := await image.read(CHUNK_BYTES):
                total += len(chunk)
                if total > settings.max_file_bytes:
                    raise AnalysisError(413, "upload_too_large", "Image exceeds the file size limit.")
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if total == 0:
            raise AnalysisError(422, "invalid_image", "The uploaded image could not be decoded.")

        fmt, file_hash = await anyio.to_thread.run_sync(_validate_and_hash_file, temp_path, settings)
        final_path = root / f"input-{job_id}{FORMAT_EXT[fmt]}"
        os.replace(temp_path, final_path)
        fsync_dir(root)
        return final_path, fmt, file_hash
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _parse_uuid(value: str) -> UUID | None:
    try:
        return UUID(value)
    except ValueError:
        return None


def _lookup_session_id(conn, raw_token: str | None) -> UUID | None:
    if not raw_token:
        return None
    row = conn.execute(
        "SELECT id FROM sessions WHERE token_hash = %s",
        (_hash_token(raw_token),),
    ).fetchone()
    return row["id"] if row is not None else None


def _cookie_secure(request: Request) -> bool:
    env = os.getenv("DOPPEL_COOKIE_SECURE")
    if env is not None:
        return env.lower() in {"1", "true", "yes"}
    return request.url.scheme == "https"


def create_jobs_router(settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/api/v1")
    staging_slots = asyncio.Semaphore(_int_env("DOPPEL_MAX_STAGING_UPLOADS", 16))

    @router.post(
        "/jobs",
        response_model=JobAccepted,
        status_code=202,
        responses={status: {"model": ErrorResponse} for status in (400, 409, 413, 415, 422, 429, 503)},
    )
    async def create_job(
        request: Request,
        image: Annotated[UploadFile, File()],
        mask: Annotated[list[MaskId] | None, Query()] = None,
        mode: Annotated[ModeId, Query()] = "sensitive",
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ):
        request_id = request.state.request_id
        requested = list(dict.fromkeys(mask if mask is not None else [DEFAULT_RULE]))
        if "none" in requested and len(requested) != 1:
            return error_response(request_id, 422, "invalid_mask", "Use mask=none by itself.")
        options = [] if requested == ["none"] else requested
        if idempotency_key is not None and len(idempotency_key) > 128:
            return error_response(request_id, 422, "invalid_idempotency_key", "Idempotency-Key is too long.")

        try:
            await asyncio.wait_for(staging_slots.acquire(), timeout=0.1)
        except TimeoutError:
            await image.close()
            return error_response(
                request_id,
                503,
                "busy",
                "Too many uploads are in progress. Try again shortly.",
                {"Retry-After": "2"},
            )

        job_id = uuid4()
        input_path: Path | None = None
        try:
            input_path, _, file_hash = await _stage_upload(image, settings, job_id)
        except AnalysisError as exc:
            await image.close()
            return error_response(request_id, exc.status, exc.code, str(exc))
        except Exception:
            await image.close()
            logger.exception("Failed to stage upload request_id=%s", request_id)
            return error_response(request_id, 503, "service_unavailable", "Could not stage the uploaded image.")
        finally:
            staging_slots.release()

        await image.close()
        request_hash = hashlib.sha256(
            f"{file_hash}:{mode}:{','.join(options)}".encode("utf-8")
        ).hexdigest()
        raw_token = request.cookies.get(SESSION_COOKIE)
        session_cap = _int_env("DOPPEL_SESSION_MAX_JOBS", 5)
        global_cap = _int_env("DOPPEL_GLOBAL_MAX_JOBS", 50)

        def admit_job():
            with connection() as conn:
                session_id = _lookup_session_id(conn, raw_token)
                new_token = None
                if session_id is None:
                    new_token = secrets.token_urlsafe(32)
                    session_id = uuid4()
                    conn.execute(
                        "INSERT INTO sessions (id, token_hash) VALUES (%s, %s)",
                        (session_id, _hash_token(new_token)),
                    )

                if idempotency_key is not None:
                    existing = conn.execute(
                        """
                        SELECT id, request_hash
                        FROM jobs
                        WHERE session_id = %s AND idempotency_key = %s
                        """,
                        (session_id, idempotency_key),
                    ).fetchone()
                    if existing is not None:
                        if existing["request_hash"] != request_hash:
                            return ("conflict", None, new_token)
                        return ("existing", existing["id"], new_token)

                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (ADMISSION_LOCK_KEY,))

                if idempotency_key is not None:
                    existing = conn.execute(
                        """
                        SELECT id, request_hash
                        FROM jobs
                        WHERE session_id = %s AND idempotency_key = %s
                        """,
                        (session_id, idempotency_key),
                    ).fetchone()
                    if existing is not None:
                        if existing["request_hash"] != request_hash:
                            return ("conflict", None, new_token)
                        return ("existing", existing["id"], new_token)

                counts = conn.execute(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE status IN ('queued', 'running')) AS global_active,
                        COUNT(*) FILTER (WHERE status IN ('queued', 'running') AND session_id = %s) AS session_active
                    FROM jobs
                    """,
                    (session_id,),
                ).fetchone()
                if counts["session_active"] >= session_cap:
                    return ("session_cap", None, new_token)
                if counts["global_active"] >= global_cap:
                    return ("global_cap", None, new_token)

                conn.execute(
                    """
                    INSERT INTO jobs (id, session_id, idempotency_key, request_hash, status, mode, options, input_path)
                    VALUES (%s, %s, %s, %s, 'queued', %s, %s::jsonb, %s)
                    """,
                    (
                        job_id,
                        session_id,
                        idempotency_key,
                        request_hash,
                        mode,
                        json.dumps(options),
                        str(input_path),
                    ),
                )
                return ("created", job_id, new_token)

        try:
            outcome, returned_id, new_token = await anyio.to_thread.run_sync(admit_job)
        except Exception:
            input_path.unlink(missing_ok=True)
            logger.exception("Failed to accept job request_id=%s", request_id)
            return error_response(request_id, 503, "service_unavailable", "Could not queue the analysis job.")

        if outcome != "created":
            input_path.unlink(missing_ok=True)

        if outcome == "conflict":
            return error_response(
                request_id,
                409,
                "idempotency_conflict",
                "Idempotency-Key was reused with different inputs.",
            )
        if outcome == "session_cap":
            return error_response(
                request_id,
                429,
                "session_limit_exceeded",
                "Too many active analyses in this session. Wait for one to finish.",
            )
        if outcome == "global_cap":
            return error_response(
                request_id,
                503,
                "capacity_full",
                "The analysis queue is full. Try again shortly.",
                {"Retry-After": "10"},
            )

        if outcome == "created" and os.getenv("DOPPEL_JOB_DISPATCH", "celery") == "celery":
            from jobs.worker import publish_job

            try:
                await anyio.to_thread.run_sync(publish_job, str(returned_id))
            except Exception:
                logger.warning("Broker publish failed for job %s; sweeper will retry", returned_id, exc_info=True)

        response = JSONResponse(
            {"job_id": str(returned_id), "status_url": f"/api/v1/jobs/{returned_id}"},
            status_code=202,
        )
        if new_token is not None:
            response.set_cookie(
                key=SESSION_COOKIE,
                value=new_token,
                httponly=True,
                samesite="lax",
                secure=_cookie_secure(request),
                path="/",
                max_age=_int_env("DOPPEL_SESSION_MAX_AGE_SECONDS", 7 * 86400),
            )
        return response

    @router.get(
        "/jobs/{job_id}",
        response_model=JobStatusResponse,
        responses={404: {"model": ErrorResponse}},
    )
    async def get_job_status(request: Request, job_id: str):
        request_id = request.state.request_id
        parsed = _parse_uuid(job_id)
        raw_token = request.cookies.get(SESSION_COOKIE)
        if parsed is None or not raw_token:
            return error_response(request_id, 404, "not_found", "Job not found.")

        def fetch():
            with connection() as conn:
                session_id = _lookup_session_id(conn, raw_token)
                if session_id is None:
                    return None
                return conn.execute(
                    """
                    SELECT id, status, failure_code, failure_detail,
                           created_at, started_at, finished_at, expires_at
                    FROM jobs
                    WHERE id = %s AND session_id = %s
                    """,
                    (parsed, session_id),
                ).fetchone()

        row = await anyio.to_thread.run_sync(fetch)
        if row is None:
            return error_response(request_id, 404, "not_found", "Job not found.")
        return JobStatusResponse(
            job_id=str(row["id"]),
            status=row["status"],
            failure_code=row["failure_code"],
            failure_detail=row["failure_detail"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            expires_at=row["expires_at"],
        )

    @router.get(
        "/jobs/{job_id}/result",
        responses={status: {"model": ErrorResponse} for status in (404, 409, 410, 422)},
    )
    async def get_job_result(request: Request, job_id: str):
        request_id = request.state.request_id
        parsed = _parse_uuid(job_id)
        raw_token = request.cookies.get(SESSION_COOKIE)
        if parsed is None or not raw_token:
            return error_response(request_id, 404, "not_found", "Job not found.")

        def fetch():
            with connection() as conn:
                session_id = _lookup_session_id(conn, raw_token)
                if session_id is None:
                    return None
                return conn.execute(
                    """
                    SELECT status, failure_code, failure_detail, result_path
                    FROM jobs
                    WHERE id = %s AND session_id = %s
                    """,
                    (parsed, session_id),
                ).fetchone()

        row = await anyio.to_thread.run_sync(fetch)
        if row is None:
            return error_response(request_id, 404, "not_found", "Job not found.")
        status = row["status"]
        if status == "expired":
            return error_response(request_id, 410, "job_expired", "This analysis has expired.")
        if status == "failed":
            return error_response(
                request_id,
                422,
                row["failure_code"] or "analysis_failed",
                row["failure_detail"] or "Analysis failed.",
            )
        if status != "succeeded":
            return error_response(request_id, 409, "job_not_ready", "Analysis is not complete yet.")

        result_path = Path(row["result_path"]) if row["result_path"] else None
        if result_path is None or not result_path.exists():
            return error_response(request_id, 410, "result_unavailable", "Analysis result is no longer available.")
        return Response(
            content=result_path.read_bytes(),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @router.get(
        "/jobs/{job_id}/preview",
        responses={status: {"model": ErrorResponse} for status in (404, 410)},
    )
    async def get_job_preview(request: Request, job_id: str):
        request_id = request.state.request_id
        parsed = _parse_uuid(job_id)
        raw_token = request.cookies.get(SESSION_COOKIE)
        if parsed is None or not raw_token:
            return error_response(request_id, 404, "not_found", "Job not found.")

        def fetch():
            with connection() as conn:
                session_id = _lookup_session_id(conn, raw_token)
                if session_id is None:
                    return None
                return conn.execute(
                    """
                    SELECT status, input_path
                    FROM jobs
                    WHERE id = %s AND session_id = %s
                    """,
                    (parsed, session_id),
                ).fetchone()

        row = await anyio.to_thread.run_sync(fetch)
        if row is None:
            return error_response(request_id, 404, "not_found", "Job not found.")
        if row["status"] == "expired":
            return error_response(request_id, 410, "job_expired", "This analysis has expired.")
        input_path = Path(row["input_path"]) if row["input_path"] else None
        if input_path is None or not input_path.exists():
            return error_response(request_id, 404, "not_found", "Preview image not found.")
        return FileResponse(input_path, headers={"Cache-Control": "private, no-store"})

    @router.get("/stats")
    async def get_stats():
        def fetch():
            with connection() as conn:
                counts = conn.execute(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE status = 'queued') AS queued,
                        COUNT(*) FILTER (WHERE status = 'running') AS running,
                        EXTRACT(EPOCH FROM now() - MIN(created_at) FILTER (WHERE status = 'queued')) AS oldest_waiting_seconds,
                        percentile_cont(0.5) WITHIN GROUP (ORDER BY queue_wait_ms) AS queue_wait_p50_ms,
                        percentile_cont(0.95) WITHIN GROUP (ORDER BY queue_wait_ms) AS queue_wait_p95_ms,
                        percentile_cont(0.5) WITHIN GROUP (ORDER BY cpu_ms) AS cpu_p50_ms,
                        percentile_cont(0.95) WITHIN GROUP (ORDER BY cpu_ms) AS cpu_p95_ms,
                        percentile_cont(0.5) WITHIN GROUP (ORDER BY modal_ms) AS modal_p50_ms,
                        percentile_cont(0.95) WITHIN GROUP (ORDER BY modal_ms) AS modal_p95_ms
                    FROM jobs
                    """
                ).fetchone()
                failures = conn.execute(
                    """
                    SELECT failure_code, COUNT(*) AS count
                    FROM jobs
                    WHERE status = 'failed' AND failure_code IS NOT NULL
                    GROUP BY failure_code
                    """
                ).fetchall()
            return counts, failures

        counts, failures = await anyio.to_thread.run_sync(fetch)
        return {
            "queue_depth": counts["queued"],
            "running": counts["running"],
            "oldest_waiting_seconds": counts["oldest_waiting_seconds"],
            "timings_ms": {
                "queue_wait": {"p50": counts["queue_wait_p50_ms"], "p95": counts["queue_wait_p95_ms"]},
                "cpu": {"p50": counts["cpu_p50_ms"], "p95": counts["cpu_p95_ms"]},
                "modal": {"p50": counts["modal_p50_ms"], "p95": counts["modal_p95_ms"]},
            },
            "failures": {row["failure_code"]: row["count"] for row in failures},
        }

    return router
