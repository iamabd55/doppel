"""Run Doppel analyses from PostgreSQL or Celery."""

import argparse
from copy import copy
from datetime import datetime, timedelta, timezone
from functools import cache
import logging
import os
from time import perf_counter, sleep
from uuid import uuid4

try:
    from celery import Celery
except ImportError:  # Phase 1 runs with PostgreSQL alone before Celery is installed.
    Celery = None
import psycopg

from api.main import AnalysisError, Settings, analyze_image, load_pipeline
from detector.d2prl import D2PRLMalformedMask, D2PRLTimeout, D2PRLUnavailable
from jobs.store import connection, storage_root

logger = logging.getLogger(__name__)
TICK_SECONDS = 2
LEASE_SECONDS = 600
REPUBLISH_SECONDS = 600
FAILURE_MESSAGES = {
    "bad_image": "The uploaded image could not be decoded.",
    "modal_unavailable": "D2PRL was unavailable. Try a new analysis shortly.",
    "timeout": "The analysis did not finish before its deadline.",
    "malformed_mask": "D2PRL returned an invalid mask.",
    "worker_lost": "The analysis worker stopped before it could finish.",
    "internal": "The analysis could not be completed.",
}

celery_app = (
    Celery("doppel", broker=os.getenv("CELERY_BROKER_URL", "amqp://guest:guest@localhost:5672//"))
    if Celery is not None
    else None
)
if celery_app is not None:
    celery_app.conf.update(
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        task_ignore_result=True,
        worker_concurrency=1,
        worker_prefetch_multiplier=1,
        task_default_queue="analysis",
        task_default_delivery_mode="persistent",
        broker_connection_timeout=3,
        broker_transport_options={"confirm_publish": True},
    )


def retention():
    return timedelta(seconds=int(os.getenv("DOPPEL_JOB_RETENTION_SECONDS", "86400")))


def max_age():
    return timedelta(seconds=int(os.getenv("DOPPEL_JOB_MAX_AGE_SECONDS", "3600")))


@cache
def get_pipeline():
    return load_pipeline()


def publish_job(job_id: str):
    """Publish a committed job and record the broker acknowledgement."""
    with connection() as conn:
        job = conn.execute(
            """
            SELECT id FROM jobs WHERE id = %s AND status = 'queued'
            AND (published_at IS NULL OR published_at < now() - %s)
            FOR UPDATE SKIP LOCKED
            """,
            (job_id, timedelta(seconds=REPUBLISH_SECONDS)),
        ).fetchone()
        if job is None:
            return
        run_job.apply_async(args=(str(job_id),), retry=False, confirm_timeout=3)
        conn.execute("UPDATE jobs SET published_at = now() WHERE id = %s", (job_id,))


def claim_job(job_id=None):
    condition = "AND id = %(job_id)s" if job_id is not None else ""
    with connection() as conn:
        return conn.execute(
            f"""
            UPDATE jobs
            SET status = 'running', attempts = attempts + 1,
                lease_expires_at = now() + %(lease)s,
                started_at = now(), queue_wait_ms = extract(epoch FROM now() - created_at) * 1000
            WHERE id = (
                SELECT id FROM jobs
                WHERE status = 'queued' AND attempts < max_attempts
                AND created_at > now() - %(max_age)s
                {condition}
                ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
            )
            RETURNING *
            """,
            {"job_id": job_id, "lease": timedelta(seconds=LEASE_SECONDS), "max_age": max_age()},
        ).fetchone()


def save_call(job, call_id):
    with connection() as conn:
        changed = conn.execute(
            """
            UPDATE jobs SET modal_call_id = %s WHERE id = %s AND attempts = %s
            AND status = 'running' AND lease_expires_at > now()
            """,
            (call_id, job["id"], job["attempts"]),
        ).rowcount
        if not changed:
            raise RuntimeError("Analysis lease was lost before the Modal call could be recorded")


def finish_job(job, status, *, result_path=None, code=None, cpu_ms=None, modal_ms=None):
    with connection() as conn:
        return conn.execute(
            """
            UPDATE jobs SET status = %(status)s, result_path = %(path)s, failure_code = %(code)s,
                failure_detail = %(detail)s, lease_expires_at = NULL,
                published_at = CASE WHEN %(status)s = 'queued' THEN NULL ELSE published_at END,
                finished_at = CASE WHEN %(status)s = 'queued' THEN NULL ELSE now() END,
                expires_at = CASE WHEN %(status)s = 'queued' THEN expires_at ELSE now() + %(retention)s END,
                cpu_ms = %(cpu_ms)s, modal_ms = %(modal_ms)s
            WHERE id = %(id)s AND attempts = %(attempt)s
            AND status = 'running' AND lease_expires_at > now()
            """,
            {
                "status": status, "path": result_path, "code": code,
                "detail": FAILURE_MESSAGES.get(code), "retention": retention(),
                "cpu_ms": cpu_ms, "modal_ms": modal_ms,
                "id": job["id"], "attempt": job["attempts"],
            },
        ).rowcount


def run_analysis(job):
    deadline = job["created_at"] + max_age()
    started = perf_counter()
    modal_ms = 0.0
    result_path = None

    def infer(samples):
        nonlocal modal_ms
        before = perf_counter()
        try:
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 0:
                raise D2PRLTimeout("Analysis deadline reached before D2PRL inference")
            return pipeline.infer(
                samples, call_id=job["modal_call_id"],
                save_call_id=lambda call_id: save_call(job, call_id),
                timeout=min(120, remaining),
            )
        finally:
            modal_ms += (perf_counter() - before) * 1000

    code = None
    try:
        try:
            pipeline = get_pipeline()
        except Exception as exc:
            logger.warning("Could not initialize the analysis pipeline", exc_info=True)
            raise D2PRLUnavailable("Analysis pipeline unavailable") from exc
        job_pipeline = copy(pipeline)
        job_pipeline.infer = infer
        from pathlib import Path

        result = analyze_image(
            Path(job["input_path"]).read_bytes(), job_pipeline, job["options"],
            Settings.from_env(), str(job["id"]), job["mode"],
        )
        if datetime.now(timezone.utc) >= deadline:
            raise D2PRLTimeout("Analysis deadline reached before writing the result")
        # Attempt-specific names ensure an expired worker cannot overwrite a newer result.
        result_path = storage_root() / f"result-{job['id']}-{job['attempts']}-{uuid4().hex}.json"
        with result_path.open("xb") as file:
            file.write(result.model_dump_json().encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())
        directory = os.open(result_path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except AnalysisError:
        code = "bad_image"
    except D2PRLTimeout:
        code = "timeout"
    except D2PRLMalformedMask:
        code = "malformed_mask"
    except D2PRLUnavailable:
        code = "modal_unavailable"
    except Exception:
        logger.exception("Could not analyze job %s", job["id"])
        code = "internal"

    cpu_ms = max(0.0, (perf_counter() - started) * 1000 - modal_ms)
    if code is None:
        changed = finish_job(job, "succeeded", result_path=str(result_path), cpu_ms=cpu_ms, modal_ms=modal_ms)
        if not changed:
            result_path.unlink(missing_ok=True)
        return

    if result_path is not None:
        result_path.unlink(missing_ok=True)
    if (
        code in {"timeout", "modal_unavailable"}
        and job["attempts"] < job["max_attempts"]
        and datetime.now(timezone.utc) < deadline
    ):
        finish_job(job, "queued", cpu_ms=cpu_ms, modal_ms=modal_ms)
    else:
        finish_job(job, "failed", code=code, cpu_ms=cpu_ms, modal_ms=modal_ms)


def run_job(job_id):
    job = claim_job(job_id)
    if job is not None:
        run_analysis(job)


if celery_app is not None:
    run_job = celery_app.task(name="doppel.analyze")(run_job)


def poll_once():
    job = claim_job()
    if job is None:
        return False
    run_analysis(job)
    return True


def main():
    from jobs.maintenance import sweep_once

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("poll", "sweep"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    while True:
        try:
            if args.mode == "sweep":
                sweep_once()
            elif poll_once():
                continue
        except psycopg.Error:
            logger.exception("Job database operation failed")
        sleep(TICK_SECONDS)


if __name__ == "__main__":
    main()
