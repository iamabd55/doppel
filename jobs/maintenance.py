"""Periodic job lease recovery, republishing, and expiration cleanup."""

from datetime import timedelta
import logging
import os
from pathlib import Path

from jobs.store import connection

logger = logging.getLogger(__name__)


def max_age() -> timedelta:
    return timedelta(seconds=int(os.getenv("DOPPEL_JOB_MAX_AGE_SECONDS", "3600")))


def retention() -> timedelta:
    return timedelta(seconds=int(os.getenv("DOPPEL_JOB_RETENTION_SECONDS", "86400")))


def republish_interval() -> timedelta:
    return timedelta(seconds=int(os.getenv("DOPPEL_REPUBLISH_SECONDS", "600")))


def republish_stale_jobs() -> int:
    """Republish queued jobs whose broker publish was missed or is stale."""
    from jobs.worker import publish_job

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT id FROM jobs
            WHERE status = 'queued'
              AND attempts < max_attempts
              AND created_at > now() - %s
              AND (published_at IS NULL OR published_at < now() - %s)
            ORDER BY created_at
            LIMIT 100
            """,
            (max_age(), republish_interval()),
        ).fetchall()
    published = 0
    for row in rows:
        try:
            publish_job(str(row["id"]))
            published += 1
        except Exception:
            logger.warning("Could not republish job %s", row["id"], exc_info=True)
    return published


def recover_expired_leases() -> int:
    """Re-queue or fail jobs whose worker lease has expired."""
    with connection() as conn:
        requeued = conn.execute(
            """
            UPDATE jobs
            SET status = 'queued',
                lease_expires_at = NULL,
                published_at = NULL
            WHERE status = 'running'
              AND lease_expires_at < now()
              AND attempts < max_attempts
            """
        ).rowcount
        failed = conn.execute(
            """
            UPDATE jobs
            SET status = 'failed',
                failure_code = 'worker_lost',
                failure_detail = 'The analysis worker stopped before it could finish.',
                lease_expires_at = NULL,
                finished_at = now(),
                expires_at = now() + %s
            WHERE status = 'running'
              AND lease_expires_at < now()
              AND attempts >= max_attempts
            """,
            (retention(),),
        ).rowcount
    if requeued or failed:
        logger.info("Lease recovery: requeued=%d failed=%d", requeued, failed)
    return requeued + failed


def expire_stale_jobs() -> int:
    """Mark queued jobs past max_age as expired, and delete files/rows past expires_at."""
    with connection() as conn:
        stale = conn.execute(
            """
            UPDATE jobs
            SET status = 'expired',
                finished_at = COALESCE(finished_at, now()),
                expires_at = COALESCE(expires_at, now())
            WHERE status = 'queued'
              AND created_at < now() - %s
            """,
            (max_age(),),
        ).rowcount
        expired_rows = conn.execute(
            """
            DELETE FROM jobs
            WHERE expires_at IS NOT NULL
              AND expires_at < now()
            RETURNING input_path, result_path
            """
        ).fetchall()
    for row in expired_rows:
        for key in ("input_path", "result_path"):
            path = row.get(key)
            if path:
                Path(path).unlink(missing_ok=True)
    if stale or expired_rows:
        logger.info("Expiration cleanup: stale=%d deleted=%d", stale, len(expired_rows))
    return stale + len(expired_rows)


def sweep_once() -> None:
    recover_expired_leases()
    expire_stale_jobs()
    if os.getenv("DOPPEL_JOB_DISPATCH", "celery") == "celery":
        republish_stale_jobs()
