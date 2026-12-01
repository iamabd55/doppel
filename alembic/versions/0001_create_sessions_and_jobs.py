"""Create sessions and jobs tables.

Revision ID: 0001_initial
Revises:
Create Date: 2026-11-30
"""

from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE sessions (
            id UUID PRIMARY KEY,
            token_hash TEXT NOT NULL UNIQUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE jobs (
            id UUID PRIMARY KEY,
            session_id UUID REFERENCES sessions(id) ON DELETE CASCADE,
            idempotency_key TEXT,
            request_hash TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'expired')),
            failure_code TEXT CHECK (
                failure_code IS NULL OR failure_code IN (
                    'bad_image', 'modal_unavailable', 'timeout', 'malformed_mask', 'worker_lost', 'internal'
                )
            ),
            failure_detail TEXT,
            mode TEXT NOT NULL CHECK (mode IN ('calibrated', 'sensitive')),
            options JSONB NOT NULL,
            input_path TEXT NOT NULL,
            result_path TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3,
            lease_expires_at TIMESTAMPTZ,
            published_at TIMESTAMPTZ,
            modal_call_id TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            expires_at TIMESTAMPTZ,
            queue_wait_ms DOUBLE PRECISION,
            cpu_ms DOUBLE PRECISION,
            modal_ms DOUBLE PRECISION
        );

        CREATE UNIQUE INDEX uq_jobs_session_idempotency
            ON jobs (session_id, idempotency_key)
            WHERE session_id IS NOT NULL AND idempotency_key IS NOT NULL;

        CREATE INDEX idx_jobs_status_created
            ON jobs (status, created_at);

        CREATE INDEX idx_jobs_expires_at
            ON jobs (expires_at)
            WHERE expires_at IS NOT NULL;

        CREATE INDEX idx_jobs_session_active
            ON jobs (session_id, status)
            WHERE status IN ('queued', 'running');
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TABLE IF EXISTS jobs;
        DROP TABLE IF EXISTS sessions;
        """
    )
