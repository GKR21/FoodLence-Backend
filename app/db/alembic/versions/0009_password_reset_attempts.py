"""Persist and cap password reset code verification attempts.

Revision ID: 0009_password_reset_attempts
Revises: 0008_prediction_feedback
"""
from alembic import op

revision = "0009_password_reset_attempts"
down_revision = "0008_prediction_feedback"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # PasswordResetToken was historically created lazily by the application.
    # Preserve those deployments while bringing the table under migration control.
    op.execute("""
        CREATE TABLE IF NOT EXISTS app.password_reset_tokens (
            reset_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL REFERENCES app.users(user_id) ON DELETE CASCADE,
            code_hash varchar(255) NOT NULL,
            expires_at timestamptz NOT NULL,
            used_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            attempt_count integer NOT NULL DEFAULT 0 CHECK (attempt_count BETWEEN 0 AND 5)
        )
    """)
    op.execute("""
        ALTER TABLE app.password_reset_tokens
        ADD COLUMN IF NOT EXISTS attempt_count integer NOT NULL DEFAULT 0
    """)
    op.execute("""
        DO $$ BEGIN
            ALTER TABLE app.password_reset_tokens
            ADD CONSTRAINT ck_password_reset_attempt_count
            CHECK (attempt_count BETWEEN 0 AND 5);
        EXCEPTION WHEN duplicate_object THEN NULL; END $$
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_password_reset_user_created
        ON app.password_reset_tokens(user_id, created_at DESC)
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS app.ix_password_reset_user_created")
    op.execute("ALTER TABLE app.password_reset_tokens DROP CONSTRAINT IF EXISTS ck_password_reset_attempt_count")
    op.execute("ALTER TABLE app.password_reset_tokens DROP COLUMN IF EXISTS attempt_count")
