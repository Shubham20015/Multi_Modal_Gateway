"""add request log prompt and response bodies

Revision ID: 7c2f9a1d4b6e
Revises: e8e504869362
Create Date: 2026-12-06 00:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "7c2f9a1d4b6e"
down_revision: str | None = "e8e504869362"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("request_logs", sa.Column("prompt", sa.Text(), nullable=True))
    op.add_column("request_logs", sa.Column("response", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("request_logs", "response")
    op.drop_column("request_logs", "prompt")
