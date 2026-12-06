"""add provider credential validation status

Revision ID: 9d1c4b7a2e5f
Revises: 7c2f9a1d4b6e
Create Date: 2026-12-06 00:10:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "9d1c4b7a2e5f"
down_revision: str | None = "7c2f9a1d4b6e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "provider_credentials",
        sa.Column("validation_status", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "provider_credentials",
        sa.Column("last_validated_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("provider_credentials", "last_validated_at")
    op.drop_column("provider_credentials", "validation_status")
