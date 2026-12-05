"""Schema-level assertions: indexes, numeric precision and timezone columns."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

EXPECTED_INDEXES = {
    "ix_request_logs_created_at": "created_at",
    "ix_request_logs_api_key_id_created_at": "api_key_id, created_at",
    "ix_model_pricing_model_id_effective_from": "model_id, effective_from",
    "uq_gateway_api_keys_prefix": "prefix",
}

COST_COLUMNS = {
    ("gateway_api_keys", "budget_usd"),
    ("model_pricing", "input_price_per_1m"),
    ("model_pricing", "output_price_per_1m"),
    ("model_pricing", "cached_input_price_per_1m"),
    ("model_pricing", "per_image_usd"),
    ("model_pricing", "per_audio_second_usd"),
    ("request_logs", "cost_usd"),
}

TIMESTAMP_COLUMNS = {
    ("users", "created_at"),
    ("users", "updated_at"),
    ("gateway_api_keys", "expires_at"),
    ("gateway_api_keys", "last_used_at"),
    ("provider_credentials", "expires_at"),
    ("model_pricing", "effective_from"),
    ("request_logs", "created_at"),
}


async def test_expected_indexes_exist(session: AsyncSession) -> None:
    result = await session.execute(
        text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'")
    )
    indexes = {row.indexname: row.indexdef for row in result}

    for name, columns in EXPECTED_INDEXES.items():
        assert name in indexes, f"missing index {name}"
        assert columns in indexes[name], f"{name} does not cover {columns}"


async def test_cost_columns_are_numeric_18_8(session: AsyncSession) -> None:
    result = await session.execute(
        text(
            "SELECT table_name, column_name, numeric_precision, numeric_scale "
            "FROM information_schema.columns "
            "WHERE table_schema = 'public' AND data_type = 'numeric'"
        )
    )
    numeric_columns = {
        (row.table_name, row.column_name): (row.numeric_precision, row.numeric_scale)
        for row in result
    }

    assert COST_COLUMNS <= numeric_columns.keys()
    for column in COST_COLUMNS:
        assert numeric_columns[column] == (18, 8), f"{column} is not Numeric(18, 8)"


async def test_timestamps_are_timezone_aware(session: AsyncSession) -> None:
    result = await session.execute(
        text(
            "SELECT table_name, column_name, data_type "
            "FROM information_schema.columns "
            "WHERE table_schema = 'public'"
        )
    )
    columns = {(row.table_name, row.column_name): row.data_type for row in result}

    for column in TIMESTAMP_COLUMNS:
        assert columns[column] == "timestamp with time zone", f"{column} is not timezone-aware"
