"""Tests for cost calculation, token estimation and static pricing (GW-105)."""

from __future__ import annotations

import base64
import struct
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from app.core.interfaces import ModelInfo, Price, PricingTable
from app.schemas import (
    AudioPart,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    TextPart,
    UnifiedRequest,
    Usage,
)
from app.services.cost import (
    PricingConfigError,
    StaticPricingTable,
    calculate_cost,
    estimate_cost,
)
from app.services.tokens import (
    ApproximateTokenBackend,
    count_message_tokens,
    estimate_prompt_tokens,
    get_token_backend,
    set_token_backend,
)

CONFIG = Path(__file__).resolve().parents[2] / "config" / "pricing.yaml"


def make_price(**overrides: Any) -> Price:
    fields: dict[str, Any] = {
        "input_per_1m": Decimal("2.50"),
        "output_per_1m": Decimal("10.00"),
    }
    fields.update(overrides)
    return Price(**fields)


def make_request(text: str, *, max_tokens: int | None = None) -> UnifiedRequest:
    params: dict[str, Any] = {}
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    return UnifiedRequest(
        model="demo",
        messages=[Message(role="user", content=text)],
        params=params,
    )


def wav_base64(seconds: int, *, sample_rate: int = 8_000) -> str:
    """Build a canonical mono 16-bit PCM WAV clip of ``seconds`` duration."""
    byte_rate = sample_rate * 2
    payload = b"\x00" * (byte_rate * seconds)
    fmt = struct.pack("<HHIIHH", 1, 1, sample_rate, byte_rate, 2, 16)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<I", len(payload)) + payload
    riff = b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks
    return base64.b64encode(riff).decode()


@pytest.mark.parametrize(
    ("usage", "price", "expected_input", "expected_output", "expected_total"),
    [
        (
            Usage(input_tokens=1_000, output_tokens=500),
            make_price(),
            Decimal("0.0025"),
            Decimal("0.005"),
            Decimal("0.0075"),
        ),
        (
            Usage(input_tokens=12_345, output_tokens=6_789),
            make_price(input_per_1m=Decimal("0.15"), output_per_1m=Decimal("0.60")),
            Decimal("0.00185175"),
            Decimal("0.0040734"),
            Decimal("0.00592515"),
        ),
        (
            Usage(input_tokens=0, output_tokens=0),
            make_price(),
            Decimal("0"),
            Decimal("0"),
            Decimal("0"),
        ),
    ],
)
def test_text_only_pricing(
    usage: Usage,
    price: Price,
    expected_input: Decimal,
    expected_output: Decimal,
    expected_total: Decimal,
) -> None:
    cost = calculate_cost(usage, price)

    assert cost.input_usd == expected_input
    assert cost.output_usd == expected_output
    assert cost.total_usd == expected_total
    assert cost.cached_input_usd is None
    assert cost.image_usd is None
    assert cost.audio_usd is None


@pytest.mark.parametrize(
    ("cached_price", "expected_input", "expected_cached", "expected_total"),
    [
        (Decimal("1.25"), Decimal("1.5"), Decimal("0.5"), Decimal("2.0")),
        (None, Decimal("1.5"), Decimal("1.0"), Decimal("2.5")),
    ],
)
def test_cached_token_pricing(
    cached_price: Decimal | None,
    expected_input: Decimal,
    expected_cached: Decimal,
    expected_total: Decimal,
) -> None:
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=0,
        cached_input_tokens=400_000,
    )
    price = make_price(cached_input_per_1m=cached_price)

    cost = calculate_cost(usage, price)

    assert cost.input_usd == expected_input
    assert cost.cached_input_usd == expected_cached
    assert cost.total_usd == expected_total


def test_cached_tokens_never_produce_negative_input_cost() -> None:
    usage = Usage(input_tokens=100, output_tokens=0, cached_input_tokens=500)
    cost = calculate_cost(usage, make_price())

    assert cost.input_usd == Decimal("0")
    assert cost.cached_input_usd == Decimal("0.00125")
    assert cost.total_usd == Decimal("0.00125")


def test_image_pricing() -> None:
    price = make_price(
        input_per_1m=Decimal("0"),
        output_per_1m=Decimal("0"),
        per_image_usd=Decimal("0.04"),
    )

    cost = calculate_cost(Usage(input_tokens=0, output_tokens=0), price, image_count=3)

    assert cost.image_usd == Decimal("0.12")
    assert cost.total_usd == Decimal("0.12")


def test_audio_pricing() -> None:
    price = make_price(
        input_per_1m=Decimal("0"),
        output_per_1m=Decimal("0"),
        per_audio_second_usd=Decimal("0.0001"),
    )

    cost = calculate_cost(
        Usage(input_tokens=0, output_tokens=0),
        price,
        audio_seconds=Decimal("12.5"),
    )

    assert cost.audio_usd == Decimal("0.00125")
    assert cost.total_usd == Decimal("0.00125")


def test_combined_components_sum_to_total() -> None:
    price = make_price(
        input_per_1m=Decimal("2.50"),
        output_per_1m=Decimal("10.00"),
        cached_input_per_1m=Decimal("1.25"),
        per_image_usd=Decimal("0.04"),
        per_audio_second_usd=Decimal("0.0001"),
    )
    usage = Usage(input_tokens=10_000, output_tokens=2_000, cached_input_tokens=4_000)

    cost = calculate_cost(usage, price, image_count=2, audio_seconds=Decimal("3"))

    assert cost.total_usd == (
        cost.input_usd
        + cost.output_usd
        + (cost.cached_input_usd or Decimal("0"))
        + (cost.image_usd or Decimal("0"))
        + (cost.audio_usd or Decimal("0"))
    )


def test_money_values_are_decimal_not_float() -> None:
    cost = calculate_cost(
        Usage(input_tokens=3, output_tokens=7),
        make_price(),
        audio_seconds=0.3,
    )

    for value in (cost.input_usd, cost.output_usd, cost.total_usd):
        assert isinstance(value, Decimal)
    assert not any(isinstance(value, float) for value in cost.model_dump().values())


def test_float_audio_seconds_are_converted_through_str() -> None:
    price = make_price(
        input_per_1m=Decimal("0"),
        output_per_1m=Decimal("0"),
        per_audio_second_usd=Decimal("0.1"),
    )

    cost = calculate_cost(Usage(input_tokens=0, output_tokens=0), price, audio_seconds=0.3)

    assert cost.audio_usd == Decimal("0.03")


def test_effective_from_history(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        """
models:
  demo:
    - effective_from: "2024-01-01T00:00:00Z"
      input_per_1m: "1.00"
      output_per_1m: "2.00"
    - effective_from: "2024-06-01T00:00:00Z"
      input_per_1m: "3.00"
      output_per_1m: "4.00"
""",
        encoding="utf-8",
    )
    table = StaticPricingTable.load(path)

    before = table.price_for("demo", datetime(2024, 3, 1, tzinfo=UTC))
    at_change = table.price_for("demo", datetime(2024, 6, 1, tzinfo=UTC))
    after = table.price_for("demo", datetime(2024, 7, 1, tzinfo=UTC))

    assert before is not None and before.input_per_1m == Decimal("1.00")
    assert at_change is not None and at_change.input_per_1m == Decimal("3.00")
    assert after is not None and after.input_per_1m == Decimal("3.00")
    assert table.price_for("demo", datetime(2023, 12, 31, tzinfo=UTC)) is None
    assert table.price_for("unknown", datetime(2024, 7, 1, tzinfo=UTC)) is None


def test_naive_lookup_is_treated_as_utc(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        """
models:
  demo:
    - effective_from: "2024-01-01T00:00:00Z"
      input_per_1m: "1.00"
      output_per_1m: "2.00"
""",
        encoding="utf-8",
    )
    table = StaticPricingTable.load(path)

    price = table.price_for("demo", datetime(2024, 2, 1))

    assert price is not None and price.input_per_1m == Decimal("1.00")


def test_static_table_satisfies_protocol() -> None:
    table = StaticPricingTable.load(CONFIG)

    assert isinstance(table, PricingTable)


@pytest.mark.parametrize(
    "model_id",
    [
        "gpt-4o",
        "gpt-4o-mini",
        "claude-sonnet",
        "claude-haiku",
        "gemini-flash",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "gemini-2.0-flash",
    ],
)
def test_seed_config_has_required_models(model_id: str) -> None:
    table = StaticPricingTable.load(CONFIG)

    price = table.price_for(model_id, datetime(2025, 1, 1, tzinfo=UTC))

    assert price is not None
    assert price.effective_from is not None
    assert price.input_per_1m >= 0
    assert price.output_per_1m >= 0


def test_seed_config_has_cached_price_and_history() -> None:
    table = StaticPricingTable.load(CONFIG)

    old = table.price_for("gpt-4o", datetime(2024, 6, 1, tzinfo=UTC))
    new = table.price_for("gpt-4o", datetime(2024, 9, 1, tzinfo=UTC))

    assert old is not None and old.cached_input_per_1m == Decimal("2.50")
    assert new is not None and new.cached_input_per_1m == Decimal("1.25")
    assert old.input_per_1m == Decimal("5.00")
    assert new.input_per_1m == Decimal("2.50")


@pytest.mark.parametrize(
    "content",
    [
        "models: [unclosed",
        "models: []",
        "- just\n- a\n- list",
        """
models:
  demo:
    - output_per_1m: "1.00"
""",
        """
models:
  demo:
    - input_per_1m: not-a-number
      output_per_1m: "1.00"
""",
        """
models:
  demo:
    - input_per_1m: "1.00"
      output_per_1m: "1.00"
      effective_from: not-a-date
""",
        """
models:
  demo: []
""",
    ],
)
def test_invalid_yaml_raises_clear_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(PricingConfigError) as excinfo:
        StaticPricingTable.load(path)

    assert str(excinfo.value)
    assert str(path) in str(excinfo.value)


def test_estimate_uses_max_tokens_and_default() -> None:
    model = ModelInfo(
        id="demo",
        alias="demo",
        provider="fake",
        upstream_name="demo",
    )
    price = make_price(input_per_1m=Decimal("1.00"), output_per_1m=Decimal("2.00"))

    with_max = make_request("x" * 4_000, max_tokens=256)
    assert estimate_prompt_tokens(with_max) == 1_000
    assert estimate_cost(with_max, model, price) == Decimal("0.001512")

    without_max = make_request("x" * 4_000)
    assert estimate_cost(without_max, model, price) == Decimal("0.002024")
    assert estimate_cost(without_max, model, price, default_output_tokens=100) == Decimal("0.0012")


def test_estimate_within_documented_tolerance() -> None:
    text = ("The quick brown fox jumps over the lazy dog. " * 20).strip()
    # A typical provider tokenizer yields roughly 1.3 tokens per word here.
    expected_real = len(text.split()) * 1.3

    estimated = count_message_tokens([Message(role="user", content=text)])

    assert abs(estimated - expected_real) / expected_real <= 0.25


def test_text_approximation_uses_four_characters_per_token() -> None:
    assert count_message_tokens([Message(role="user", content="abcd")]) == 1
    assert count_message_tokens([Message(role="user", content="abcde")]) == 2
    assert (
        count_message_tokens(
            [
                Message(role="system", content="abcd"),
                Message(role="user", content="efgh"),
            ]
        )
        == 2
    )


def test_image_parts_have_fixed_overhead() -> None:
    message = Message(
        role="user",
        content=[
            TextPart(text="abcd"),
            ImageUrlPart(url="https://example.com/cat.png"),
        ],
    )

    assert count_message_tokens([message]) == 1 + 85


def test_audio_tokens_use_inline_wav_duration() -> None:
    message = Message(
        role="user",
        content=[AudioPart(media_type="audio/wav", data=wav_base64(2))],
    )

    assert count_message_tokens([message]) == 2 * 25


def test_unknown_audio_duration_contributes_no_tokens() -> None:
    message = Message(
        role="user",
        content=[AudioPart(media_type="audio/mp3", url="https://example.com/a.mp3")],
    )

    assert count_message_tokens([message]) == 0


def test_token_backend_is_swappable() -> None:
    class FixedBackend:
        def count_text(self, text: str) -> int:
            return 42

        def count_image(self, part: ImageUrlPart | ImageBase64Part) -> int:
            return 7

        def count_audio(self, part: AudioPart) -> int:
            return 3

    original = get_token_backend()
    try:
        set_token_backend(FixedBackend())
        assert count_message_tokens([Message(role="user", content="anything")]) == 42
    finally:
        set_token_backend(original)


def test_approximate_backend_configuration() -> None:
    backend = ApproximateTokenBackend(chars_per_token=2, image_tokens=10)

    assert backend.count_text("abcde") == 3
    assert backend.count_image(ImageUrlPart(url="https://example.com/a.png")) == 10


def test_invalidate_reloads_pricing_yaml(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        "models:\n  demo:\n    input_per_1m: 1\n    output_per_1m: 2\n",
        encoding="utf-8",
    )
    table = StaticPricingTable.load(path)
    at = datetime(2026, 1, 1, tzinfo=UTC)

    first = table.price_for("demo", at)
    assert first is not None
    assert first.input_per_1m == Decimal("1")

    path.write_text(
        "models:\n  demo:\n    input_per_1m: 3\n    output_per_1m: 4\n",
        encoding="utf-8",
    )
    table.invalidate()

    updated = table.price_for("demo", at)
    assert updated is not None
    assert updated.input_per_1m == Decimal("3")
