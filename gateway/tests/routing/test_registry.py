"""Contract tests for the YAML-backed static model registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.interfaces import ModelInfo, ModelRegistry
from app.routing.registry_static import (
    AmbiguousAliasError,
    StaticModelRegistry,
    UnknownModelError,
)


@pytest.fixture
def registry() -> StaticModelRegistry:
    return StaticModelRegistry()


def ids(models: object) -> set[str]:
    return {model.id for model in models}  # type: ignore[attr-defined]


def test_loads_seed_catalogue(registry: StaticModelRegistry) -> None:
    assert isinstance(registry, ModelRegistry)
    assert registry.path.name == "models.yaml"
    assert registry.path.exists()

    models = registry.list()
    assert len(models) >= 5
    assert {"openai", "anthropic", "gemini"} <= {model.provider for model in models}
    assert all(model.upstream_name for model in models)


def test_alias_resolves_to_concrete_model(registry: StaticModelRegistry) -> None:
    model = registry.get("claude-sonnet")

    assert model.id == "claude-3-5-sonnet-20241022"
    assert model.alias == "claude-sonnet"
    assert model.provider == "anthropic"


def test_filter_by_capability(registry: StaticModelRegistry) -> None:
    models = registry.filter(capability="vision")

    assert models
    assert all(model.supports("vision") for model in models)
    assert "gpt-4o" in ids(models)
    assert "claude-3-5-haiku-20241022" not in ids(models)


def test_filter_by_input_modality(registry: StaticModelRegistry) -> None:
    models = registry.filter(modality="audio")

    assert models
    assert all("audio" in model.input_modalities for model in models)
    assert ids(models) == {"gemini-2.0-flash"}


def test_filter_by_min_context(registry: StaticModelRegistry) -> None:
    models = registry.filter(min_context=1_000_000)

    assert models
    assert all(model.context_window >= 1_000_000 for model in models)
    assert ids(models) == {"gemini-2.0-flash"}


def test_filter_by_provider(registry: StaticModelRegistry) -> None:
    models = registry.filter(provider="openai")

    assert models
    assert all(model.provider == "openai" for model in models)
    assert {"gpt-4o", "gpt-4o-mini"} == ids(models)


def test_filter_combines_constraints(registry: StaticModelRegistry) -> None:
    models = registry.filter(
        capability="vision",
        modality="image",
        min_context=1_000_000,
        provider="gemini",
    )

    assert ids(models) == {"gemini-2.0-flash"}


def test_disabled_models_are_hidden(registry: StaticModelRegistry) -> None:
    disabled_id = "claude-3-opus-20240229"

    assert disabled_id not in ids(registry.list())
    assert disabled_id not in ids(registry.filter(provider="anthropic"))
    assert disabled_id not in ids(registry.filter(capability="vision"))

    with pytest.raises(UnknownModelError):
        registry.get(disabled_id)
    with pytest.raises(UnknownModelError):
        registry.get("claude-opus")


def test_unknown_model_raises_key_error(registry: StaticModelRegistry) -> None:
    with pytest.raises(UnknownModelError) as raised:
        registry.get("does-not-exist")

    assert isinstance(raised.value, KeyError)
    assert "does-not-exist" in str(raised.value)


def test_ambiguous_alias_raises(tmp_path: Path) -> None:
    path = tmp_path / "ambiguous.yaml"
    path.write_text(
        """
models:
  - id: model-a
    alias: shared
    provider: openai
    upstream_name: model-a
  - id: model-b
    alias: shared
    provider: openai
    upstream_name: model-b
""".strip(),
        encoding="utf-8",
    )
    registry = StaticModelRegistry(path)

    with pytest.raises(AmbiguousAliasError) as raised:
        registry.get("shared")

    assert raised.value.matches == ("model-a", "model-b")


def test_invalid_yaml_reports_path_and_line(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("models:\n  - id: broken\n    capabilities: [vision\n", encoding="utf-8")

    with pytest.raises(ValueError) as raised:
        StaticModelRegistry(path)

    message = str(raised.value)
    assert str(path) in message
    assert "invalid YAML" in message
    assert "line" in message


def test_seed_data_has_required_capabilities(registry: StaticModelRegistry) -> None:
    models = registry.list()

    assert len(models) >= 5
    assert len({model.provider for model in models}) >= 3
    assert {
        "vision",
        "audio",
        "tools",
        "json_mode",
        "streaming",
    } <= set().union(*(model.capabilities for model in models))
    assert {"text", "image", "audio"} <= set().union(*(model.input_modalities for model in models))
    assert any(model.alias != model.id for model in models)
    assert all(model.max_output_tokens > 0 for model in models)
    assert all(isinstance(model, ModelInfo) for model in models)


def test_invalidate_reloads_changed_yaml(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        """
models:
  - id: first
    provider: openai
    upstream_name: first
""".strip(),
        encoding="utf-8",
    )
    registry = StaticModelRegistry(path)
    assert ids(registry.list()) == {"first"}

    path.write_text(
        """
models:
  - id: second
    provider: openai
    upstream_name: second
""".strip(),
        encoding="utf-8",
    )
    registry.invalidate()

    assert ids(registry.list()) == {"second"}
    with pytest.raises(UnknownModelError):
        registry.get("first")
