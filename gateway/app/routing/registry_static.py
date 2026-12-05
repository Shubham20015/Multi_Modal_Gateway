"""YAML-backed static model registry.

The registry is read once at construction time. It is intentionally small: the
gateway only needs an immutable view of the configured models, alias
resolution, and the filter helpers used by the router.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from app.core.interfaces import ModelInfo, ModelRegistry

DEFAULT_MODELS_PATH = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


class ModelRegistryError(Exception):
    """Base class for static registry failures."""


class UnknownModelError(ModelRegistryError, KeyError):
    """The requested model id or alias is unknown or disabled."""

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.model = model

    def __str__(self) -> str:
        return f"unknown model: {self.model!r}"


class AmbiguousAliasError(ModelRegistryError):
    """An alias resolves to more than one enabled model."""

    def __init__(self, alias: str, matches: Sequence[str]) -> None:
        self.alias = alias
        self.matches = tuple(sorted(matches))
        joined = ", ".join(self.matches)
        super().__init__(f"ambiguous alias {alias!r}: matches {joined}")


class StaticModelRegistry(ModelRegistry):
    """Load models from ``config/models.yaml`` and resolve ids or aliases."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_MODELS_PATH
        self.invalidate()

    def invalidate(self) -> None:
        """Reload the YAML file, discarding every cached index."""
        models = _load_models(self.path)

        self._models = tuple(models)
        self._enabled = tuple(model for model in models if model.enabled)
        self._by_id = {model.id: model for model in models}

        aliases: dict[str, list[ModelInfo]] = {}
        for model in self._enabled:
            aliases.setdefault(model.alias, []).append(model)
        self._by_alias = {alias: tuple(found) for alias, found in aliases.items()}

    def get(self, model: str) -> ModelInfo:
        """Return the enabled model for an id or alias.

        Raises:
            UnknownModelError: the id/alias is unknown or points only at
                disabled models.
            AmbiguousAliasError: the alias points at multiple enabled models.
        """
        by_id = self._by_id.get(model)
        if by_id is not None:
            if not by_id.enabled:
                raise UnknownModelError(model)
            return by_id

        matches = self._by_alias.get(model, ())
        if not matches:
            raise UnknownModelError(model)
        if len(matches) > 1:
            raise AmbiguousAliasError(model, [match.id for match in matches])
        return matches[0]

    def list(self) -> Sequence[ModelInfo]:
        """Return every enabled model in configuration order."""
        return self._enabled

    def filter(
        self,
        *,
        capability: str | None = None,
        modality: str | None = None,
        min_context: int | None = None,
        provider: str | None = None,
    ) -> Sequence[ModelInfo]:
        """Return enabled models matching every provided constraint."""
        result = list(self._enabled)
        if capability is not None:
            result = [model for model in result if model.supports(capability)]
        if modality is not None:
            result = [model for model in result if modality in model.input_modalities]
        if min_context is not None:
            result = [model for model in result if model.context_window >= min_context]
        if provider is not None:
            result = [model for model in result if model.provider == provider]
        return result


def _load_models(path: Path) -> list[ModelInfo]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{path}: cannot read model registry: {exc}") from exc

    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(_format_yaml_error(path, exc)) from exc

    entries = _model_entries(document, path)
    models: list[ModelInfo] = []
    seen: dict[str, int] = {}
    for index, entry in enumerate(entries, start=1):
        model = _parse_model(entry, path, index)
        first = seen.get(model.id)
        if first is not None:
            raise ValueError(
                f"{path}: duplicate model id {model.id!r} at entry {index} "
                f"(first seen at entry {first})"
            )
        seen[model.id] = index
        models.append(model)
    return models


def _model_entries(document: object, path: Path) -> list[object]:
    if document is None:
        raise ValueError(f"{path}: model registry is empty")
    if isinstance(document, list):
        return document
    if isinstance(document, Mapping):
        entries = document.get("models")
        if entries is None:
            raise ValueError(f"{path}: expected a top-level 'models' list")
        if not isinstance(entries, list):
            raise ValueError(f"{path}: 'models' must be a list")
        return entries
    raise ValueError(f"{path}: expected a mapping with a 'models' list or a list of models")


def _parse_model(entry: object, path: Path, index: int) -> ModelInfo:
    where = f"{path}: model entry {index}"
    if not isinstance(entry, Mapping):
        raise ValueError(f"{where} must be a mapping")

    model_id = _required_str(entry, "id", where)
    provider = _required_str(entry, "provider", where)
    upstream_name = _required_str(entry, "upstream_name", where)
    alias = _optional_str(entry, "alias", where) or model_id
    capabilities = _string_set(entry, "capabilities", where)
    input_modalities = _string_set(entry, "input_modalities", where, default=frozenset({"text"}))
    context_window = _non_negative_int(entry, "context_window", where, default=0)
    max_output_tokens = _non_negative_int(entry, "max_output_tokens", where, default=0)
    enabled = _boolean(entry, "enabled", where, default=True)

    return ModelInfo(
        id=model_id,
        alias=alias,
        provider=provider,
        upstream_name=upstream_name,
        capabilities=capabilities,
        input_modalities=input_modalities,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        enabled=enabled,
    )


def _required_str(entry: Mapping[Any, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: '{key}' must be a non-empty string")
    return value.strip()


def _optional_str(entry: Mapping[Any, Any], key: str, where: str) -> str | None:
    value = entry.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: '{key}' must be a non-empty string when set")
    return value.strip()


def _string_set(
    entry: Mapping[Any, Any],
    key: str,
    where: str,
    *,
    default: frozenset[str] = frozenset(),
) -> frozenset[str]:
    value = entry.get(key)
    if value is None:
        return default
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{where}: '{key}' must be a list of strings")
    return frozenset(item.strip() for item in value if item.strip())


def _non_negative_int(entry: Mapping[Any, Any], key: str, where: str, *, default: int) -> int:
    value = entry.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}: '{key}' must be a non-negative integer")
    return value


def _boolean(entry: Mapping[Any, Any], key: str, where: str, *, default: bool) -> bool:
    value = entry.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{where}: '{key}' must be a boolean")
    return value


def _format_yaml_error(path: Path, exc: yaml.YAMLError) -> str:
    mark = getattr(exc, "problem_mark", None)
    problem = getattr(exc, "problem", None) or str(exc)
    if mark is not None:
        return f"{path}: invalid YAML at line {mark.line + 1}, column {mark.column + 1}: {problem}"
    return f"{path}: invalid YAML: {problem}"


__all__ = [
    "AmbiguousAliasError",
    "DEFAULT_MODELS_PATH",
    "ModelRegistryError",
    "StaticModelRegistry",
    "UnknownModelError",
]
