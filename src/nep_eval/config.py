"""Typed experiment configs, loaded from YAML into frozen dataclasses."""

import dataclasses
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised when a config file has unknown keys, missing keys or a wrong shape."""


@dataclass(frozen=True)
class DecodingConfig:
    strategy: str  # "greedy" | "sample"
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None


@dataclass(frozen=True)
class ModelConfig:
    backend: str  # "dummy" | "hf_causal"
    model_id: str
    revision: str  # required immutable commit; for dummy, any label
    tokenizer_id: str
    tokenizer_revision: str
    precision: str  # "float32" | "float16" | "bfloat16"
    quantization: str  # "none" | "8bit" | "4bit"; required, so a run always states it
    dummy_outputs_path: str | None = None
    # A LoRA adapter folder (as saved by save_pretrained) merged onto the base model.
    # Both fields are set together. The path differs per machine and is not
    # fingerprinted; the checksum is the adapter's identity and is.
    adapter_path: str | None = None
    adapter_sha256: str | None = None


@dataclass(frozen=True)
class InferenceConfig:
    condition_id: str
    dataset_path: str
    manifest_path: str
    split: str
    split_policy: str  # "developer_disjoint" | "none"
    prompt: str  # registry name, no default
    context_cap: int
    max_input_tokens: int
    max_new_tokens: int
    num_candidates: int
    batch_size: int
    devices: list[str]  # one worker per entry: "cpu" or "cuda:<i>"
    max_attempts: int
    expected_exceptions: list[str]  # dotted class paths
    generation_seed: int
    model: ModelConfig
    decoding: DecodingConfig
    chunk_records: int  # a worker starts a new observation file after this many records (design 6.2)
    lock_timeout_min: float  # a LOCK heartbeat older than this many minutes counts as dead (design 6.2)
    progress_interval_s: float = 10.0  # heartbeat period for progress lines (Task 10)
    # Absolute path of a JSON list of example IDs. When set, only those examples are scheduled.
    example_ids_path: str | None = None


@dataclass(frozen=True)
class MetricEntry:
    key: str  # metric registry key
    params: dict  # metric parameters; write {} for the defaults
    name: str | None = None  # label used in tables; defaults to key


def metric_name(entry: MetricEntry) -> str:
    """Returns the label of a metric entry: its name if given, else its key."""
    return entry.name or entry.key


@dataclass(frozen=True)
class ScoringConfig:
    predictions: str  # "model" | "no_change"
    parser: str
    candidate_policy: str
    allow_incomplete_run: bool
    metrics: list[MetricEntry]


def _build(cls: type[T], data: Any, where: str) -> T:
    """Builds one dataclass instance from a dict, recursing into nested dataclasses.

    Args:
        cls: The dataclass type to build.
        data: The dict read from YAML for this dataclass.
        where: A dotted path such as "model", used only in error messages.

    Returns:
        The built dataclass instance.

    Raises:
        ConfigError: If data is not a dict, has unknown keys, or lacks required keys.
    """
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping for {cls.__name__}, got {type(data).__name__}")
    fields = dataclasses.fields(cls)  # type: ignore[arg-type]
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields}

    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown} for {cls.__name__}")
    required = {f.name for f in fields if f.default is dataclasses.MISSING}
    missing = sorted(required - set(data))
    if missing:
        raise ConfigError(f"{where}: missing required keys {missing} for {cls.__name__}")

    values: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        path = f"{where}.{name}"
        if dataclasses.is_dataclass(hint):
            values[name] = _build(hint, value, path)
        elif typing.get_origin(hint) is list and dataclasses.is_dataclass(typing.get_args(hint)[0]):
            if not isinstance(value, list):
                raise ConfigError(f"{path}: expected a list")
            item_cls = typing.get_args(hint)[0]
            values[name] = [_build(item_cls, item, f"{path}[{i}]") for i, item in enumerate(value)]
        else:
            _check_type(hint, value, path)
            values[name] = value  # no type coercion, by design
    return cls(**values)


def _check_type(hint: Any, value: Any, path: str) -> None:
    """Raises ConfigError if a value does not match a str, int, float, bool, list or dict annotation.

    "X | None" accepts None or X. bool is refused where int is expected, since
    YAML reads "yes" or "true" as a bool; an int is accepted where float is
    expected. List items are not checked. Other annotations are not checked.

    Raises:
        ConfigError: Naming the field, the expected type and the value.
    """
    allowed = typing.get_args(hint) if isinstance(hint, types.UnionType) else (hint,)
    if value is None and type(None) in allowed:
        return
    for expected in allowed:
        base = typing.get_origin(expected) or expected
        if base is bool and isinstance(value, bool):
            return
        if base is int and isinstance(value, int) and not isinstance(value, bool):
            return
        if base is float and isinstance(value, (int, float)) and not isinstance(value, bool):
            return
        if base is str and isinstance(value, str):
            return
        if base is list and isinstance(value, list):
            return
        if base is dict and isinstance(value, dict):
            return
        if base not in (bool, int, float, str, list, dict, type(None)):
            return  # an annotation this simple check does not cover
    raise ConfigError(f"{path}: expected {hint}, got {type(value).__name__} {value!r}")


def load_config(path: Path, cls: type[T]) -> T:
    """Loads a YAML file into the given frozen dataclass type.

    Args:
        path: Path of the YAML file.
        cls: The config dataclass to build.

    Returns:
        The config instance, with defaults filled in for absent optional keys.

    Raises:
        ConfigError: If the file has unknown keys, missing keys or a wrong shape.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _build(cls, data, cls.__name__)


def _deep_merge(base: dict[str, Any], overrides: Mapping[str, object]) -> dict[str, Any]:
    """Returns a copy of base with overrides merged in; nested dicts merge, other values replace."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def apply_overrides(config: T, overrides: Mapping[str, object]) -> T:
    """Returns a new config with overrides merged in; the input config is unchanged.

    The config is turned into a plain dict, the overrides are merged into it,
    and the result is rebuilt with the same checks as load_config. So an
    unknown key or a value of the wrong type raises ConfigError.

    Args:
        config: A config dataclass instance.
        overrides: Values to replace. A nested dict merges into the matching
            nested dataclass, for example {"model": {"quantization": "4bit"}}.

    Returns:
        A new config of the same type.

    Raises:
        ConfigError: If an override has an unknown key or a wrong type.
    """
    merged = _deep_merge(dataclasses.asdict(config), overrides)  # type: ignore[call-overload]
    return _build(type(config), merged, type(config).__name__)


def save_config(config: object, path: Path) -> None:
    """Writes a config dataclass to YAML, including every default value.

    Args:
        config: A config dataclass instance.
        path: Where to write the YAML file.
    """
    text = yaml.safe_dump(dataclasses.asdict(config), sort_keys=False, allow_unicode=True)  # type: ignore[call-overload]
    path.write_text(text, encoding="utf-8")
