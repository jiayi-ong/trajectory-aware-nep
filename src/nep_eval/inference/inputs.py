"""Config checks and dataset loading shared by run preparation and workers."""

import importlib
from pathlib import Path

from nep_eval.config import InferenceConfig
from nep_eval.data import Trajectory, load_manifest, load_trajectories, select_split


def _resolve_exceptions(paths: list[str]) -> tuple[type[BaseException], ...]:
    """Imports exception classes from dotted paths such as "pkg.module.ClassName".

    Raises:
        ValueError: If a path cannot be imported or does not name an exception class.
    """
    classes: list[type[BaseException]] = []
    for path in paths:
        module_name, _, class_name = path.rpartition(".")
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError, ValueError) as error:
            raise ValueError(f"cannot resolve expected exception {path!r}: {error}") from error
        if not (isinstance(cls, type) and issubclass(cls, BaseException)):
            raise ValueError(f"expected exception {path!r} is not an exception class")
        classes.append(cls)
    return tuple(classes)


def check_config(config: InferenceConfig) -> tuple[type[BaseException], ...]:
    """Runs the config checks that must pass before any work, and returns the expected exceptions."""
    if config.decoding.strategy == "sample" and config.batch_size != 1:
        # Spec 7.4: per-request seeds only make sampled output independent of
        # batching when every call holds a single request.
        raise ValueError(f"decoding.strategy 'sample' requires batch_size 1, got {config.batch_size}")
    model = config.model
    if (model.adapter_path is None) != (model.adapter_sha256 is None):
        raise ValueError("model.adapter_path and model.adapter_sha256 must be set together")
    if model.adapter_path is not None:
        if model.backend == "dummy":
            raise ValueError("an adapter cannot be used with the dummy backend")
        if model.quantization != "none":
            # The adapter is merged into full-precision weights; merging into
            # quantized weights would change them.
            raise ValueError(f"an adapter requires model.quantization 'none', got {model.quantization!r}")
    return _resolve_exceptions(config.expected_exceptions)


def load_selected(config: InferenceConfig) -> list[Trajectory]:
    """Loads the dataset, validates the manifest, and keeps the configured split."""
    load_manifest(Path(config.manifest_path))  # fail fast on a missing or incomplete manifest
    trajectories = load_trajectories(Path(config.dataset_path))
    return select_split(trajectories, config.split, config.split_policy)
