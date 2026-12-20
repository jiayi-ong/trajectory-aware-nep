"""Tests for the per-family training configs and their scoring inference configs."""

import dataclasses
from pathlib import Path

import pytest

from nep_eval.config import InferenceConfig, load_config
from nep_train.config import FamilyConfig, load_family

REPO = Path(__file__).resolve().parents[2]
FAMILIES = ("qwen", "deepseek")


def _load(family: str) -> FamilyConfig:
    return load_family(REPO / f"training/configs/{family}.yaml")


def test_family_configs_load_and_share_budgets() -> None:
    for family in FAMILIES:
        cfg = _load(family)
        inf = load_config(REPO / cfg.scoring_inference_config, InferenceConfig)
        assert (inf.context_cap, inf.max_input_tokens, inf.max_new_tokens) == (3, 4096, 1024)
        assert inf.model.precision == cfg.precision
        assert inf.model.revision == cfg.revision
        assert inf.model.tokenizer_revision == cfg.tokenizer_revision
        assert inf.model.model_id == cfg.model_id
        assert inf.condition_id == f"{family}-base"


def test_lr_grid_values_are_floats() -> None:
    # PyYAML reads 1e-5 as a string but 1.0e-5 as a float; guard that.
    for family in FAMILIES:
        cfg = _load(family)
        assert all(isinstance(x, float) for x in cfg.search.lr_grid)
        assert isinstance(cfg.search.lr_extra, float)


def test_families_differ_only_in_model_precision_and_hours() -> None:
    top_keys = {
        "family", "model_id", "revision", "tokenizer_id", "tokenizer_revision",
        "precision", "microbatch", "scoring_inference_config",
    }

    def comparable(cfg: FamilyConfig) -> dict:
        data = dataclasses.asdict(cfg)
        for key in top_keys:
            del data[key]
        del data["budget"]["gpu_hours"]
        return data

    assert comparable(_load("qwen")) == comparable(_load("deepseek"))


def test_load_family_rejects_bad_revision(tmp_path: Path) -> None:
    text = (REPO / "training/configs/qwen.yaml").read_text(encoding="utf-8")
    bad = text.replace("df3ce67c0e24480f20468b6ef2894622d69eb73b", "not-a-hash", 1)
    assert bad != text
    path = tmp_path / "bad.yaml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(AssertionError):
        load_family(path)


@pytest.mark.parametrize("name", ["effective_batch", "validation_interval_examples"])
def test_load_family_rejects_a_trial_with_a_partial_step_or_interval(tmp_path: Path, name: str) -> None:
    lines = (REPO / "training/configs/qwen.yaml").read_text(encoding="utf-8").splitlines()
    changed = [f"{name}: 1000" if line.startswith(f"{name}:") else line for line in lines]
    assert changed != lines
    path = tmp_path / "bad.yaml"
    path.write_text("\n".join(changed), encoding="utf-8")
    with pytest.raises(AssertionError, match=f"not a multiple of {name}"):
        load_family(path)
