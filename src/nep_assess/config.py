"""Assessment configuration, run records and the shared summary format.

Every notebook starts with:

    CONFIG = AREA / "configs" / "base.yaml"
    OVERRIDES = {...}
    config = load_config(CONFIG, OVERRIDES, notebook="03_P3_sensitivity")
    out_dir = start_run(config)

start_run saves resolved_config.yaml and provenance.json next to the
notebook's results, so every result can be traced to its settings and code.
"""

import json
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nep_assess.simulation.codegen import CodeStyle
from nep_assess.simulation.developer import Scenario
from nep_eval.provenance import REPO_DIR, collect_provenance

AREA = REPO_DIR / "metric-assessment"
VERDICTS = ("pass", "fail", "warn", "info")
SUMMARY_COLUMNS = ("metric", "property", "check", "scenario", "estimate", "lo", "hi", "verdict",
                   "detail")


@dataclass(frozen=True)
class AssessmentConfig:
    """The settings of one notebook run.

    Attributes:
        notebook: The notebook's name; results go to results/<notebook>/.
        seed: Root seed of every random stream.
        n_developers: Simulated developers per dataset.
        n_replicates: Independent datasets (Monte Carlo replicates).
        scenario_file: YAML file of scenario presets, relative to configs/.
        scenarios: Scenario names used.
        policies: Policy names used.
        metrics: Metric keys assessed.
        metric_params: Per-metric parameter overrides, e.g. {"stable_f1": {"k": 3}}.
        bootstrap_replicates: Cluster-bootstrap replicates per interval.
        confidence: Confidence level of intervals.
        extra: Notebook-specific settings (dose grids, margins, ...).
    """

    notebook: str
    seed: int
    n_developers: int
    n_replicates: int
    scenario_file: str
    scenarios: list[str]
    policies: list[str]
    metrics: list[str]
    metric_params: dict[str, dict] = field(default_factory=dict)
    bootstrap_replicates: int = 1000
    confidence: float = 0.95
    extra: dict = field(default_factory=dict)


def load_config(path: Path, overrides: dict, notebook: str) -> AssessmentConfig:
    """Reads a YAML config and applies overrides.

    Overrides replace top-level keys, except `extra` and `metric_params`,
    which are merged one level deep. An unknown key raises ValueError so that
    a misspelled setting never falls back silently to its default.
    """
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    known = {f.name for f in fields(AssessmentConfig)} - {"notebook"}
    unknown = (set(raw) | set(overrides)) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    merged = dict(raw)
    for key, value in overrides.items():
        if key in ("extra", "metric_params"):
            merged[key] = {**merged.get(key, {}), **value}
        else:
            merged[key] = value
    return AssessmentConfig(notebook=notebook, **merged)


def load_scenarios(config: AssessmentConfig) -> dict[str, Scenario]:
    """The scenarios named in the config, built from the presets file."""
    with (AREA / "configs" / config.scenario_file).open(encoding="utf-8") as handle:
        presets = yaml.safe_load(handle)
    scenarios = {}
    for name in config.scenarios:
        assert name in presets, f"unknown scenario {name!r}; presets: {sorted(presets)}"
        settings = dict(presets[name] or {})
        code = CodeStyle(**settings.pop("code", {}))
        if "event_probs" in settings:
            settings["event_probs"] = dict(settings["event_probs"])
        scenarios[name] = Scenario(name=name, code=code, **settings)
    return scenarios


def start_run(config: AssessmentConfig) -> Path:
    """Seeds the global generators, creates results/<notebook>/, and saves the
    resolved config and provenance there. Returns the results folder.

    All simulation randomness comes from seeding.rng_for; the global seeds
    only guard against a library drawing from the global state.
    """
    random.seed(config.seed)
    np.random.seed(config.seed % 2**32)
    out_dir = AREA / "results" / config.notebook
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    with (out_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False)
    provenance = collect_provenance(REPO_DIR)
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str),
                                             encoding="utf-8")
    return out_dir


def save_summary(rows: list[dict], out_dir: Path) -> pd.DataFrame:
    """Writes summary.csv in the shared format and returns it.

    Each row is one check of one metric: metric, property, check, scenario,
    estimate, lo, hi, verdict (pass, fail, warn or info) and detail.
    """
    frame = pd.DataFrame(rows)
    for column in SUMMARY_COLUMNS:
        if column not in frame:
            frame[column] = None
    bad = set(frame["verdict"]) - set(VERDICTS)
    assert not bad, f"unknown verdicts {bad}"
    frame = frame[list(SUMMARY_COLUMNS)]
    frame.to_csv(out_dir / "summary.csv", index=False)
    return frame
