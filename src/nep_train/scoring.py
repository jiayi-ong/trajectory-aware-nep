"""The scoring plan of one family: settings, test population, models, time and subset (spec 5.9, 5.10).

`03_score` calls these steps in order. Nothing here imports torch.

The scoring time is projected from a timing run of the base model:
hours = seconds per example x examples x models x (1 + spare) / 3600. If it does
not fit, either the notebook stops (on_overflow "stop") or one subset of the test
examples is drawn before any model is scored, the same for all models ("subset").
"""

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nep_eval.config import InferenceConfig, apply_overrides
from nep_eval.data import Trajectory
from nep_eval.generators.adapter import adapter_sha256
from nep_train.config import FamilyConfig
from nep_train.examples import ExampleSettings, build_example_table, draw_ids
from nep_train.paths import FamilyPaths
from nep_train.plan import main_id

# The four settings that spec 5.10 defers until before the first scoring run.
DEFERRED_SETTINGS = ("primary_trajectory_metric", "primary_end_state_metric", "min_follow_up", "subset_rule")
# Metrics the metric assessment calls conditional (spec 5.10). They reward a model that
# edits less, and arm B's labels teach fewer edits, so none may be the trajectory metric.
CONDITIONAL_METRICS = ("durability", "survival", "rollback_at_h", "line_burden", "lead")
SUBSET_RULES = ("uniform", "per_developer")
OVERFLOW_ACTIONS = ("stop", "subset")


@dataclass(frozen=True)
class ScoringSettings:
    """The settings of `training/configs/scoring.yaml`.

    Attributes:
        primary_trajectory_metric: Metric name in the scoring metrics config. Deferred.
        primary_end_state_metric: Metric name in the scoring metrics config. Deferred.
        min_follow_up: Later states a test anchor must have observed. Deferred.
        subset_rule: "uniform" or "per_developer", used only if a subset is needed. Deferred.
        hours_budget: Hours that scoring every model may take.
        spare: Share added to the projected time.
        timing_examples: Test examples in the timing run of the base model.
        on_overflow: "stop" or "subset", what happens when the projection does not fit.
    """

    primary_trajectory_metric: str | None
    primary_end_state_metric: str | None
    min_follow_up: int | None
    subset_rule: str | None
    hours_budget: float = 12.0
    spare: float = 0.15
    timing_examples: int = 100
    on_overflow: str = "stop"


@dataclass(frozen=True)
class ScoredModel:
    """One model to score. The base model has no adapter.

    Attributes:
        name: "base", or "<arm>-s<seed>" for a main run (its run ID without the family).
        adapter_path: The run's `final/adapter/` folder, or None for the base model.
        adapter_sha256: `adapter_sha256` of that folder, or None for the base model.
    """

    name: str
    adapter_path: str | None
    adapter_sha256: str | None


def require_settings(settings: ScoringSettings, settings_path: Path, repo: Path) -> str:
    """Refuses to score until the deferred settings are set and committed (spec 5.10).

    Args:
        settings: The loaded scoring settings.
        settings_path: The settings file.
        repo: The git repository that holds the settings file.

    Returns:
        The commit (HEAD) that scoring runs on, to record.

    Raises:
        ValueError: If a deferred setting is None (all such settings are named); if the
            trajectory metric is conditional; if `subset_rule` or `on_overflow` is not
            a known choice; or if the settings file is not tracked by git, or differs
            from its committed version.
    """
    unset = [name for name in DEFERRED_SETTINGS if getattr(settings, name) is None]
    if unset:
        raise ValueError(f"Set these scoring settings in {settings_path} and commit them before scoring: {unset}")
    metric = settings.primary_trajectory_metric
    # A name such as "durability_h4" is a variant of the conditional metric "durability".
    if any(metric == key or metric.startswith(key + "_") for key in CONDITIONAL_METRICS):
        raise ValueError(
            f"primary_trajectory_metric {metric!r} is a conditional metric ({', '.join(CONDITIONAL_METRICS)}): "
            "it rewards a model that edits less, which arm B is taught (spec 5.10)."
        )
    if settings.subset_rule not in SUBSET_RULES:
        raise ValueError(f"subset_rule must be one of {SUBSET_RULES}, got {settings.subset_rule!r}")
    if settings.on_overflow not in OVERFLOW_ACTIONS:
        raise ValueError(f"on_overflow must be one of {OVERFLOW_ACTIONS}, got {settings.on_overflow!r}")

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)

    # `git status` shows nothing for an ignored file, so tracking is checked first.
    tracked = git("ls-files", "--error-unmatch", "--", str(settings_path)).returncode == 0
    changes = git("status", "--porcelain", "--", str(settings_path))
    if changes.returncode != 0:
        raise ValueError(f"git status failed in {repo}: {changes.stderr.strip()}")
    if not tracked or changes.stdout.strip():
        raise ValueError(f"{settings_path} is not committed: commit the scoring settings before scoring.")
    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        raise ValueError(f"git rev-parse HEAD failed in {repo}: {head.stderr.strip()}")
    return head.stdout.strip()


def test_example_ids(
    trajectories: dict[str, Trajectory],
    anchors: pd.DataFrame,
    settings: ExampleSettings,
    count_tokens: Callable[[str], int],
    min_follow_up: int,
) -> list[str]:
    """Lists the test population: test anchors that pass the training fit rule (spec 5.10).

    The rule is the one of `build_example_table` for arm A: observed follow-up up to
    `min_follow_up`, a prompt that fits `max_input_tokens`, and a `y_1` target that
    fits `max_new_tokens` and reads back exactly.

    Args:
        trajectories: Test trajectories by trajectory_id.
        anchors: Anchor table rows of the test split.
        settings: Prompt and length budgets of the scoring inference config.
        count_tokens: The family tokenizer's token count.
        min_follow_up: The deferred `min_follow_up` setting.

    Returns:
        The example IDs, sorted.

    Raises:
        ValueError: If no test anchor passes.
    """
    rows, _ = build_example_table(trajectories, anchors, "test", settings, count_tokens, ("A",), min_follow_up)
    if rows.empty:
        raise ValueError("No test anchor passes the fit rule, so there is nothing to score.")
    return sorted(rows["example_id"])


def scoring_models(family: FamilyConfig, paths: FamilyPaths) -> list[ScoredModel]:
    """Lists the models to score: the base model, then each finished pair in plan order (spec 5.9).

    A seed is scored only if every arm's main run has `finished.json`. An incomplete
    pair is left out, never half used, and printed.

    Args:
        family: The family config.
        paths: The family's folders.

    Returns:
        The base model first, then for each complete seed its arms in config order.

    Raises:
        ValueError: If a run's adapter no longer matches its `final/adapter_sha256.txt`.
    """
    models = [ScoredModel("base", None, None)]
    for seed in family.seeds:
        run_ids = [main_id(family.family, arm, seed) for arm in family.arms]
        unfinished = [run_id for run_id in run_ids if not (paths.runs_dir / run_id / "finished.json").exists()]
        if unfinished:
            print(f"seed {seed}: left out, because {unfinished} has not finished (spec 5.9)")
            continue
        for arm, run_id in zip(family.arms, run_ids):
            final = paths.runs_dir / run_id / "final"
            recorded = (final / "adapter_sha256.txt").read_text(encoding="utf-8").strip()
            actual = adapter_sha256(final / "adapter")
            if actual != recorded:
                raise ValueError(f"{run_id}: the adapter's sha256 is {actual}, but training recorded {recorded}")
            models.append(ScoredModel(f"{arm}-s{seed}", str(final / "adapter"), recorded))
    return models


def projected_hours(seconds_per_example: float, n_examples: int, n_models: int, spare: float) -> float:
    """Projects the hours to score every model: seconds x examples x models x (1 + spare) / 3600."""
    return seconds_per_example * n_examples * n_models * (1 + spare) / 3600


def draw_subset(example_ids: list[str], developer_of: dict[str, str], n: int, rule: str, seed: int) -> list[str]:
    """Draws the scoring subset once, reproducibly from `seed` (spec 5.10).

    - "uniform": a simple random sample of n examples (`draw_ids`).
    - "per_developer": the developers are shuffled, and so are each developer's
      examples. Then one example per developer is taken in turn, round after round,
      skipping developers with none left, until n are taken. So every developer
      appears once n is at least the number of developers.

    Args:
        example_ids: The test population.
        developer_of: The developer of each example ID.
        n: How many examples to draw.
        rule: "uniform" or "per_developer".
        seed: The recorded seed.

    Returns:
        The drawn IDs, sorted.

    Raises:
        ValueError: If n is not between 1 and the number of examples, or the rule is unknown.
    """
    ids = sorted(example_ids)
    assert len(set(ids)) == len(ids), "Example IDs must be unique."
    if not 1 <= n <= len(ids):
        raise ValueError(f"n must be between 1 and {len(ids)}, got {n}")
    if rule == "uniform":
        return draw_ids(ids, n, seed)
    if rule != "per_developer":
        raise ValueError(f"Unknown subset rule {rule!r}; expected one of {SUBSET_RULES}")

    rng = np.random.default_rng(seed)
    developers = [str(d) for d in rng.permutation(sorted({developer_of[i] for i in ids}))]
    queues = {d: [str(i) for i in rng.permutation([i for i in ids if developer_of[i] == d])] for d in developers}
    drawn: list[str] = []
    while len(drawn) < n:
        for developer in developers:
            if queues[developer] and len(drawn) < n:
                drawn.append(queues[developer].pop(0))
    return sorted(drawn)


def model_config(base: InferenceConfig, model: ScoredModel, example_ids_path: Path, family: str) -> InferenceConfig:
    """Returns the inference config of one model: the family's base config with its condition,
    adapter and example list set.

    Args:
        base: The family's scoring inference config.
        model: The model to score.
        example_ids_path: The JSON list of example IDs to schedule (absolute).
        family: The family name.

    Returns:
        A new config with `condition_id` "<family>-<name>", the model's adapter fields
        and `example_ids_path`. Every other value is the base config's.
    """
    return apply_overrides(base, {
        "condition_id": f"{family}-{model.name}",
        "example_ids_path": str(example_ids_path),
        "model": {"adapter_path": model.adapter_path, "adapter_sha256": model.adapter_sha256},
    })
