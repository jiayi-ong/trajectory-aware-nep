"""The config of one label batch, and the folders it uses.

One YAML file holds every choice of a batch: its size, its labellers, who labels how much, which answers are collected,
and how the labels are reconciled. It is loaded with nep_eval.config.load_config, which refuses unknown and missing
keys. No field has a default.
"""
import math
import re
from dataclasses import dataclass
from pathlib import Path

from nep_eval.config import ConfigError, load_config
from nep_traj_analysis.human.assign import ASSIGNMENT_RULES
from nep_traj_analysis.reconcile.rules import RECONCILE_RULES, ReconcileConfig
from nep_traj_analysis.run_files import resolve

NAME_PATTERN = r"[A-Za-z0-9_-]+"
CODE_PATTERN = r"[A-Za-z0-9_-]{1,16}"   # a person's code; it is part of file names


@dataclass(frozen=True)
class SampleConfig:
    """How many steps the batch holds.

    Attributes:
        min_steps: Whole windows are drawn, the same number from each stratum, until the batch has this many steps.
        seed: Seeds the draw and the numbering of the items.
    """

    min_steps: int
    seed: int


@dataclass(frozen=True)
class LabellersConfig:
    """Who labels.

    Attributes:
        llm: Window-labelling runs over the same windows with the same prompt. Their labels already exist.
        human: One neutral code per person, such as L1.
    """

    llm: list[str]
    human: list[str]

    @property
    def codes(self) -> list[str]:
        """Every labeller, LLM runs first."""
        return [*self.llm, *self.human]


@dataclass(frozen=True)
class AssignConfig:
    """Who labels which steps.

    Attributes:
        rule: A name in assign.ASSIGNMENT_RULES.
        llm_share: The share of the batch's steps that each LLM run labels, above 0 and up to 1.
        human_share: The same for each person, or None if human_steps is set.
        human_steps: The most steps that each person labels, or None if human_share is set. Exactly one is set.
        min_labels: Every step gets at least this many labels, LLM runs and people together.
        seed: Seeds the assignment and each person's order.
    """

    rule: str
    llm_share: float
    human_share: float | None
    human_steps: int | None
    min_labels: int
    seed: int


@dataclass(frozen=True)
class CollectConfig:
    """Which answers are read.

    Attributes:
        round: Numbers one collection of answers and its reconciliation, from 1. The outputs are named
            <batch>_r<round>, so new answers or new settings get a new round and never replace an earlier result.
        skipped: The people who did not take part. All their steps count as skipped.
    """

    round: int
    skipped: list[str]


@dataclass(frozen=True)
class BatchConfig:
    """One label batch.

    Attributes:
        batch: Names the batch's folders; letters, digits, "_" and "-" only.
        description: One line on what the batch is for.
        output_root: The raw folder of the labelling runs; the batch's raw folder goes beside them.
        results_root: The results folder of the runs; the batch's aggregate tables go beside theirs.
        clean_streams_dir: The clean streams the runs were cut from; the sheets rebuild their windows from them.
    """

    batch: str
    description: str
    sample: SampleConfig
    labellers: LabellersConfig
    assign: AssignConfig
    collect: CollectConfig
    reconcile: ReconcileConfig
    output_root: str
    results_root: str
    clean_streams_dir: str

    @property
    def round_name(self) -> str:
        """Names the outputs of one round, and is their run ID in data engineering."""
        return f"{self.batch}_r{self.collect.round}"

    def shares(self, n_steps: int) -> dict[str, float]:
        """Each labeller's share of a batch with n_steps steps."""
        assign = self.assign
        human = assign.human_share if assign.human_steps is None else min(1.0, assign.human_steps / n_steps)
        return {**dict.fromkeys(self.labellers.llm, assign.llm_share), **dict.fromkeys(self.labellers.human, human)}

    @property
    def most_steps(self) -> int | None:
        """The most steps that the labellers can cover with min_labels labels each; None if there is no limit.

        S steps need min_labels * S labels. The LLM runs give llm_share * S each, and P people give human_steps each:
            min_labels * S <= runs * llm_share * S + P * human_steps.
        Shares grow with the batch, so they set no limit.
        """
        from_people = self.assign.min_labels - len(self.labellers.llm) * self.assign.llm_share   # labels per step
        if self.assign.human_steps is None or from_people <= 0:
            return None
        return math.floor(len(self.labellers.human) * self.assign.human_steps / from_people + 1e-9)


@dataclass(frozen=True)
class BatchPaths:
    """The files of one batch and of one round of it. Everything but the two results folders is gitignored.

    Attributes:
        root: The batch's raw folder: what was sent, and what came back.
        sheets_dir: One page per person; send each person theirs.
        key_dir: The items, the assignment and the provenance; keep this folder from the people who label.
        responses_dir: Where the exported files are collected by hand.
        results_dir: Aggregate tables on the batch, safe to commit.
        round_dir: The round's raw folder, beside the batch's and the labelling runs'.
        all_labels: Every labeller's labels in one table: the only file that passes from gathering to reconciling.
        reconciled: One row per step after the reconciliation.
        round_results_dir: The round's results, safe to commit: the exports it read, its settings, the labels by step
            number, and aggregate tables.
    """

    root: Path
    sheets_dir: Path
    key_dir: Path
    responses_dir: Path
    results_dir: Path
    round_dir: Path
    all_labels: Path
    reconciled: Path
    round_results_dir: Path


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def load_batch_config(path: Path) -> BatchConfig:
    """Loads a batch config and checks its values.

    Args:
        path: The YAML config file.

    Returns:
        The config.

    Raises:
        ConfigError: If keys are unknown or missing, a value is out of range, or the settings contradict each other
            whatever windows are drawn. feasibility.check_batch checks the rest, once the windows are known.
    """
    config = load_config(path, BatchConfig)
    who, assign, rec = config.labellers, config.assign, config.reconcile
    _require(re.fullmatch(NAME_PATTERN, config.batch) is not None,
             f"batch: letters, digits, '_' and '-' only, got {config.batch!r}")
    _require(config.sample.min_steps >= 1, f"sample.min_steps: at least 1, got {config.sample.min_steps}")
    _require(bool(who.llm), "labellers.llm: at least one run; the batch's windows come from it")
    _require(bool(who.human) and all(isinstance(c, str) and re.fullmatch(CODE_PATTERN, c) for c in who.human),
             f"labellers.human: codes of 1 to 16 letters, digits, '_' or '-', got {who.human}")
    _require(len(set(who.codes)) == len(who.codes), f"labellers: a labeller appears twice in {who.codes}")

    _require(assign.rule in ASSIGNMENT_RULES, f"assign.rule: one of {sorted(ASSIGNMENT_RULES)}, got {assign.rule!r}")
    _require((assign.human_share is None) != (assign.human_steps is None),
             "assign: set either human_share or human_steps, and the other one to null")
    for name, share in (("llm_share", assign.llm_share), ("human_share", assign.human_share)):
        _require(share is None or 0 < share <= 1, f"assign.{name}: above 0 and at most 1, got {share}")
    _require(assign.human_steps is None or assign.human_steps >= 1,
             f"assign.human_steps: at least 1, got {assign.human_steps}")
    _require(1 <= assign.min_labels <= len(who.codes),
             f"assign.min_labels: from 1 to {len(who.codes)} (every labeller), got {assign.min_labels}")
    per_person = (assign.min_labels - len(who.llm) * assign.llm_share) / len(who.human)   # share that min_labels needs
    if assign.human_steps is None:
        # The labels per step, averaged over the batch, are the sum of the shares, so min_labels cannot be above it.
        total = sum(config.shares(config.sample.min_steps).values())
        _require(total >= assign.min_labels - 1e-9,
                 f"assign: the shares add up to {total:g} labels per step, below min_labels {assign.min_labels}; "
                 f"this needs a human_share of at least {per_person:g}")
    elif config.most_steps is not None:
        _require(config.sample.min_steps <= config.most_steps,
                 f"assign: {len(who.human)} people with {assign.human_steps} steps each cover at most "
                 f"{config.most_steps} steps with {assign.min_labels} labels per step, below sample.min_steps "
                 f"{config.sample.min_steps}; this needs human_steps of at least "
                 f"{math.ceil(per_person * config.sample.min_steps - 1e-9)}")

    _require(config.collect.round >= 1, f"collect.round: at least 1, got {config.collect.round}")
    skipped = config.collect.skipped
    _require(set(skipped) <= set(who.human) and len(set(skipped)) == len(skipped),
             f"collect.skipped: codes from labellers.human, each once, got {skipped}")

    _require(rec.rule in RECONCILE_RULES, f"reconcile.rule: one of {sorted(RECONCILE_RULES)}, got {rec.rule!r}")
    _require(rec.min_human_votes >= 1, f"reconcile.min_human_votes: at least 1, got {rec.min_human_votes}")
    _require(assign.min_labels - len(who.llm) >= rec.min_human_votes,
             f"assign.min_labels {assign.min_labels} can leave a step with {assign.min_labels - len(who.llm)} people "
             f"beside the LLM, below reconcile.min_human_votes {rec.min_human_votes}; such a step never gets a label")
    _require(0.5 < rec.min_agreement <= 1,
             f"reconcile.min_agreement: above 0.5 and at most 1, got {rec.min_agreement}")
    return config


def batch_paths(config: BatchConfig) -> BatchPaths:
    """The files of the batch, in folders named <batch>, and of the round, in folders named <batch>_r<round>."""
    raw, results = resolve(config.output_root), resolve(config.results_root)
    root, round_dir = raw / config.batch, raw / config.round_name
    return BatchPaths(root=root, sheets_dir=root / "sheets", key_dir=root / "key", responses_dir=root / "responses",
                      results_dir=results / config.batch, round_dir=round_dir,
                      all_labels=round_dir / "all_labels.csv", reconciled=round_dir / "reconciled.csv",
                      round_results_dir=results / config.round_name)
