"""Shared types and helpers for metric definitions (docs/metric-definitions.md, section 2.3)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from nep_eval.diffs import Block, extract_blocks, line_work
from nep_eval.metrics.common import PooledValue

OK = "ok"
CENSORED = "censored"
UNAVAILABLE = "unavailable"
NO_VALID_PREDICTION = "no valid prediction"
NO_PREDICTED_BLOCKS = "no predicted blocks"


@dataclass(frozen=True)
class MetricInput:
    """Everything a metric may read for one prediction opportunity.

    Attributes:
        example_id: Unique id of the opportunity.
        developer_id: Developer id, used as a cluster for uncertainty.
        trajectory_id: Trajectory id, also usable as a cluster.
        anchor_index: Position of the anchor in its trajectory.
        current: The anchor state x.
        predicted: The predicted state, or None when the output is missing
            or invalid. An empty string is a valid prediction of an empty file.
        futures: The observed states y_1, ..., y_F after the anchor.
    """

    example_id: str
    developer_id: str
    trajectory_id: str
    anchor_index: int
    current: str
    predicted: str | None
    futures: tuple[str, ...]

    def __post_init__(self) -> None:
        # docs/project-context.md: every anchor has at least an observed next state.
        assert len(self.futures) >= 1, f"{self.example_id}: needs at least the next state y_1"

    @property
    def is_valid(self) -> bool:
        """True when the prediction parsed into a code state."""
        return self.predicted is not None

    @property
    def follow_up(self) -> int:
        """F, the number of observed future states."""
        return len(self.futures)


Params = Mapping[str, object]
Evidence = Callable[[MetricInput, Params], list[dict]]
Pool = Callable[[pd.DataFrame, Params], dict[str, PooledValue]]


@dataclass(frozen=True)
class MetricDefinition:
    """One metric: what it asks, how it gathers evidence and how it pools.

    Attributes:
        key: Registry key, as in docs/metric-definitions.md.
        label: Human-readable name.
        family: Group, e.g. "immediate" or "retention".
        version: Versioned name of the metric's own rule.
        question: The one question the metric answers.
        direction: "higher", "lower" or "descriptive" (no direction claimed).
        unit: What one evidence row is: "example" or "block".
        population: "scheduled" (invalid outputs count as misses) or "valid".
        primary: The pooled output that stands for the metric.
        evidence: Builds the evidence rows of one input.
        pool: Pools an evidence table into named PooledValues.
        default_params: Parameter defaults; overrides go through resolve_params.
    """

    key: str
    label: str
    family: str
    version: str
    question: str
    direction: str
    unit: str
    population: str
    primary: str
    evidence: Evidence
    pool: Pool
    default_params: Mapping[str, object]


def evidence_row(status: str, reason: str | None = None, **values: object) -> dict:
    """Builds one evidence row; every status other than ok must say why."""
    assert status in (OK, CENSORED, UNAVAILABLE), f"unknown status {status!r}"
    assert (status == OK) == (reason is None), f"status {status!r} with reason {reason!r}"
    return {"status": status, "reason": reason, **values}


def ok_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Returns the rows that enter a pooled value."""
    return table[table["status"] == OK]


# The caches only avoid recomputing pure functions on the same text pairs.
@lru_cache(maxsize=65536)
def blocks_between(a: str, b: str) -> tuple[Block, ...]:
    """Returns E(a, b) under diff_v1 as an immutable tuple."""
    return tuple(extract_blocks(a, b))


@lru_cache(maxsize=65536)
def work_between(a: str, b: str) -> int:
    """Returns d(a, b), the diff_v1 line work."""
    return line_work(a, b)
