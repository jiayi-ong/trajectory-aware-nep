"""Metric groups (MetricSpec) and the per-condition population counts (spec 9)."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import pandas as pd

from nep_eval.metrics.common import PooledValue, valid_rows
from nep_eval.metrics.edit_f1 import pooled_edit
from nep_eval.metrics.exact_match import pooled_em
from nep_eval.metrics.intervention import pooled_fir
from nep_eval.metrics.jaccard import pooled_jaccard
from nep_eval.metrics.stable_f1 import pooled_stable
from nep_eval.metrics.work import pooled_work


@dataclass(frozen=True)
class MetricSpec:
    """One group of pooled metrics and the population it is compared on.

    Attributes:
        key: Group name, e.g. "em_h1", "jaccard", "edit", "fir", "work".
        fn: Pooled function from examples to {metric name: PooledValue}.
        population: "scheduled" (all scheduled rows) or "valid" (valid rows
            only). It decides which rows a paired comparison keeps.
    """

    key: str
    fn: Callable[[pd.DataFrame], dict[str, PooledValue]]
    population: str


def _only(
    examples: pd.DataFrame,
    fn: Callable[[pd.DataFrame], dict[str, PooledValue]],
    key: str,
) -> dict[str, PooledValue]:
    """Runs a pooled function and keeps only one of its returned metrics."""
    return {key: fn(examples)[key]}


def metric_specs(em_horizons: list[int]) -> list[MetricSpec]:
    """Returns the iteration-1 metric groups.

    EM counts invalid predictions as misses, so it is compared on all
    scheduled rows. pooled_em also returns the valid-only variant, which is
    defined over valid rows. It gets its own "valid" spec, so a paired
    comparison computes it on the IDs valid in both arms (spec 9: the common
    eligible population), not on each arm's own valid set. The other metrics
    are defined over valid rows only.
    """
    specs: list[MetricSpec] = []
    for h in em_horizons:
        em = partial(pooled_em, h=h)
        specs.append(MetricSpec(f"em_h{h}", partial(_only, fn=em, key=f"em_h{h}"), "scheduled"))
        specs.append(MetricSpec(f"em_h{h}_valid_only",
                                partial(_only, fn=em, key=f"em_h{h}_valid_only"), "valid"))
    specs.append(MetricSpec("jaccard", pooled_jaccard, "valid"))
    specs.append(MetricSpec("edit", pooled_edit, "valid"))
    specs.append(MetricSpec("stable_h2", pooled_stable, "valid"))
    specs.append(MetricSpec("fir", pooled_fir, "valid"))
    specs.append(MetricSpec("work", pooled_work, "valid"))
    return specs


def population_counts(examples: pd.DataFrame) -> dict[str, float | None]:
    """Counts the rows of one condition by status.

    Returns:
        scheduled (all rows), completed and baseline (generation_status),
        valid (is_valid), invalid (parse_status), failed, skipped and missing
        (generation_status), and coverage = valid / scheduled, which is None
        when there are no rows.
    """
    status = examples["generation_status"]
    scheduled = len(examples)
    valid = len(valid_rows(examples, "population_counts"))
    return {
        "scheduled": scheduled,
        "completed": int((status == "completed").sum()),
        "baseline": int((status == "baseline").sum()),
        "valid": valid,
        "invalid": int((examples["parse_status"] == "invalid").sum()),
        "failed": int((status == "failed").sum()),
        "skipped": int((status == "skipped").sum()),
        "missing": int((status == "missing").sum()),
        "coverage": valid / scheduled if scheduled > 0 else None,
    }
