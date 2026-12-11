"""Runs registered metrics on simulated inputs and lays the results out as tables."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.common import PooledValue
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params


@dataclass(frozen=True)
class MetricRun:
    """One metric on one set of inputs.

    Attributes:
        key: Metric key.
        params: The resolved parameters.
        table: The evidence table (raw rows).
        pooled: The pooled outputs.
    """

    key: str
    params: dict
    table: pd.DataFrame
    pooled: dict[str, PooledValue]

    @property
    def primary(self) -> float | None:
        """The value of the metric's primary output."""
        return self.pooled[METRICS[self.key].primary].value


def run_metric(key: str, inputs: Sequence[MetricInput],
               overrides: Mapping[str, object] | None = None) -> MetricRun:
    """Evidence table and pooled values of one metric."""
    definition = METRICS[key]
    params = resolve_params(definition, overrides or {})
    table = evidence_table(definition, inputs, params)
    return MetricRun(key, params, table, definition.pool(table, params))


def run_metrics(keys: Sequence[str], inputs: Sequence[MetricInput],
                metric_params: Mapping[str, Mapping[str, object]] | None = None
                ) -> dict[str, MetricRun]:
    """run_metric for each key, with that metric's parameter overrides."""
    metric_params = metric_params or {}
    unknown = set(metric_params) - set(keys)
    assert not unknown, f"parameters given for metrics not run: {sorted(unknown)}"
    return {key: run_metric(key, inputs, metric_params.get(key)) for key in keys}


def pooled_frame(runs: Mapping[str, MetricRun], **labels: object) -> pd.DataFrame:
    """One row per (metric, output): value, numerator, denominator, n_eligible,
    reason and whether it is the primary output, plus the given label columns."""
    rows = []
    for key, run in runs.items():
        for output, pooled in run.pooled.items():
            rows.append({**labels, "metric": key, "output": output,
                         "primary": output == METRICS[key].primary, "value": pooled.value,
                         "numerator": pooled.numerator, "denominator": pooled.denominator,
                         "n_eligible": pooled.n_eligible, "reason": pooled.reason})
    return pd.DataFrame(rows)


def status_counts(runs: Mapping[str, MetricRun]) -> pd.DataFrame:
    """Rows per status for each metric (a support diagnostic, definitions section 5)."""
    rows = []
    for key, run in runs.items():
        counts = run.table["status"].value_counts()
        rows.append({"metric": key, **{s: int(counts.get(s, 0))
                                       for s in ("ok", "censored", "unavailable")}})
    return pd.DataFrame(rows)
