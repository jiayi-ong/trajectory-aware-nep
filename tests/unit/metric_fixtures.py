"""Shared fixture for metric tests: the pricing file from the internal metric explorer.

The layout and its edit units live in nep_assess.cases (shared with the P1
notebook). Expected scores in the tests are worked out by hand from those
units, following the explorer's case descriptions.
"""

import pandas as pd

from nep_assess.cases import make_input, state  # noqa: F401 (re-exported for the tests)
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.common import PooledValue
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params


def score(
    key: str, inputs: list[MetricInput], **params: object
) -> tuple[pd.DataFrame, dict[str, PooledValue]]:
    """Runs one registered metric: its evidence table and its pooled values."""
    definition = METRICS[key]
    resolved = resolve_params(definition, params)
    table = evidence_table(definition, inputs, resolved)
    return table, definition.pool(table, resolved)
