"""Shared fixture for metric tests: the pricing file from the internal metric explorer.

A state is named by the edit units it contains. "GL" is the anchor plus the
zero-count guard (G) and the debug log (L); the empty name "" is the anchor.
Expected scores in the tests are worked out by hand from these units, following
the explorer's case descriptions.

Units:
    G  two-line zero-count guard in unit_price
    L  debug log print(price) in unit_price
    X  the same debug log text, but in estimate_price
    R  rounding to 2 decimals, inserted under the pricing comment
    Q  rounding to 1 decimal at the same place as R
    V  the pricing comment replaced by R's rounding line
    W  three-line audit block in audit_price
    U  W shortened to its first and third lines
"""

from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.common import PooledValue
from nep_eval.metrics.registry import METRICS, evidence_table, resolve_params

import pandas as pd

GUARD = ["    if count == 0:", "        return 0.0"]
LOG = ["    print(price)"]
ROUND_2 = ["    price = round(price, 2)"]
ROUND_1 = ["    price = round(price, 1)"]
COMMENT = ["    # Return the final unit price."]
AUDIT = ['    event = {"price": price}', '    event["source"] = "manual"', "    print(event)"]
AUDIT_SHORT = ['    event = {"price": price}', "    print(event)"]


def state(names: str) -> str:
    """Renders the pricing file containing the named edit units."""

    def unit(name: str, lines: list[str]) -> list[str]:
        return lines if name in names else []

    if "V" in names:
        rounding_slot = ROUND_2
    else:
        rounding_slot = COMMENT + unit("R", ROUND_2) + unit("Q", ROUND_1)
    audit_slot = AUDIT if "W" in names else AUDIT_SHORT if "U" in names else []
    lines = [
        "def unit_price(total, count):",
        '    """Return the average price per item."""',
        "    if count < 0:",
        '        raise ValueError("negative count")',
        *unit("G", GUARD),
        "    price = total / count",
        *unit("L", LOG),
        "    price = max(0.0, price)",
        *rounding_slot,
        "    return price",
        "",
        "",
        "def estimate_price(base, tax_rate):",
        '    """Estimate the price including tax."""',
        "    tax = base * tax_rate",
        "    price = base + tax",
        *unit("X", LOG),
        "    return price",
        "",
        "",
        "def audit_price(price):",
        '    """Normalize a price for auditing."""',
        "    price = max(0.0, price)",
        *audit_slot,
        "    return price",
    ]
    return "\n".join(lines) + "\n"


def make_input(
    predicted: str | None, trace: list[str], example_id: str = "e0", developer_id: str = "d0"
) -> MetricInput:
    """Builds a MetricInput anchored at the plain file.

    Args:
        predicted: Unit names of the predicted state, or None for an invalid output.
        trace: Unit names of the observed states y_1, y_2, ...
        example_id: The example's id.
        developer_id: The example's developer id.
    """
    return MetricInput(
        example_id=example_id,
        developer_id=developer_id,
        trajectory_id=f"t-{example_id}",
        anchor_index=0,
        current=state(""),
        predicted=None if predicted is None else state(predicted),
        futures=tuple(state(names) for names in trace),
    )


def score(
    key: str, inputs: list[MetricInput], **params: object
) -> tuple[pd.DataFrame, dict[str, PooledValue]]:
    """Runs one registered metric: its evidence table and its pooled values."""
    definition = METRICS[key]
    resolved = resolve_params(definition, params)
    table = evidence_table(definition, inputs, resolved)
    return table, definition.pool(table, resolved)
