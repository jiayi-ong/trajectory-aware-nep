"""Hand-built metric cases on the pricing file of the internal metric explorer.

A state is named by the edit units it contains. "GL" is the anchor plus the
zero-count guard (G) and the debug log (L); the empty name "" is the anchor.

Units:
    G  two-line zero-count guard in unit_price
    L  debug log print(price) in unit_price
    X  the same debug log text, but in estimate_price
    R  rounding to 2 decimals, inserted under the pricing comment
    Q  rounding to 1 decimal at the same place as R
    V  the pricing comment replaced by R's rounding line
    W  three-line audit block in audit_price
    U  W shortened to its first and third lines

CASES holds the P1 definitional cases: each expected value is worked out by
hand from these units (or stated by the explorer), never by running the code.
The unit tests in tests/unit/test_metrics_*.py check the same definitions in
more detail; tests/unit/test_cases.py checks that every case here holds.
"""

from dataclasses import dataclass, field

from nep_eval.metrics.base import MetricInput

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


@dataclass(frozen=True)
class Case:
    """One definitional case: inputs, metric, output and the hand-derived expectation.

    Attributes:
        metric: Metric key.
        output: Pooled output checked.
        label: What the case shows, in plain words.
        inputs: The examples.
        expected: Expected pooled value; None means "unavailable".
        params: Parameter overrides.
        source: "explorer" (stated by the explorer) or "edge" (an edge case).
    """

    metric: str
    output: str
    label: str
    inputs: tuple[MetricInput, ...]
    expected: float | None
    params: dict = field(default_factory=dict)
    source: str = "explorer"


def raw_input(current: str, predicted: str | None, futures: tuple[str, ...],
              example_id: str = "e0") -> MetricInput:
    """An example built from raw text, for edge cases outside the pricing file."""
    return MetricInput(example_id, "d0", f"t-{example_id}", 0, current, predicted, futures)


def _i(predicted: str | None, trace: list[str], example_id: str = "e0") -> MetricInput:
    return make_input(predicted, trace, example_id)


CASES: tuple[Case, ...] = (
    # Immediate accuracy.
    Case("exact_match", "exact_match", "EM at h = 2 counts an invalid output as a miss",
         (_i("GR", ["G", "GR"], "a"), _i("G", ["G", "GR"], "b"), _i(None, ["G", "GR"], "c")),
         1 / 3, {"h": 2}),
    Case("exact_match", "exact_match", "a trace too short for h = 2 is censored, so EM is unavailable",
         (_i("G", ["G"]),), None, {"h": 2}, "edge"),
    Case("line_jaccard", "jaccard_macro", "the unchanged anchor shares 14 of 16 unique lines with G",
         (_i("", ["G"]),), 14 / 16),
    Case("line_jaccard", "jaccard_macro", "two empty files are identical (J = 1)",
         (raw_input("", "", ("",)),), 1.0, source="edge"),
    Case("edit_f1", "edit_f1", "an extra log block halves precision: F1 = 2/3",
         (_i("GL", ["G"]),), 2 / 3),
    Case("edit_f1", "edit_f1", "correct abstention on a no-edit target gives no F1 at all",
         (_i("", [""]),), None, source="edge"),
    Case("location_f1", "location_f1", "the log text in the wrong function: no location credit",
         (_i("X", ["L"]),), 0.0),
    Case("location_f1", "location_f1", "rounding at the right place, wrong precision: full location credit",
         (_i("Q", ["R"]),), 1.0),
    Case("content_f1", "content_f1", "the log text in the wrong function: full content credit",
         (_i("X", ["L"]),), 1.0),
    Case("content_f1", "content_f1", "a replacement in place of an insert still has the right text",
         (_i("V", ["R"]),), 1.0),
    # Intervention, work and reliability.
    Case("fir", "fir", "one of two no-edit targets gets an audit block",
         (_i("W", [""], "a"), _i("", [""], "b"), _i("G", ["G"], "c")), 1 / 2),
    Case("fir", "fir", "with no no-edit targets FIR is unavailable, not 0",
         (_i("G", ["G"]),), None, source="edge"),
    Case("unnecessary_lines", "unnecessary_lines", "3 audit lines and 0 lines over two no-edit targets",
         (_i("W", [""], "a"), _i("", [""], "b")), 1.5),
    Case("coverage", "coverage", "an unchanged but valid file is covered; an invalid one is not",
         (_i("G", ["G"], "a"), _i(None, ["G"], "b"), _i("", [""], "c")), 2 / 3, source="edge"),
    Case("work_reduction", "work_reduction", "exact G saves 2 of 2 lines; G plus audit leaves 3",
         (_i("G", ["G"], "a"), _i("GW", ["G"], "b")), 1 - 3 / 4),
    Case("worsening_rate", "worsening_rate", "equal work to doing nothing (D = W) is not worse",
         (_i("GLX", ["G"]),), 0.0, source="edge"),
    # Persistence and future alignment.
    Case("stable_f1", "stable_f1", "the log disappears at t+2, so only G is stable (k = 2)",
         (_i("GL", ["GL", "G"]),), 2 / 3, {"k": 2}),
    Case("stable_f1", "stable_f1", "one absent snapshot breaks stability at k = 3",
         (_i("L", ["L", "R", "L"]),), 0.0, {"k": 3}),
    Case("stable_f1", "stable_f1", "the gap allowance forgives that absent snapshot",
         (_i("L", ["L", "R", "L"]),), 1.0, {"k": 3, "gap_allowance": 1}),
    Case("future_at_w", "future_at_w", "G appears at t+2 and stays: found with W = 2",
         (_i("G", ["L", "G", "GR"]),), 1.0, {"W": 2, "k": 2}),
    Case("future_at_w", "future_at_w", "a brief appearance at t+2 earns nothing",
         (_i("L", ["G", "L", "R"]),), 0.0, {"W": 2, "k": 2}),
    Case("exact_within", "exact_within", "R first appears exactly at t+2: a hit with H = 2",
         (_i("R", ["L", "R"]),), 1.0, {"H": 2}),
    Case("exact_within", "exact_within", "an early hit on a short trace is censored, not counted",
         (_i("L", ["L"]),), None, {"H": 2}, "edge"),
    Case("terminal_f1", "terminal_f1", "the log is gone by the end, so GL scores 2/3 at the endpoint",
         (_i("GL", ["GL", "G"]),), 2 / 3),
    # Anticipation.
    Case("lead", "lead_mean", "G vanishes at t+2, so its lasting run starts at t+3",
         (_i("G", ["G", "R", "GR", "GLR"]),), 3.0, {"W": 3, "k": 2}),
    Case("lead", "lead_hit_rate", "G lasts from t+2; the extra log never appears",
         (_i("GL", ["R", "GR", "G"]),), 1 / 2, {"W": 2, "k": 2}),
    Case("lead_lines", "lead_lines_median", "3 audit lines added, then removed, then the guard: 8 lines",
         (_i("G", ["W", "G", "GR"]),), 8.0, {"W": 2, "k": 2}),
    # Retention.
    Case("durability", "durability", "present at t+1 and t+2 of 3 (alpha = 0.8)",
         (_i("L", ["L", "LR", "R"]),), 1.8 / 2.44, {"H": 3, "alpha": 0.8}),
    Case("durability", "durability", "two of three audit lines remain at t+2",
         (_i("W", ["W", "U"]),), (1 + 0.8 * 2 / 3) / 1.8, {"H": 2, "alpha": 0.8}),
    Case("survival", "survival_b1", "one block fails after 1 line, one is censored after 3",
         (_i("L", ["L", "", "W"], "a"), _i("G", ["G", "GW"], "b")), 0.5,
         {"budgets": (1, 3, 5), "primary_budget": 1}),
    Case("survival", "survival_b5", "S(5) lies beyond the largest observed progress",
         (_i("L", ["L", "", "W"], "a"), _i("G", ["G", "GW"], "b")), None,
         {"budgets": (1, 3, 5), "primary_budget": 1}, "edge"),
    Case("rollback_at_h", "rollback_at_h", "the log is lost by t+2, the guard stays",
         (_i("GL", ["GL", "G"]),), 1 / 2, {"H": 2}),
    Case("rollback_at_h", "rollback_at_h", "removed at t+2 but back by t+3: not rolled back",
         (_i("L", ["L", "R", "LR"]),), 0.0, {"H": 3}),
    Case("line_burden", "line_burden", "the extra log line is never seen",
         (_i("GL", ["G", "GR"]),), 1 / 3, {"H": 2}),
    Case("line_burden", "line_burden", "the log is seen, then removed",
         (_i("L", ["L", "R"]),), 1.0, {"H": 2}),
)
