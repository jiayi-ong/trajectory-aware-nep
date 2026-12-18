"""The 20 candidate metrics in one place (docs/metric-definitions.md, section 4).

Each MetricDefinition pairs an evidence function (rows for one input) with a
pool function (named PooledValues for a table of rows). To run a metric:

    params = resolve_params(METRICS[key], overrides)
    table = evidence_table(METRICS[key], inputs, params)
    pooled = METRICS[key].pool(table, params)

Evidence tables are kept so that every pooled number can be recomputed, and
bootstrapped by developer, from the raw rows.
"""

from collections.abc import Mapping, Sequence

import pandas as pd

from nep_eval.matching import CONTENT_MATCH_VERSION, LOCATION_MATCH_VERSION, MATCH_VERSION
from nep_eval.metrics.anticipation import lead_evidence, pool_lead, pool_lead_lines
from nep_eval.metrics.base import MetricDefinition, MetricInput
from nep_eval.metrics.coverage import coverage_evidence, pool_coverage
from nep_eval.metrics.edit_diagnostics import (
    content_f1_evidence, location_f1_evidence, pool_content_f1, pool_location_f1,
)
from nep_eval.metrics.edit_f1 import edit_f1_evidence, pool_edit_f1
from nep_eval.metrics.exact_match import exact_match_evidence, pool_exact_match
from nep_eval.metrics.future import (
    exact_within_evidence, future_at_w_evidence, pool_exact_within, pool_future_at_w,
    pool_terminal_f1, terminal_f1_evidence,
)
from nep_eval.metrics.intervention import intervention_evidence, pool_fir, pool_unnecessary_lines
from nep_eval.metrics.jaccard import jaccard_evidence, pool_jaccard
from nep_eval.metrics.retention_metrics import (
    burden_evidence, durability_evidence, pool_durability, pool_line_burden, pool_rollback,
    pool_survival, rollback_evidence, survival_evidence,
)
from nep_eval.metrics.stability import pool_stable_f1, stable_f1_evidence
from nep_eval.metrics.work import pool_work_reduction, pool_worsening_rate, work_evidence

_DEFINITIONS = [
    # Immediate accuracy.
    MetricDefinition(
        key="exact_match", label="Exact match at offset h", family="immediate", version="em_v1",
        question="Is the predicted file exactly the file observed h steps later?",
        direction="higher", unit="example", population="scheduled", primary="exact_match",
        evidence=exact_match_evidence, pool=pool_exact_match, default_params={"h": 1},
    ),
    MetricDefinition(
        key="line_jaccard", label="Whole-file line Jaccard", family="immediate",
        version="jaccard_v1",
        question="How much line text do the predicted file and the next file share?",
        direction="higher", unit="example", population="valid", primary="jaccard_macro",
        evidence=jaccard_evidence, pool=pool_jaccard, default_params={},
    ),
    MetricDefinition(
        key="edit_f1", label="Joint edit micro-F1", family="immediate", version=MATCH_VERSION,
        question="Does the prediction make the right change, in the right place?",
        direction="higher", unit="example", population="valid", primary="edit_f1",
        evidence=edit_f1_evidence, pool=pool_edit_f1, default_params={},
    ),
    MetricDefinition(
        key="location_f1", label="Location-only edit F1", family="immediate diagnostic",
        version=LOCATION_MATCH_VERSION,
        question="Did the prediction find the place the developer edited?",
        direction="higher", unit="example", population="valid", primary="location_f1",
        evidence=location_f1_evidence, pool=pool_location_f1, default_params={},
    ),
    MetricDefinition(
        key="content_f1", label="Content-only edit F1", family="immediate diagnostic",
        version=CONTENT_MATCH_VERSION,
        question="Did the prediction contain the right changed text, wherever it put it?",
        direction="higher", unit="example", population="valid", primary="content_f1",
        evidence=content_f1_evidence, pool=pool_content_f1, default_params={},
    ),
    # Intervention, work and reliability.
    MetricDefinition(
        key="fir", label="False-intervention rate", family="intervention", version="fir_v1",
        question="When the developer makes no next edit, how often does the model propose one?",
        direction="lower", unit="example", population="valid", primary="fir",
        evidence=intervention_evidence, pool=pool_fir, default_params={},
    ),
    MetricDefinition(
        key="unnecessary_lines", label="Unnecessary lines on no-edit targets",
        family="intervention", version="unnecessary_v1",
        question="When the developer makes no next edit, how many lines are changed for nothing?",
        direction="lower", unit="example", population="valid", primary="unnecessary_lines",
        evidence=intervention_evidence, pool=pool_unnecessary_lines, default_params={},
    ),
    MetricDefinition(
        key="coverage", label="Prediction coverage", family="reliability", version="coverage_v1",
        question="How often does the model return a usable prediction?",
        direction="higher", unit="example", population="scheduled", primary="coverage",
        evidence=coverage_evidence, pool=pool_coverage, default_params={},
    ),
    MetricDefinition(
        key="work_reduction", label="Pooled remaining-work reduction", family="work",
        version="work_v1",
        question="Across edit targets, how much of the needed line work does the prediction remove?",
        direction="higher", unit="example", population="valid", primary="work_reduction",
        evidence=work_evidence, pool=pool_work_reduction, default_params={},
    ),
    MetricDefinition(
        key="worsening_rate", label="Worsening rate", family="work", version="worsening_v1",
        question="On how many edit targets does the prediction leave more work than doing nothing?",
        direction="lower", unit="example", population="valid", primary="worsening_rate",
        evidence=work_evidence, pool=pool_worsening_rate, default_params={},
    ),
    # Persistence and future alignment.
    MetricDefinition(
        key="stable_f1", label="Stable next-edit micro-F1", family="persistence",
        version="stable_v1",
        question="Does the prediction recover the parts of the next edit that last?",
        direction="higher", unit="example", population="valid", primary="stable_f1",
        evidence=stable_f1_evidence, pool=pool_stable_f1,
        default_params={"k": 2, "gap_allowance": 0},
    ),
    MetricDefinition(
        key="future_at_w", label="Durable future edit F1 (Future@W)", family="future alignment",
        version="future_v1",
        question="Does the prediction match a lasting change made in the next W snapshots?",
        direction="higher", unit="example", population="valid", primary="future_at_w",
        evidence=future_at_w_evidence, pool=pool_future_at_w, default_params={"W": 3, "k": 2},
    ),
    MetricDefinition(
        key="exact_within", label="Exact match within H", family="future alignment",
        version="exact_within_v1",
        question="Does the whole predicted file appear exactly in the next H snapshots?",
        direction="higher", unit="example", population="scheduled", primary="exact_within",
        evidence=exact_within_evidence, pool=pool_exact_within, default_params={"H": 3},
    ),
    MetricDefinition(
        key="terminal_f1", label="Terminal edit alignment", family="endpoint alignment",
        version="terminal_v1",
        question="Does the prediction make the edits that lead to the last observed state?",
        direction="higher", unit="example", population="valid", primary="terminal_f1",
        evidence=terminal_f1_evidence, pool=pool_terminal_f1, default_params={},
    ),
    # Anticipation. The two share evidence; they differ in the clock of the lead.
    MetricDefinition(
        key="lead", label="Durable anticipation lead", family="anticipation", version="lead_v1",
        question="How many snapshots pass before the developer makes and keeps a predicted block?",
        direction="higher", unit="block", population="valid", primary="lead_hit_rate",
        evidence=lead_evidence, pool=pool_lead, default_params={"W": 3, "k": 2},
    ),
    MetricDefinition(
        key="lead_lines", label="Anticipation lead in changed lines", family="anticipation",
        version="lead_lines_v1",
        question="How much editing happens before a predicted block's first lasting run?",
        direction="descriptive", unit="block", population="valid", primary="lead_lines_median",
        evidence=lead_evidence, pool=pool_lead_lines, default_params={"W": 3, "k": 2},
    ),
    # Retention.
    MetricDefinition(
        key="durability", label="Weighted predicted-edit durability", family="retention",
        version="durability_v1",
        question="Over the next snapshots, how much of what the model proposed is in the code?",
        direction="higher", unit="example", population="valid", primary="durability",
        evidence=durability_evidence, pool=pool_durability, default_params={"H": 5, "alpha": 0.8},
    ),
    MetricDefinition(
        key="survival", label="Predicted-edit survival over editing progress",
        family="retention", version="survival_v1",
        question="Once a predicted block is in the next state, how much editing does it survive?",
        direction="higher", unit="block", population="valid", primary="survival",
        evidence=survival_evidence, pool=pool_survival,
        default_params={"budgets": (2, 5, 10, 20), "primary_budget": 10},
    ),
    MetricDefinition(
        key="rollback_at_h", label="Rollback at H", family="retention", version="rollback_v1",
        question="Of the predicted blocks in the next state, what share are gone at checkpoint H?",
        direction="lower", unit="block", population="valid", primary="rollback_at_h",
        evidence=rollback_evidence, pool=pool_rollback, default_params={"H": 3},
    ),
    MetricDefinition(
        key="line_burden", label="Line burden at H", family="retention", version="burden_v1",
        question="What share of proposed added lines never appear, or appear and are removed?",
        direction="lower", unit="example", population="valid", primary="line_burden",
        evidence=burden_evidence, pool=pool_line_burden, default_params={"H": 3},
    ),
]

METRICS: dict[str, MetricDefinition] = {d.key: d for d in _DEFINITIONS}
assert len(METRICS) == len(_DEFINITIONS), "duplicate metric key"


def resolve_params(
    definition: MetricDefinition, overrides: Mapping[str, object]
) -> dict[str, object]:
    """Returns the metric's defaults with the overrides applied.

    Raises:
        ValueError: If an override names a parameter the metric does not have,
            so a misspelled setting cannot silently fall back to its default.
    """
    unknown = set(overrides) - set(definition.default_params)
    if unknown:
        raise ValueError(f"{definition.key}: unknown parameter(s) {sorted(unknown)}; "
                         f"known: {sorted(definition.default_params)}")
    return {**definition.default_params, **overrides}


def evidence_table(
    definition: MetricDefinition, inputs: Sequence[MetricInput], params: Mapping[str, object]
) -> pd.DataFrame:
    """Builds one metric's evidence table: the metric's rows plus identity columns.

    Every row gets example_id, developer_id, trajectory_id and anchor_index
    (for clustered uncertainty) and follow_up (F, for censoring checks).
    """
    assert len(inputs) > 0, "no inputs"
    rows: list[dict] = []
    for item in inputs:
        identity = {
            "example_id": item.example_id,
            "developer_id": item.developer_id,
            "trajectory_id": item.trajectory_id,
            "anchor_index": item.anchor_index,
            "follow_up": item.follow_up,
        }
        for row in definition.evidence(item, params):
            rows.append({**identity, **row})
    return pd.DataFrame(rows)
