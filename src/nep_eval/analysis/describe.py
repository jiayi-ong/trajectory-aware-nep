"""Descriptive tables: pooled values, statuses, breakdowns and rankings (design 6.7.5).

These tables carry no intervals or tests. Breakdown cells are not clusters, so
a cell's value is a plain pooled value.
"""

import itertools

import pandas as pd
from scipy.stats import kendalltau

from nep_eval.metrics.registry import METRICS


def _pool(table: pd.DataFrame, metric: dict) -> dict:
    """Pools one evidence table with the registry pool of the metric's key."""
    return METRICS[metric["key"]].pool(table, metric["params"])


def _float(value: float | None) -> float:
    """Turns an unavailable value (None) into NaN."""
    return float("nan") if value is None else float(value)


def pooled_table(evidence: dict[str, dict[str, pd.DataFrame]], info: dict[str, dict]) -> pd.DataFrame:
    """Pools every output of every metric for every condition.

    Args:
        evidence: label -> metric name -> evidence table.
        info: metric name -> metric_info entry.

    Returns:
        One row per label, metric and output, with the numerator, denominator,
        number eligible and the reason when unavailable.
    """
    rows = []
    for label, tables in evidence.items():
        for name, table in tables.items():
            for output, pooled in _pool(table, info[name]).items():
                rows.append({
                    "label": label, "metric_name": name, "output": output,
                    "primary": output == info[name]["primary"], "value": _float(pooled.value),
                    "numerator": pooled.numerator, "denominator": pooled.denominator,
                    "n_eligible": pooled.n_eligible, "reason": pooled.reason})
    return pd.DataFrame(rows, columns=["label", "metric_name", "output", "primary", "value",
                                       "numerator", "denominator", "n_eligible", "reason"])


COMMON_SUPPORT_COLUMNS = ["label", "novel", "conventional", "n_support", "value", "numerator",
                          "denominator", "n_eligible", "reason"]


def pooled_common_support(
    evidence: dict[str, dict[str, pd.DataFrame]],
    info: dict[str, dict],
    novel: list[str],
    conventional: list[str],
) -> pd.DataFrame:
    """Pools each conventional metric again on the examples each novel metric scores.

    A novel metric scores fewer examples than a conventional one (it needs a long
    enough follow-up, and some need predicted blocks), so the two values of one
    condition can describe different examples. For one condition, a novel metric
    n and a conventional metric c, the support is the set of examples with at
    least one `ok` row of n; n_support is its size. c's evidence is restricted to
    the support and pooled with c's own registry pool, and the row reports c's
    primary output. n_eligible is the number of rows c pooled within the support.

    Descriptive only (design 6.7.5): no intervals. Part 7's common-support control
    (ranking_flips.md, section 4) is the inferential counterpart. Its support uses
    only validity and follow-up, so it can be larger than this one when n is
    unavailable for another reason, such as no predicted blocks.

    Args:
        evidence: label -> metric name -> evidence table.
        info: metric name -> metric_info entry.
        novel: Novel metric names.
        conventional: Conventional metric names.

    Returns:
        One row per label, novel metric and conventional metric. An unavailable
        value is NaN, with its reason.
    """
    rows = []
    for label, tables in evidence.items():
        for novel_name in novel:
            novel_rows = tables[novel_name]
            support = set(novel_rows.loc[novel_rows["status"] == "ok", "example_id"].astype(str))
            for conventional_name in conventional:
                conventional_rows = tables[conventional_name]
                on_support = conventional_rows[conventional_rows["example_id"].astype(str).isin(support)]
                metric = info[conventional_name]
                pooled = _pool(on_support, metric)[metric["primary"]]
                rows.append({
                    "label": label, "novel": novel_name, "conventional": conventional_name,
                    "n_support": len(support), "value": _float(pooled.value),
                    "numerator": pooled.numerator, "denominator": pooled.denominator,
                    "n_eligible": pooled.n_eligible, "reason": pooled.reason})
    return pd.DataFrame(rows, columns=COMMON_SUPPORT_COLUMNS)


def status_table(evidence: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Counts evidence rows by status (ok, censored, unavailable) per label and metric."""
    rows = []
    for label, tables in evidence.items():
        for name, table in tables.items():
            counts = table["status"].value_counts()
            rows.append({"label": label, "metric_name": name,
                         **{s: int(counts.get(s, 0)) for s in ("ok", "censored", "unavailable")}})
    return pd.DataFrame(rows, columns=["label", "metric_name", "ok", "censored", "unavailable"])


def breakdown_table(
    examples: dict[str, pd.DataFrame],
    evidence: dict[str, dict[str, pd.DataFrame]],
    info: dict[str, dict],
    by: str,
    work_bins: list[float],
) -> pd.DataFrame:
    """Pools each metric's primary output within each cell of `by`.

    Args:
        examples: label -> examples table.
        evidence: label -> metric name -> evidence table.
        info: metric name -> metric_info entry.
        by: An examples column (such as "language" or "context_length"), or
            "work_bin", which cuts work_needed with pd.cut(..., work_bins, right=False).
        work_bins: Bin edges for "work_bin".

    Returns:
        One row per label, cell and metric. Evidence rows join to their cell
        by example_id. The cells are descriptive only: they are not clusters.
    """
    rows = []
    for label, table in examples.items():
        if by == "work_bin":
            cells = pd.cut(table["work_needed"].astype(float), work_bins, right=False)
        else:
            cells = table[by]
        cell_of = pd.Series(cells.astype(object).values, index=table["example_id"].values)
        cell_of = cell_of.dropna().map(str)
        for name, evidence_rows in evidence[label].items():
            row_cells = evidence_rows["example_id"].map(cell_of)
            for cell in sorted(cell_of.unique()):
                pooled = _pool(evidence_rows[row_cells == cell], info[name])[info[name]["primary"]]
                rows.append({"label": label, "by": by, "cell": cell, "metric_name": name,
                             "value": _float(pooled.value), "n_eligible": pooled.n_eligible})
    return pd.DataFrame(rows, columns=["label", "by", "cell", "metric_name", "value", "n_eligible"])


def rank_table(pooled: pd.DataFrame, info: dict[str, dict], metric_names: list[str]) -> pd.DataFrame:
    """Ranks conditions per metric by the primary output; rank 1 is best.

    A "lower" metric ranks the smallest value first. Ties take the average
    rank. An unavailable value, a missing label and a metric with direction
    "descriptive" (no better or worse, design 6.7.7) give NaN.

    Returns:
        A table with one row per label and one column per metric name.
    """
    primary = pooled[pooled["primary"]]
    values = primary.pivot(index="label", columns="metric_name", values="value")
    ranks = pd.DataFrame(index=pooled["label"].drop_duplicates().values, columns=metric_names, dtype=float)
    for name in metric_names:
        direction = info[name]["direction"]
        if direction == "descriptive" or name not in values.columns:
            continue
        ranks[name] = values[name].rank(ascending=(direction == "lower"), method="average")
    return ranks


def kendall_tau_table(ranks: pd.DataFrame) -> pd.DataFrame:
    """Kendall's tau between every two metrics' rankings, over the labels ranked by both.

    The value is NaN when fewer than two labels are ranked by both metrics.
    """
    tau = pd.DataFrame(float("nan"), index=ranks.columns, columns=ranks.columns)
    for a, b in itertools.product(ranks.columns, repeat=2):
        shared = ranks[[a, b]].dropna() if a != b else ranks[a].dropna()
        if len(shared) >= 2:
            tau.loc[a, b] = kendalltau(shared if a == b else shared[a], shared if a == b else shared[b]).statistic
    return tau
