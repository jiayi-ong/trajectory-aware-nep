"""Eligibility, strata and the stratified sample (design 6.3, steps 5 and 6).

Within stratum h, with N_h eligible groups, the sample size is

    n_h = min(N_h, max(min_per_stratum, round_half_up(coverage_ratio * N_h)))

drawn by simple random sampling without replacement. Each sampled group
records its inclusion probability pi_h = n_h / N_h, so pooled frequencies can
be weighted by 1 / pi to represent the eligible population.
"""
import math

import numpy as np
import pandas as pd

from nep_traj_analysis.config import SamplingConfig

BELOW_MIN = "below_min"


def stratum_label(n_snapshots: int, edges: list[int]) -> str:
    """Returns the half-open stratum of a snapshot count, such as "[4,9)" or "[22,inf)".

    Counts below the first edge are labelled "below_min"; they are never eligible.
    """
    if n_snapshots < edges[0]:
        return BELOW_MIN
    for low, high in zip(edges, edges[1:]):
        if low <= n_snapshots < high:
            return f"[{low},{high})"
    return f"[{edges[-1]},inf)"


def _stratum_order(label: str) -> int:
    """Sorts strata by lower edge; below_min sorts first."""
    return -1 if label == BELOW_MIN else int(label[1:].split(",")[0])


def eligibility(groups: pd.DataFrame, sampling: SamplingConfig) -> pd.DataFrame:
    """Adds `stratum`, `eligible` and `drop_reason` to the group table.

    A group is eligible only if it has at least min_snapshots rows, at most
    max_trajectory_chars characters of summed edit_full_file, and no
    error-severity validation flag. drop_reason lists every failed condition
    in the order too_few_snapshots;too_long;validation_error, and is "" when
    the group is eligible.

    Args:
        groups: One row per group with `n_rows`, `total_chars` and `n_validation_errors`.
        sampling: The sampling config.

    Returns:
        A copy with the three columns added.
    """
    out = groups.copy()
    out["stratum"] = [stratum_label(int(n), sampling.strata_edges) for n in out["n_rows"]]
    reasons = []
    for n_rows, chars, n_errors in zip(out["n_rows"], out["total_chars"], out["n_validation_errors"]):
        failed = []
        if n_rows < sampling.min_snapshots:
            failed.append("too_few_snapshots")
        if chars > sampling.max_trajectory_chars:
            failed.append("too_long")
        if n_errors > 0:
            failed.append("validation_error")
        reasons.append(";".join(failed))
    out["drop_reason"] = reasons
    out["eligible"] = out["drop_reason"] == ""
    return out


def allocate(n_eligible: dict[str, int], coverage_ratio: float, min_per_stratum: int) -> dict[str, int]:
    """Returns the sample size of each stratum.

    Rounding is half up (2.5 -> 3), written out explicitly because Python's
    round() rounds halves to the nearest even number.
    """
    return {
        stratum: min(n, max(min_per_stratum, math.floor(coverage_ratio * n + 0.5)))
        for stratum, n in n_eligible.items()
    }


def draw_sample(groups: pd.DataFrame, sampling: SamplingConfig) -> pd.DataFrame:
    """Draws the stratified sample and records inclusion probabilities.

    One generator, numpy.random.default_rng(sampling_seed), is used for the
    whole draw. Strata are visited in ascending order of lower edge, and the
    group IDs inside a stratum are sorted first, so the sample does not depend
    on the input row order.

    Args:
        groups: The output of eligibility.
        sampling: The sampling config.

    Returns:
        A copy with `sampled` (bool) and `inclusion_prob` (n_h / N_h for
        eligible groups, NaN otherwise).
    """
    out = groups.copy()
    out["sampled"] = False
    out["inclusion_prob"] = np.nan
    eligible = out[out["eligible"]]
    n_eligible = eligible.groupby("stratum").size().to_dict()
    sizes = allocate(n_eligible, sampling.coverage_ratio, sampling.min_per_stratum)
    rng = np.random.default_rng(sampling.sampling_seed)
    for stratum in sorted(sizes, key=_stratum_order):
        in_stratum = out["eligible"] & (out["stratum"] == stratum)
        ids = sorted(out.loc[in_stratum, "group_id"])
        chosen = set(rng.choice(ids, size=sizes[stratum], replace=False)) if sizes[stratum] else set()
        out.loc[in_stratum, "inclusion_prob"] = sizes[stratum] / n_eligible[stratum]
        out.loc[in_stratum & out["group_id"].isin(chosen), "sampled"] = True
    return out
