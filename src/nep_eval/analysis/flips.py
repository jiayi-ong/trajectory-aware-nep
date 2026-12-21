"""Ranking flips between a conventional and a novel metric (design 6.7.8).

The method is explained in evaluation/methods/ranking_flips.md. For one pair
of conditions, a conventional metric c and a novel metric n, these helpers
compare the oriented differences Delta_c and Delta_n (point flip, class, flip
support) and give the common-support set E_n used by the population control.
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

Rule = Callable[[Mapping[str, object]], int]


def _one(params: Mapping[str, object]) -> int:
    """The threshold of a metric that never gives a row the status censored."""
    return 1


# Registry key -> min_follow_up rule (ranking_flips.md, section 4, the table).
# Each rule is read off the metric's evidence function, which gives a row the
# status "censored" exactly when the available follow-up F is below the rule.
# Every registry key is listed, so a new metric must declare its rule here.
MIN_FOLLOW_UP_RULES: dict[str, Rule] = {
    # exact_match_evidence: censored when F < h.
    "exact_match": lambda p: int(p["h"]),
    # stable_f1_evidence: censored when F < k.
    "stable_f1": lambda p: int(p["k"]),
    # future_at_w_evidence: censored when F < W + k - 1.
    "future_at_w": lambda p: int(p["W"]) + int(p["k"]) - 1,
    # lead_evidence (shared by lead and lead_lines): ok only when F >= W + k - 1.
    "lead": lambda p: int(p["W"]) + int(p["k"]) - 1,
    "lead_lines": lambda p: int(p["W"]) + int(p["k"]) - 1,
    # durability_evidence, rollback_evidence, exact_within_evidence, burden_evidence:
    # censored when F < H.
    "durability": lambda p: int(p["H"]),
    "rollback_at_h": lambda p: int(p["H"]),
    "exact_within": lambda p: int(p["H"]),
    "line_burden": lambda p: int(p["H"]),
    # survival right-censors inside its ok rows and never gives the status censored.
    "survival": _one,
    # terminal_f1 has no censoring; its reference is the last observed state.
    "terminal_f1": _one,
    # No row of these metrics is ever censored.
    "line_jaccard": _one,
    "edit_f1": _one,
    "location_f1": _one,
    "content_f1": _one,
    "fir": _one,
    "unnecessary_lines": _one,
    "coverage": _one,
    "work_reduction": _one,
    "worsening_rate": _one,
}


def _undefined(delta: float | None) -> bool:
    """True when a difference is undefined: None, or NaN.

    A table column turns None into NaN. A NaN must stay undefined: compared
    with 0 it is neither smaller nor larger, so it would read as "no flip".
    """
    return delta is None or bool(np.isnan(delta))


def point_flip(delta_c: float | None, delta_n: float | None) -> bool | None:
    """Whether the two oriented differences point in opposite directions.

    ranking_flips.md, section 1: a point flip holds if and only if
    Delta_c * Delta_n < 0. It is undefined (None) when either difference is
    undefined (None or NaN) or exactly 0, because there is then no direction
    to compare.
    """
    if _undefined(delta_c) or _undefined(delta_n) or delta_c == 0 or delta_n == 0:
        return None
    return bool(delta_c * delta_n < 0)


def classify_flip(resolved_c: bool, resolved_n: bool, delta_c: float | None,
                  delta_n: float | None) -> str:
    """The flip class of one (pair, c, n) row, from the two Holm-resolved statuses.

    ranking_flips.md, section 2. An unavailable difference counts as not
    resolved, so the caller passes False for it. An undefined difference
    (None or NaN) has no direction, through point_flip.

    Returns:
        "confirmed flip", "agreement", "resolved under c only",
        "resolved under n only" or "neither resolved".
    """
    if resolved_c and resolved_n:
        flip = point_flip(delta_c, delta_n)
        # A resolved difference has a defined estimate. One that is exactly 0
        # fits neither "confirmed flip" nor "agreement", so it stops here.
        assert flip is not None, f"resolved differences {delta_c}, {delta_n} have no direction"
        return "confirmed flip" if flip else "agreement"
    if resolved_c:
        return "resolved under c only"
    if resolved_n:
        return "resolved under n only"
    return "neither resolved"


def flip_support(replicates_c: np.ndarray, replicates_n: np.ndarray) -> float | None:
    """The share of replicates in which Delta*_c and Delta*_n have opposite signs.

    ranking_flips.md, section 3:
    flip support = #{ b in J : Delta*_{c,b} * Delta*_{n,b} < 0 } / |J|,
    where J holds the replicates in which both are defined. A replicate with a
    difference of exactly 0 counts in |J| but not as opposite. Both arrays must
    come from the same weight matrix, so that replicate b means the same draw.

    Returns:
        The share, or None when J is empty.
    """
    assert replicates_c.shape == replicates_n.shape, "replicates of different lengths"
    both = ~np.isnan(replicates_c) & ~np.isnan(replicates_n)
    if not both.any():
        return None
    return float(np.mean(replicates_c[both] * replicates_n[both] < 0))


def min_follow_up(key: str, params: Mapping[str, object]) -> int:
    """The smallest available follow-up at which metric key is not censored.

    ranking_flips.md, section 4, the table: h for exact_match, k for stable_f1,
    W + k - 1 for future_at_w, lead and lead_lines, H for durability,
    rollback_at_h, exact_within and line_burden, and 1 for every other metric.

    Args:
        key: The metric's registry key.
        params: The metric's resolved params (as in metric_info).

    Raises:
        KeyError: If key has no rule in MIN_FOLLOW_UP_RULES.
    """
    if key not in MIN_FOLLOW_UP_RULES:
        raise KeyError(f"no min_follow_up rule for metric key {key!r}; add one to MIN_FOLLOW_UP_RULES")
    return MIN_FOLLOW_UP_RULES[key](params)


def common_support_ids(examples: pd.DataFrame, key: str, params: Mapping[str, object]) -> list[str]:
    """The follow-up eligibility set E_n of metric key: E_n only.

    ranking_flips.md, section 4:
    E_n = { i in S : available_follow_up(i) >= min_follow_up(n) }.
    The available follow-up depends only on the trajectory, so E_n is the same
    in both arms and either arm's examples table gives it.

    This returns E_n alone. The notebook intersects it with the paired
    populations from paired_ids, I_c(A,B) and I_n(A,B), to get the
    common-support population I_c & I_n & E_n, where & is set intersection
    (ranking_flips.md, section 4).

    Args:
        examples: An examples table (example_id, available_follow_up).
        key: The novel metric's registry key.
        params: The novel metric's resolved params.

    Returns:
        The sorted example_ids of E_n.
    """
    assert examples["available_follow_up"].notna().all(), "available_follow_up has nulls"
    eligible = examples[examples["available_follow_up"] >= min_follow_up(key, params)]
    return sorted(eligible["example_id"].astype(str))


def population_driven(delta_c: float | None, delta_c_restricted: float | None,
                      delta_n: float | None) -> bool | None:
    """Whether a point flip comes from which examples are counted, not from the metric.

    ranking_flips.md, section 4: a flip is population-driven when
    point flip of (Delta_c, Delta_n) and
    sign(Delta_c(I_c & I_n & E_n)) = sign(Delta_n), where & is set intersection.

    Args:
        delta_c: Delta_c on I_c.
        delta_c_restricted: Delta_c recomputed on I_c & I_n & E_n.
        delta_n: Delta_n on I_n.

    Returns:
        None when any input is undefined (None or NaN) or the point flip is
        undefined; False when there is no point flip; otherwise whether the
        restricted difference has delta_n's sign. A restricted difference of
        exactly 0 has no sign, so it does not match.
    """
    if _undefined(delta_c) or _undefined(delta_c_restricted) or _undefined(delta_n):
        return None
    flip = point_flip(delta_c, delta_n)
    if flip is None:
        return None
    if not flip:
        return False
    return bool(np.sign(delta_c_restricted) == np.sign(delta_n))
