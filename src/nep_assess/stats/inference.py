"""Inference helpers: verdict rules, equivalence, multiplicity, proportions and design.

Every rule here is written down before the notebooks run (the plan's
"declared before results" rule); the notebooks only apply them.
"""

from collections.abc import Sequence

import numpy as np
from scipy.stats import norm


def bootstrap_p(replicates: np.ndarray) -> float:
    """Two-sided bootstrap p-value of "no difference": 2 * min(P(d* <= 0), P(d* >= 0))."""
    defined = replicates[~np.isnan(replicates)]
    assert len(defined) > 0, "no defined replicates"
    return float(min(1.0, 2 * min(np.mean(defined <= 0), np.mean(defined >= 0))))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def equivalent(lo: float | None, hi: float | None, margin: float) -> bool:
    """TOST at level alpha: the (1 - 2 alpha) interval lies inside (-margin, margin)."""
    return lo is not None and hi is not None and -margin < lo and hi < margin


def sign_verdict(expected: str, lo: float | None, hi: float | None, margin: float) -> str:
    """Verdict of a declared sign for a difference A - B from its interval.

    "+" / "-": pass when the interval excludes 0 in the expected direction,
    fail when it excludes 0 in the opposite direction, else warn (inconclusive).
    "0": pass when the interval is inside (-margin, margin), fail when it
    excludes 0, else warn. "?" and "n/a": info (no hypothesis).
    """
    if expected in ("?", "n/a"):
        return "info"
    if lo is None or hi is None:
        return "warn"
    if expected == "0":
        if equivalent(lo, hi, margin):
            return "pass"
        return "fail" if (lo > 0 or hi < 0) else "warn"
    above, below = lo > 0, hi < 0
    if expected == "+":
        return "pass" if above else "fail" if below else "warn"
    assert expected == "-", f"unknown expected sign {expected!r}"
    return "pass" if below else "fail" if above else "warn"


def wilson_interval(successes: int, n: int, confidence: float = 0.95
                    ) -> tuple[float | None, float | None]:
    """Wilson score interval of a binomial proportion."""
    if n == 0:
        return None, None
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def mc_se(p: float, n_replicates: int) -> float:
    """Monte Carlo standard error of a proportion estimated from n_replicates runs."""
    return float(np.sqrt(p * (1 - p) / n_replicates))


def design_effect(var_cluster: float, var_iid: float) -> float:
    """DEFF = variance under the cluster bootstrap / variance under the example bootstrap."""
    return var_cluster / var_iid


def kish_icc(deff: float, mean_cluster_size: float) -> float:
    """The ICC implied by DEFF = 1 + (m - 1) * ICC (Kish), m the mean cluster size."""
    return (deff - 1) / (mean_cluster_size - 1)


def mde(se: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable difference of a two-sided z-test: (z_{1-a/2} + z_power) * SE."""
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)


def power_normal(delta: float, se: float, alpha: float = 0.05) -> float:
    """Power of a two-sided z-test for a true difference delta with standard error se."""
    z = norm.ppf(1 - alpha / 2)
    shift = abs(delta) / se
    return float(norm.cdf(shift - z) + norm.cdf(-shift - z))


def jackknife_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Leave-one-cluster-out values of a ratio of sums (NaN when undefined)."""
    num = numerator.sum() - numerator
    den = denominator.sum() - denominator
    out = np.full(len(numerator), np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out
