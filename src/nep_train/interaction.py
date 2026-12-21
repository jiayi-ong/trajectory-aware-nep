"""The main quantity of the training-target experiment, and its edit-volume control.

Both are defined in training/decisions/2026-12-19-twenty-hour-design.md, section 5:

    I = (S_B - S_A) - (F_B - F_A),   averaged over the seeds

S is the trajectory metric (stable F1 at k = 4) and F the end-state metric (edit F1).
The control computes I again after randomly removing predicted edit blocks from the arm
that predicts more, because making fewer edits can produce a positive I by itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from nep_assess.evaluate import run_metric
from nep_assess.stats.bootstrap import percentile_interval
from nep_assess.stats.compare import paired_estimate
from nep_eval.metrics.base import MetricInput, blocks_between
from nep_eval.metrics.registry import METRICS
from nep_train.labels import apply_blocks

Metric = tuple[str, dict]  # a registry key and its parameters, e.g. ("stable_f1", {"k": 4})


@dataclass(frozen=True)
class PairEffect:
    """Arm B minus arm A for one seed, on the two main metrics.

    Attributes:
        trajectory: S_B - S_A.
        end_state: F_B - F_A.
        trajectory_replicates: The bootstrap replicates of S_B - S_A.
        end_state_replicates: The same for F_B - F_A, on the same resampled developers.
    """

    trajectory: float
    end_state: float
    trajectory_replicates: np.ndarray
    end_state_replicates: np.ndarray


@dataclass(frozen=True)
class Effect:
    """A seed-averaged effect with its percentile interval.

    Attributes:
        estimate: The mean over seeds.
        lo: Lower end of the interval.
        hi: Upper end of the interval.
        per_seed: The effect of each seed, in the order given.
        replicates: The seed-averaged bootstrap replicates.
    """

    estimate: float
    lo: float
    hi: float
    per_seed: tuple[float, ...]
    replicates: np.ndarray

    @property
    def claimed(self) -> bool:
        """The claim rule: the interval excludes 0, and every seed has the same sign."""
        same_sign = all(v > 0 for v in self.per_seed) or all(v < 0 for v in self.per_seed)
        return same_sign and (self.lo > 0 or self.hi < 0)


def pair_effect(arm_a: Sequence[MetricInput], arm_b: Sequence[MetricInput], trajectory: Metric,
                end_state: Metric, labels: list[str], weights: np.ndarray) -> PairEffect:
    """Arm B minus arm A on both metrics, for one seed.

    Only examples whose output is valid in both arms are used (paired_tests.md, section 3).
    Every bootstrap replicate uses one row of weights for both arms and both metrics.

    Args:
        arm_a: Arm A's inputs.
        arm_b: Arm B's inputs, for the same examples in the same order.
        trajectory: The trajectory metric S.
        end_state: The end-state metric F.
        labels: The developers that the columns of weights stand for.
        weights: The shared weight matrix, one row per replicate.
    """
    assert [i.example_id for i in arm_a] == [i.example_id for i in arm_b], "the arms cover different examples"
    both = [(a, b) for a, b in zip(arm_a, arm_b) if a.is_valid and b.is_valid]
    values = []
    for key, params in (trajectory, end_state):
        run_a = run_metric(key, [a for a, _ in both], params)
        run_b = run_metric(key, [b for _, b in both], params)
        # The interval is taken later, over seeds, so the confidence level here is unused.
        estimate = paired_estimate(run_b, run_a, METRICS[key].primary, labels, weights, confidence=0.95)
        assert estimate.estimate is not None, f"{key} is undefined for one arm"
        values.append(estimate)
    s, e = values
    return PairEffect(s.estimate, e.estimate, s.replicates, e.replicates)


def seed_average(values: Sequence[float], replicates: Sequence[np.ndarray], confidence: float) -> Effect:
    """Averages one effect over seeds, replicate by replicate, and takes its interval."""
    mean_replicates = np.mean(np.stack(replicates), axis=0)
    lo, hi, _ = percentile_interval(mean_replicates, confidence)
    assert lo is not None and hi is not None, "every replicate is undefined"
    return Effect(float(np.mean(values)), lo, hi, tuple(values), mean_replicates)


def interaction(pairs: Sequence[PairEffect], confidence: float) -> Effect:
    """The seed-averaged interaction I = (S_B - S_A) - (F_B - F_A)."""
    return seed_average([p.trajectory - p.end_state for p in pairs],
                        [p.trajectory_replicates - p.end_state_replicates for p in pairs], confidence)


def count_predicted_blocks(inputs: Sequence[MetricInput]) -> int:
    """The number of edit blocks in the valid predictions."""
    return sum(len(blocks_between(i.current, i.predicted)) for i in inputs if i.is_valid)


def thin_predictions(inputs: Sequence[MetricInput], n_keep: int, rng: np.random.Generator) -> list[MetricInput]:
    """Keeps n_keep predicted edit blocks, drawn uniformly from all examples together.

    A dropped block puts the original lines of the current file back. An invalid
    prediction has no blocks and stays as it is.

    Args:
        inputs: One arm's inputs.
        n_keep: The number of blocks to keep, at most the number predicted.
        rng: The generator of this draw.
    """
    blocks = [list(blocks_between(i.current, i.predicted)) if i.is_valid else [] for i in inputs]
    total = sum(map(len, blocks))
    assert 0 <= n_keep <= total, f"cannot keep {n_keep} of {total} blocks"
    keep = np.zeros(total, dtype=bool)
    keep[rng.choice(total, size=n_keep, replace=False)] = True
    thinned, position = [], 0
    for item, own in zip(inputs, blocks):
        flags = keep[position : position + len(own)].tolist()
        position += len(own)
        thinned.append(replace(item, predicted=apply_blocks(item.current, own, flags)) if own else item)
    return thinned


def equal_volume_pair(arm_a: Sequence[MetricInput], arm_b: Sequence[MetricInput], rng: np.random.Generator
                      ) -> tuple[list[MetricInput], list[MetricInput]]:
    """Thins the arm with more predicted blocks to the other arm's count.

    Only examples valid in both arms are returned, because only they enter the comparison.
    """
    both = [(a, b) for a, b in zip(arm_a, arm_b) if a.is_valid and b.is_valid]
    a, b = [x for x, _ in both], [y for _, y in both]
    n_a, n_b = count_predicted_blocks(a), count_predicted_blocks(b)
    if n_a > n_b:
        return thin_predictions(a, n_b, rng), b
    return a, thin_predictions(b, n_a, rng)
