"""The interaction of the training-target experiment and its edit-volume control."""

import numpy as np
import pytest

from nep_eval.metrics.base import MetricInput
from nep_train.interaction import (
    count_predicted_blocks,
    equal_volume_pair,
    interaction,
    pair_effect,
    seed_average,
    thin_predictions,
)

STABLE, EDIT = ("stable_f1", {"k": 2}), ("edit_f1", {})
CURRENT = "a\nb\nc\nd\n"
NEXT = "a\nX\nb\nc\nY\nd\n"  # inserts X and Y
LATER = "a\nb\nc\nY\nd\n"  # X is undone, Y lasts


def item(developer: str, predicted: str | None) -> MetricInput:
    return MetricInput(example_id=f"{developer}:0", developer_id=developer, trajectory_id=developer,
                       anchor_index=0, current=CURRENT, predicted=predicted, futures=(NEXT, LATER, LATER))


def arms(n: int = 4) -> tuple[list[MetricInput], list[MetricInput]]:
    """Arm A predicts both inserts; arm B only the one that lasts."""
    names = [f"d{i}" for i in range(n)]
    return [item(d, NEXT) for d in names], [item(d, LATER) for d in names]


def weights(n: int = 4) -> np.ndarray:
    return np.random.default_rng(0).multinomial(n, [1 / n] * n, size=50)


def test_pair_effect_by_hand() -> None:
    a, b = arms()
    effect = pair_effect(a, b, STABLE, EDIT, ["d0", "d1", "d2", "d3"], weights())
    # Per example, stable F1: A matches 1 of 2 predicted and 1 stable block, 2*1/(2+1); B 2*1/(1+1).
    assert effect.trajectory == pytest.approx(1 - 2 / 3)
    # Edit F1: A is perfect; B matches 1 of 1 predicted and 2 reference blocks, 2*1/(1+2).
    assert effect.end_state == pytest.approx(2 / 3 - 1)
    # The developers are identical, so every replicate equals the estimate.
    assert np.allclose(effect.trajectory_replicates, 1 / 3)
    result = interaction([effect, effect, effect], confidence=0.975)
    assert result.estimate == pytest.approx(2 / 3) and result.lo == pytest.approx(2 / 3)
    assert result.claimed


def test_pair_effect_uses_only_examples_valid_in_both_arms() -> None:
    a, b = arms()
    b[0] = item("d0", None)
    labels = ["d0", "d1", "d2", "d3"]
    with_invalid = pair_effect(a, b, STABLE, EDIT, labels, np.ones((2, 4), dtype=int))
    without = pair_effect(a[1:], b[1:], STABLE, EDIT, labels, np.ones((2, 4), dtype=int))
    assert (with_invalid.trajectory, with_invalid.end_state) == (without.trajectory, without.end_state)


def test_arms_must_cover_the_same_examples() -> None:
    a, b = arms()
    with pytest.raises(AssertionError, match="different examples"):
        pair_effect(a, b[::-1], STABLE, EDIT, ["d0", "d1", "d2", "d3"], weights())


def test_claim_needs_the_interval_and_every_seed() -> None:
    tight = [np.array([0.1, 0.2, 0.3])] * 3
    assert seed_average([0.1, 0.2, 0.3], tight, 0.975).claimed
    assert not seed_average([-0.1, 0.3, 0.4], tight, 0.975).claimed  # one seed has the other sign
    wide = [np.array([-0.1, 0.2, 0.5])] * 3
    assert not seed_average([0.1, 0.2, 0.3], wide, 0.975).claimed  # the interval includes 0


def test_thinning_keeps_the_requested_number_of_blocks() -> None:
    a, _ = arms()
    a.append(item("d4", None))
    thinned = thin_predictions(a, 3, np.random.default_rng(1))
    assert count_predicted_blocks(a) == 8 and count_predicted_blocks(thinned) == 3
    assert {t.predicted for t in thinned[:4]} <= {CURRENT, NEXT, LATER, "a\nX\nb\nc\nd\n"}
    assert thinned[4].predicted is None
    again = thin_predictions(a, 3, np.random.default_rng(1))
    assert [t.predicted for t in again] == [t.predicted for t in thinned]


def test_equal_volume_thins_the_arm_with_more_blocks() -> None:
    a, b = arms()
    thin_a, same_b = equal_volume_pair(a, b, np.random.default_rng(0))
    assert count_predicted_blocks(thin_a) == count_predicted_blocks(b) == 4 and same_b == b
    same_a, thin_b = equal_volume_pair(b, a, np.random.default_rng(0))
    assert same_a == b and count_predicted_blocks(thin_b) == 4
