"""Hand-checkable cases for metric 6 under the proposed retention_v1 rule."""

import pandas as pd
import pytest

from nep_eval.metrics.stable_f1 import pooled_stable, retained_blocks, stable_evidence


def test_insert_survives_unrelated_later_edit() -> None:
    """A later edit after the site does not remove the original insertion."""
    current = "a\nb\n"
    target = "a\nX\nb\n"
    later = "a\nX\nb\nextra\n"
    assert len(retained_blocks(current, target, [later])) == 1
    assert stable_evidence(current, target, target, [later]) == (1, 1.0)


def test_reversion_and_same_text_elsewhere_do_not_count() -> None:
    """An edit that disappears at its source site is transient."""
    current = "a\nb\nc\n"
    target = "a\nX\nb\nc\n"
    assert stable_evidence(current, target, target, [current]) == (0, 0.0)
    assert stable_evidence(current, target, target, ["a\nb\nc\nX\n"]) == (0, 0.0)


def test_replacement_and_deletion_need_same_current_anchored_block() -> None:
    """The old-side operation and the new payload must remain identical."""
    current = "a\nold\nb\n"
    replacement = "a\nnew\nb\n"
    deletion = "a\nb\n"
    assert stable_evidence(current, replacement, replacement,
                           ["a\nnew\nb\nextra\n"]) == (1, 1.0)
    assert stable_evidence(current, replacement, replacement,
                           ["a\nnewer\nb\n"]) == (0, 0.0)
    assert stable_evidence(current, deletion, deletion,
                           ["a\nb\nextra\n"]) == (1, 1.0)
    assert stable_evidence(current, deletion, deletion, [current]) == (0, 0.0)


def test_every_checkpoint_must_retain_block() -> None:
    """A block that disappears and later returns is not continuously retained."""
    current = "a\nb\n"
    target = "a\nX\nb\n"
    assert stable_evidence(current, target, target, [current, target]) == (0, 0.0)


def test_no_edit_has_no_positive_credit() -> None:
    """No-change against a no-edit target does not get perfect edit F1."""
    assert stable_evidence("a\n", "a\n", "a\n", ["a\n"]) == (0, 0.0)


def test_pool_uses_counts_and_excludes_censored_and_invalid() -> None:
    """Two eligible rows pool M=1, P=4, R=1; other rows affect coverage only."""
    rows = pd.DataFrame({
        "is_valid": [True, True, True, False],
        "stable_h2_status": ["ok", "ok", "censored", "no_prediction"],
        "n_pred_blocks": [1, 3, 1, None],
        "n_ref_stable_h2": [1, 0, None, None],
        "match_credit_stable_h2": [1.0, 0.0, None, None],
    })
    result = pooled_stable(rows)
    assert result["stable_precision_h2"].value == pytest.approx(1 / 4)
    assert result["stable_recall_h2"].value == 1
    assert result["stable_f1_h2"].value == pytest.approx(2 / 5)
    assert result["stable_f1_h2"].n_eligible == 2
    assert result["stable_f1_h2"].denominator == 5


def test_empty_stable_denominator_is_unavailable() -> None:
    """P=R=0 is undefined even though the prediction is valid."""
    row = pd.DataFrame({"is_valid": [True], "stable_h2_status": ["ok"],
                        "n_pred_blocks": [0], "n_ref_stable_h2": [0],
                        "match_credit_stable_h2": [0.0]})
    assert pooled_stable(row)["stable_f1_h2"].value is None
