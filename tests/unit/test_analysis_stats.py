"""Tests for the analysis statistics: pooled specs, cluster bootstrap, paired comparisons."""

import pandas as pd
import pytest

from nep_eval.analysis.bootstrap import cluster_bootstrap, draw_resamples, paired_bootstrap
from nep_eval.analysis.pairing import assert_same_schedule, exact_context_ids, paired_frames
from nep_eval.analysis.specs import MetricSpec, metric_specs, population_counts
from nep_eval.metrics.edit_f1 import pooled_edit
from nep_eval.metrics.intervention import pooled_fir

EDIT = MetricSpec("edit", pooled_edit, "valid")
FIR = MetricSpec("fir", pooled_fir, "valid")


def edit_frame(rows: list[tuple[str, int, int, int]]) -> pd.DataFrame:
    """Builds a valid-only frame from (developer_id, M, P, R) rows."""
    return pd.DataFrame(
        {
            "example_id": [f"e{i}" for i in range(len(rows))],
            "developer_id": [r[0] for r in rows],
            "is_valid": [True] * len(rows),
            "match_credit": [float(r[1]) for r in rows],
            "n_pred_blocks": [r[2] for r in rows],
            "n_ref_blocks": [r[3] for r in rows],
        }
    )


def test_bootstrap_explicit_resamples() -> None:
    """Hand resamples give replicate F1 values 2/3 and 2/3; the estimate is 4/7."""
    df = edit_frame([("d1", 1, 1, 1), ("d2", 0, 1, 1), ("d3", 1, 2, 1)])
    out = cluster_bootstrap(
        df, "developer_id", EDIT, [["d1", "d1", "d2"], ["d3", "d3", "d3"]], 0.95, 0.01
    )
    f1 = out["edit_f1"]
    assert f1.estimate == pytest.approx(4 / 7)
    assert f1.lower == pytest.approx(2 / 3)
    assert f1.upper == pytest.approx(2 / 3)
    assert (f1.n_replicates, f1.n_undefined, f1.status, f1.reason) == (2, 0, "ok", None)
    assert set(out) == {"edit_precision", "edit_recall", "edit_f1"}


def test_cluster_rows_move_together() -> None:
    """A resample of d1 holds both of its rows: F1 = 2*1/(2+2) = 0.5."""
    df = edit_frame([("d1", 1, 1, 1), ("d1", 0, 1, 1), ("d2", 1, 1, 1)])
    out = cluster_bootstrap(df, "developer_id", EDIT, [["d1"]], 0.95, 0.01)
    assert out["edit_f1"].lower == pytest.approx(0.5)
    assert out["edit_f1"].upper == pytest.approx(0.5)


def test_undefined_replicates_dropped_and_counted() -> None:
    """Only d2 has a no-edit target, so replicates without d2 have no FIR."""
    df = edit_frame([("d1", 1, 1, 1), ("d2", 0, 1, 0), ("d3", 1, 1, 1)])
    one_bad = [["d1", "d1", "d3"]] + 99 * [["d2", "d2", "d2"]]
    fir = cluster_bootstrap(df, "developer_id", FIR, one_bad, 0.95, 0.01)["fir"]
    assert (fir.n_replicates, fir.n_undefined, fir.status) == (100, 1, "ok")
    assert (fir.estimate, fir.lower, fir.upper) == (1.0, 1.0, 1.0)

    two_bad = 2 * [["d1", "d1", "d3"]] + 98 * [["d2", "d2", "d2"]]
    fir = cluster_bootstrap(df, "developer_id", FIR, two_bad, 0.95, 0.01)["fir"]
    assert (fir.n_undefined, fir.status, fir.lower, fir.upper) == (2, "unavailable", None, None)
    assert fir.reason == "undefined replicate share 0.020 exceeds 0.01"


def test_null_cluster_raises() -> None:
    """A null cluster label raises and asks for another unit."""
    df = edit_frame([("d1", 1, 1, 1), ("d2", 0, 1, 1)])
    df["trajectory_id"] = pd.array(["t1", None], dtype="string")
    with pytest.raises(ValueError, match="choose another"):
        cluster_bootstrap(df, "trajectory_id", EDIT, [["t1"]], 0.95, 0.01)


def test_unknown_resample_label_raises() -> None:
    """A resample label that is not a cluster of the frame raises."""
    df = edit_frame([("d1", 1, 1, 1)])
    with pytest.raises(ValueError, match="d9"):
        cluster_bootstrap(df, "developer_id", EDIT, [["d9"]], 0.95, 0.01)


def test_paired_valid_population() -> None:
    """An ID invalid in arm b leaves both arms for "valid" but stays for "scheduled"."""
    a = edit_frame([("d1", 1, 1, 1), ("d2", 1, 1, 1), ("d3", 1, 1, 1)])
    b = edit_frame([("d1", 1, 1, 1), ("d2", 1, 1, 1), ("d3", 1, 1, 1)])
    b["is_valid"] = [True, False, True]
    va, vb = paired_frames(a, b, "valid")
    assert list(va["example_id"]) == ["e0", "e2"]
    assert list(vb["example_id"]) == ["e0", "e2"]
    sa, sb = paired_frames(a, b, "scheduled")
    assert list(sa["example_id"]) == ["e0", "e1", "e2"]
    assert list(sb["example_id"]) == ["e0", "e1", "e2"]


def test_paired_bootstrap_difference() -> None:
    """a has F1 1, b has F1 0.5; replicate differences are 1 and 0."""
    a = edit_frame([("d1", 1, 1, 1), ("d2", 1, 1, 1)])
    b = edit_frame([("d1", 0, 1, 1), ("d2", 1, 1, 1)])
    out = paired_bootstrap(a, b, "developer_id", EDIT, [["d1", "d1"], ["d2", "d2"]], 0.95, 0.01)
    f1 = out["edit_f1"]
    assert f1.estimate == pytest.approx(0.5)
    # Linear quantiles of [0, 1] at 0.025 and 0.975.
    assert f1.lower == pytest.approx(0.025)
    assert f1.upper == pytest.approx(0.975)


def test_schedule_mismatch_raises() -> None:
    """Different example_id sets raise and name the differing IDs."""
    a = edit_frame([("d1", 1, 1, 1), ("d2", 1, 1, 1)])
    b = a.copy()
    b["example_id"] = ["e0", "x9"]
    with pytest.raises(ValueError, match="e1.*x9"):
        assert_same_schedule(a, b)


def test_exact_context_ids() -> None:
    """Only IDs whose used context equals the cap in both arms are kept."""
    ids = ["e1", "e2", "e3", "e4"]
    a = pd.DataFrame(
        {
            "example_id": ids,
            "requested_context_cap": pd.array([3, 3, 3, 3], dtype="Int64"),
            "context_length_used": pd.array([3, 2, 3, 3], dtype="Int64"),
        }
    )
    b = pd.DataFrame(
        {
            "example_id": ids,
            "requested_context_cap": pd.array([5, 5, 5, 5], dtype="Int64"),
            "context_length_used": pd.array([5, 5, 4, None], dtype="Int64"),
        }
    )
    assert exact_context_ids(a, b) == {"e1"}


def test_draw_resamples_deterministic() -> None:
    """The same seed gives the same lists, drawn from the unique labels."""
    first = draw_resamples(["d2", "d1", "d3", "d1"], 5, seed=7)
    second = draw_resamples(["d2", "d1", "d3", "d1"], 5, seed=7)
    assert first == second
    assert len(first) == 5
    assert all(len(r) == 3 and set(r) <= {"d1", "d2", "d3"} for r in first)


def test_metric_specs_populations() -> None:
    """EM uses the scheduled population, valid-only EM and all others the valid one."""
    specs = metric_specs([1, 2])
    assert [(s.key, s.population) for s in specs] == [
        ("em_h1", "scheduled"), ("em_h1_valid_only", "valid"),
        ("em_h2", "scheduled"), ("em_h2_valid_only", "valid"), ("jaccard", "valid"),
        ("edit", "valid"), ("stable_h2", "valid"), ("fir", "valid"), ("work", "valid"),
    ]
    df = pd.DataFrame({"is_valid": [True, False], "em_h2": [1, 0], "em_h2_status": ["ok", "ok"]})
    assert list(specs[2].fn(df)) == ["em_h2"]
    assert specs[2].fn(df)["em_h2"].value == 0.5
    assert list(specs[3].fn(df)) == ["em_h2_valid_only"]
    assert specs[3].fn(df)["em_h2_valid_only"].value == 1.0


def test_paired_valid_only_em_uses_common_valid_ids() -> None:
    """e1 is invalid in b, so both arms use {e0, e2}: a = 1/2, b = 2/2, a - b = -0.5.

    Using each arm's own valid set would give a = 2/3 and b = 1, so a - b = -1/3.
    """
    base = {
        "example_id": ["e0", "e1", "e2"],
        "developer_id": ["d1", "d2", "d3"],
        "em_h1_status": ["ok", "ok", "ok"],
    }
    a = pd.DataFrame({**base, "is_valid": [True, True, True], "em_h1": [1, 1, 0]})
    b = pd.DataFrame({**base, "is_valid": [True, False, True], "em_h1": [1, 0, 1]})
    spec = next(s for s in metric_specs([1]) if s.key == "em_h1_valid_only")
    out = paired_bootstrap(a, b, "developer_id", spec, [["d1", "d2", "d3"]], 0.95, 0.01)
    assert set(out) == {"em_h1_valid_only"}
    interval = out["em_h1_valid_only"]
    assert interval.estimate == pytest.approx(-0.5)
    assert interval.lower == pytest.approx(-0.5)
    assert interval.upper == pytest.approx(-0.5)


def test_population_counts() -> None:
    """Counts come from generation_status, parse_status and is_valid."""
    df = pd.DataFrame(
        {
            "generation_status": ["completed", "completed", "failed", "skipped", "missing"],
            "parse_status": ["valid", "invalid", "no_prediction", "no_prediction", "no_prediction"],
            "is_valid": [True, False, False, False, False],
        }
    )
    assert population_counts(df) == {
        "scheduled": 5, "completed": 2, "baseline": 0, "valid": 1, "invalid": 1,
        "failed": 1, "skipped": 1, "missing": 1, "coverage": 0.2,
    }
    assert population_counts(df.iloc[:0])["coverage"] is None


def test_paired_cluster_without_eligible_rows_adds_no_rows() -> None:
    """d2 is invalid in arm b, so drawing only d2 is an undefined replicate, not an error."""
    a = edit_frame([("d1", 1, 1, 1), ("d2", 1, 1, 1)])
    b = edit_frame([("d1", 0, 1, 1), ("d2", 1, 1, 1)])
    b["is_valid"] = [True, False]
    out = paired_bootstrap(a, b, "developer_id", EDIT, [["d2", "d2"], ["d1", "d2"]], 0.95, 0.5)
    f1 = out["edit_f1"]
    assert (f1.estimate, f1.n_undefined, f1.status) == (1.0, 1, "ok")
    assert (f1.lower, f1.upper) == (1.0, 1.0)
