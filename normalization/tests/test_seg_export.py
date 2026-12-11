"""Unit tests for seg.export on tiny synthetic inputs. Expected values are worked out by hand in comments.

Writes only under normalization/out/test/seg_export (gitignored). Needs only pandas, numpy and pyarrow, so it
also runs in the repo's root environment: uv run pytest normalization/tests/test_seg_export.py
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
# `seg` lives in normalization/, which is not on sys.path when pytest runs from the repo root.
sys.path.insert(0, str(ROOT))
from seg.export import main, plan_pieces, split_of  # noqa: E402

OUT = ROOT / "out" / "test" / "seg_export"
ID = "outcome_completion_id"


def piece_args(gap_hours: float | None) -> argparse.Namespace:
    """The exporter's default thresholds: merge within 10 s at char_sim >= 0.98, runs of at most 60 s."""
    return argparse.Namespace(gap_hours=gap_hours, cut_at="gaps", merge_max_gap_s=10.0, merge_min_sim=0.98,
                              merge_max_span_s=60.0)


def one_trajectory(seconds: list[float], sims: list[float]) -> pd.DataFrame:
    """One trajectory's rows as plan_pieces sees them: timestamps, char_sim to the previous row, no rule cuts."""
    return pd.DataFrame({"edit_ts": pd.Timestamp("2026-01-01") + pd.to_timedelta(seconds, unit="s"),
                         "char_sim": sims, "rule_boundary": False})


def test_gap_cut_is_strictly_greater_than_gap_hours():
    # Gaps: row 1 is exactly 2 h after row 0 (no cut), row 2 is 2 h + 1 s after row 1 (cut).
    # Similarity 0 means nothing merges, so the pieces are rows [0, 1] and [2].
    pieces = plan_pieces(one_trajectory([0, 7200, 14401], [np.nan, 0.0, 0.0]), piece_args(gap_hours=2.0))
    assert [p["rows"] for p in pieces] == [[0, 1], [2]]
    assert [p["cut_reason"] for p in pieces] == ["start", "gap"]
    assert [p["n_raw"] for p in pieces] == [2, 1]


def test_merge_keeps_last_snapshot_and_uses_inclusive_thresholds():
    # Row 1 starts a run (100 s after row 0). Row 2 merges (5 s, sim 0.99). Row 3 merges at both boundaries
    # (exactly 10 s, sim exactly 0.98); the run is rows 1-3 and row 3, its last snapshot, stands for it.
    # Row 4 is 85 s later (new step). Row 5 is 5 s later but sim 0.97 < 0.98 (new step).
    g = one_trajectory([0, 100, 105, 115, 200, 205], [np.nan, 0.0, 0.99, 0.98, 0.0, 0.97])
    (piece,) = plan_pieces(g, piece_args(gap_hours=None))
    assert piece["rows"] == [0, 3, 4, 5]
    assert piece["merged"] == [1, 3, 1, 1]


def test_merge_run_span_is_capped_at_60_seconds():
    # Ten identical snapshots 8 s apart (0, 8, ..., 72). The run started at 0 s absorbs rows up to 56 s
    # (span 56 <= 60); row 8 at 64 s would make the span 64 > 60, so it starts a new run, which absorbs row 9.
    g = one_trajectory([8 * i for i in range(10)], [np.nan] + [1.0] * 9)
    (piece,) = plan_pieces(g, piece_args(gap_hours=None))
    assert piece["rows"] == [7, 9]
    assert piece["merged"] == [8, 2]


def test_split_of_is_deterministic_and_follows_the_ratios():
    assert split_of("dev-a", "seed", (0.7, 0.15, 0.15)) == split_of("dev-a", "seed", (0.7, 0.15, 0.15))
    # The hash value lies in [0, 1), so a ratio of 1 for one split sends every developer there.
    for user in ("dev-a", "dev-b", "dev-c"):
        assert split_of(user, "seed", (1.0, 0.0, 0.0)) == "train"
        assert split_of(user, "seed", (0.0, 1.0, 0.0)) == "validation"
        assert split_of(user, "seed", (0.0, 0.0, 1.0)) == "test"


# End to end. Four trajectories, all snapshots 60 s apart (never merged) unless a gap is stated:
#   t1: developer A, 5 snapshots           -> one piece of 5 steps, kept
#   t2: developer B, 3 snapshots           -> one piece of 3 steps, dropped (< 4)
#   t3: developer C, 4 snapshots, studied  -> one piece of 4 steps, kept, C forced to train
#   t4: developer A, 3 + (3 h gap) + 3     -> two pieces of 3 steps, both dropped
# Ratios 0,0,1 hash every developer to test, so: train = {C}; test = {A, B}, but only A has a kept piece.
TRAJECTORIES = {"t1": ("A", [60 * i for i in range(5)]),
                "t2": ("B", [60 * i for i in range(3)]),
                "t3": ("C", [60 * i for i in range(4)]),
                "t4": ("A", [0, 60, 120, 120 + 3 * 3600, 180 + 3 * 3600, 240 + 3 * 3600])}


def write_inputs(folder: Path) -> list[str]:
    """Writes the snapshots, features, segments and studied files, and returns the shared CLI arguments."""
    folder.mkdir(parents=True)
    snaps, feats, segs = [], [], []
    for tid, (user, seconds) in TRAJECTORIES.items():
        for idx, s in enumerate(seconds):
            snaps.append({ID: tid, "idx": idx, "edit_ts": pd.Timestamp("2026-01-01") + pd.Timedelta(seconds=s),
                          "edit_full_file": f"x = {idx}\n", "user_id": user, "edit_completion_id": f"{tid}-{idx}",
                          "is_empty": False})
            if idx > 0:
                feats.append({ID: tid, "to_idx": idx, "char_sim": 0.0})
        segs.append({ID: tid, "segment_no": 0, "start_idx": 0, "end_idx": len(seconds) - 1})
    pd.DataFrame(snaps).to_parquet(folder / "snapshots.parquet", index=False)
    pd.DataFrame(feats).to_parquet(folder / "features.parquet", index=False)
    pd.DataFrame(segs).to_parquet(folder / "segments.parquet", index=False)
    (folder / "studied.txt").write_text("t3\n", encoding="utf-8")
    return ["--snapshots", str(folder / "snapshots.parquet"), "--features", str(folder / "features.parquet"),
            "--segments", str(folder / "segments.parquet"), "--split-ratios", "0,0,1",
            "--studied", str(folder / "studied.txt")]


@pytest.fixture(scope="module")
def export() -> Path:
    shutil.rmtree(OUT, ignore_errors=True)
    args = write_inputs(OUT / "inputs")
    main(args + ["--out", str(OUT / "export"), "--detector-version", "abc1234"])
    return OUT / "export"


def test_report_counts_only_developers_with_an_exported_piece(export: Path):
    report = json.loads((export / "export_report.json").read_text(encoding="utf-8"))
    splits = report["splits"]
    assert splits["train"] == dict(developers=1, developers_assigned=1, pieces=1, steps=4, anchors=3,
                                   source_trajectories=1)
    # B is hashed to test but all of B's snapshots are in a dropped piece.
    assert splits["test"] == dict(developers=1, developers_assigned=2, pieces=1, steps=5, anchors=4,
                                  source_trajectories=1)
    assert splits["validation"] == dict(developers=0, developers_assigned=0, pieces=0, steps=0, anchors=0,
                                        source_trajectories=0)
    # Dropped: t2's piece (3 snapshots) and t4's two pieces (3 each).
    assert report["dropped"] == dict(pieces_below_min_steps=3, snapshots_in_dropped_pieces=9)
    assert report["cuts"] == {"start": 4, "gap": 1}
    assert report["studied"] == dict(trajectories=1, found=1, developers_forced_to_train=1)


def test_jsonl_holds_the_kept_pieces_with_their_splits(export: Path):
    records = [json.loads(line) for line in (export / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["trajectory_id"], r["developer_id"], r["split"], len(r["steps"])) for r in records] == [
        ("t1:p0", "A", "test", 5), ("t3:p0", "C", "train", 4)]


def test_detector_version_is_the_stated_one_not_git_head(export: Path):
    records = [json.loads(line) for line in (export / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["metadata"]["detector"] for r in records} == {"rules-offline@abc1234"}
    assert 'detector: "rules-offline@abc1234"' in (export / "manifest.yaml").read_text(encoding="utf-8").splitlines()


def test_segments_without_detector_version_is_refused(export: Path):
    # argparse exits with status 2 before anything is written.
    args = write_inputs(OUT / "inputs_no_version")
    with pytest.raises(SystemExit) as raised:
        main(args + ["--out", str(OUT / "export_no_version")])
    assert raised.value.code == 2
    assert not (OUT / "export_no_version").exists()
