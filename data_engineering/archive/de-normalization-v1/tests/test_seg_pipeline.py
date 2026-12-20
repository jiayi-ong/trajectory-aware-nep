"""End-to-end checks on the synthetic set. Run: python -m pytest tests/ -q  (or python tests/test_seg_pipeline.py)"""
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

# The repo's root environment (uv sync) does not install normalization/requirements.txt yet, so the
# team's CI run from the repo root reports these tests as skipped instead of failing on imports.
# To run them: cd normalization && pip install -r requirements.txt && python -m pytest tests/ -q
for _module in ("ruptures", "openpyxl", "tabulate"):
    pytest.importorskip(_module)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "test" / "seg_pipeline"
KNOWN_IDS = "tests/data/known_ids.txt"  # written by make_synthetic.py; made-up IDs only


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True)


def run_expecting_refusal(*args) -> str:
    """Run a step that should stop before writing anything; return its error message."""
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0, f"expected a refusal from {args}"
    return r.stderr


def setup_module(_=None):
    # Every step refuses to overwrite its outputs, so start from an empty test folder.
    # OUT holds only synthetic test outputs.
    shutil.rmtree(OUT, ignore_errors=True)
    run("tests/make_synthetic.py")
    run("-m", "seg.features", "--input", "tests/data/synthetic.parquet", "--out", str(OUT), "--workers", "1")
    run("-m", "seg.detect", "--features", str(OUT), "--out", str(OUT))
    run("-m", "seg.sample", "--features", str(OUT), "--out", str(OUT / "labeling"), "--target", "60",
        "--known-ids", KNOWN_IDS)


def feats():
    return pd.read_parquet(OUT / "transition_features.parquet").set_index(["outcome_completion_id", "to_idx"])


def test_duplicate_event_dropped_and_order_kept():
    s = pd.read_parquet(OUT / "snapshots.parquet")
    assert not s.duplicated(["outcome_completion_id", "edit_completion_id"]).any()
    assert (s.groupby("outcome_completion_id").edit_ts.apply(lambda x: x.is_monotonic_increasing)).all()


def test_reversion_flagged():
    f = feats()
    assert f.loc[("revert-py", 5), "reversion"] and f.loc[("revert-py", 5), "best_earlier_idx"] == 2


def test_empty_snapshot_uses_last_nonempty_reference():
    f = feats()
    assert f.loc[("empty-py", 2), "empty_cur"]
    assert f.loc[("empty-py", 3), "ref_idx"] == 1


def test_refactor_not_a_boundary_and_switch_is():
    p = pd.read_parquet(OUT / "transition_predictions.parquet").set_index(["outcome_completion_id", "to_idx"])
    assert not p.loc[("refactor-py", 2), "boundary"]
    assert p.loc[("switch-py", 4), "boundary"] and p.loc[("switch-py", 4), "online_safe"]


def test_detector_settings_saved_next_to_outputs():
    import json

    from seg.files import file_sha256
    prov = json.loads((OUT / "detect_params.json").read_text(encoding="utf-8"))
    assert prov["detector"] == "rules-online"  # setup_module runs the default mode
    assert prov["params"]["theta"] == 0.5 and prov["params"]["gap_hours"] == 2.0
    assert prov["detect_py_sha256"] == file_sha256(ROOT / "seg" / "detect.py")
    assert prov["inputs_sha256"]["transition_features.parquet"] == file_sha256(OUT / "transition_features.parquet")
    for name in ("transition_predictions.parquet", "segments.parquet"):
        assert prov["outputs_sha256"][name] == file_sha256(OUT / name)


def test_known_ids_in_sample_and_sheets_written():
    t = pd.read_csv(OUT / "labeling" / "sample_trajectories.csv")
    assert {"known-1", "known-2"} <= set(t.outcome_completion_id)
    for n in ("label_sheet_A.xlsx", "label_sheet_B.xlsx", "review.html"):
        assert (OUT / "labeling" / n).exists()


def test_reruns_refuse_to_overwrite():
    # Label sheets and merged labels can hold review work, so a rerun must stop and leave them as they were.
    sheet = OUT / "labeling" / "label_sheet_A.xlsx"
    before = sheet.read_bytes()
    err = run_expecting_refusal("-m", "seg.sample", "--features", str(OUT), "--out", str(OUT / "labeling"),
                                "--target", "60", "--known-ids", KNOWN_IDS)
    assert "refusing to overwrite" in err and sheet.read_bytes() == before

    merged = OUT / "labeling" / "merged_labels.xlsx"
    merged.write_bytes(b"stand-in for a merge whose disputes were already resolved")
    err = run_expecting_refusal("-m", "seg.evaluate", "merge", "--a", str(sheet),
                                "--b", str(OUT / "labeling" / "label_sheet_B.xlsx"), "--out", str(merged))
    assert "refusing to overwrite" in err
    assert merged.read_bytes() == b"stand-in for a merge whose disputes were already resolved"

    err = run_expecting_refusal("-m", "seg.detect", "--features", str(OUT), "--out", str(OUT))
    assert "refusing to overwrite" in err


def test_merge_and_kappa():
    from seg.evaluate import cohen_kappa
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert abs(cohen_kappa([True, True, False, False], [True, False, True, False])) < 1e-9


if __name__ == "__main__":
    setup_module()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
