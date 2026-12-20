"""Unit tests for seg.copies on hand-built records. Expected values are worked out by hand in comments.

Writes only under normalization/out/test/seg_copies (gitignored). Needs only pandas and pyarrow, so it also
runs in the repo's root environment: uv run pytest normalization/tests/test_seg_copies.py
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
# `seg` lives in normalization/, which is not on sys.path when pytest runs from the repo root.
sys.path.insert(0, str(ROOT))
from seg.copies import main, mark_copies  # noqa: E402
from seg.files import file_sha256  # noqa: E402

OUT = ROOT / "out" / "test" / "seg_copies"


def step(snapshot_id: str, code: str) -> dict:
    return {"step_index": 0, "files": [{"file_id": "f", "content": code, "cursor": None}],
            "metadata": {"edit_completion_id": snapshot_id}}


def record(trajectory_id: str, split: str, steps: list[tuple[str, str]]) -> dict:
    return {"trajectory_id": trajectory_id, "split": split, "steps": [step(i, c) for i, c in steps]}


# Three pieces of one developer (all train):
#   p1: s1 s2 s3 s4 s5
#   p2:    s2 s3 s4 s5      (another completion listing the same snapshots from s2 on)
#   p3: s1 s2 s3'           (same IDs as p1's first three, but s3's code differs slightly)
S = {k: (k, f"code of {k}\n") for k in ("s1", "s2", "s3", "s4", "s5")}
S3_CHANGED = ("s3", "code of s3, slightly different\n")
RECORDS = [record("p1", "train", [S["s1"], S["s2"], S["s3"], S["s4"], S["s5"]]),
           record("p2", "train", [S["s2"], S["s3"], S["s4"], S["s5"]]),
           record("p3", "train", [S["s1"], S["s2"], S3_CHANGED])]


def test_copies_need_the_same_visible_steps_and_target_by_id_and_code():
    # Cap 3. p1's anchors: [s1]->s2, [s1 s2]->s3, [s1 s2 s3]->s4, [s2 s3 s4]->s5, all new (groups 0-3).
    # p2's anchors: [s2]->s3 and [s2 s3]->s4 are new (groups 4, 5): no p1 anchor shows only those steps.
    # p2's [s2 s3 s4]->s5 is p1's anchor 3: a copy (group 3).
    # p3's [s1]->s2 is p1's anchor 0: a copy (group 0). p3's [s1 s2]->s3' has the same IDs as p1's anchor 1,
    # but the target's code differs, so it is new (group 6).
    t = mark_copies(RECORDS, context_cap=3)
    assert list(t["trajectory_id"]) == ["p1"] * 4 + ["p2"] * 3 + ["p3"] * 2
    assert list(t["anchor_index"]) == [0, 1, 2, 3, 0, 1, 2, 0, 1]
    assert list(t["distinct_id"]) == [0, 1, 2, 3, 4, 5, 3, 0, 6]
    assert list(t["first_copy"]) == [True, True, True, True, True, True, False, False, True]


def test_copy_groups_depend_on_the_context_cap():
    # Cap 1 shows only the anchor. p2's [s2]->s3 now matches p1's [s2]->s3, and every p2 anchor is a copy
    # of a p1 anchor. p3: [s1]->s2 is a copy; [s2]->s3' is new because of the code. 4 + 1 = 5 distinct.
    t = mark_copies(RECORDS, context_cap=1)
    assert list(t["first_copy"]) == [True, True, True, True, False, False, False, False, True]
    assert t["distinct_id"].nunique() == 5


@pytest.fixture()
def export_folder() -> Path:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    with (OUT / "trajectories.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in RECORDS:
            f.write(json.dumps(r) + "\n")
    return OUT


def test_main_writes_the_table_and_its_settings_and_refuses_to_overwrite(export_folder: Path):
    main(["--export", str(export_folder), "--context-cap", "3"])
    t = pd.read_parquet(export_folder / "copies.parquet")
    assert list(t["distinct_id"]) == [0, 1, 2, 3, 4, 5, 3, 0, 6]
    params = json.loads((export_folder / "copies_params.json").read_text(encoding="utf-8"))
    assert params["context_cap"] == 3 and params["horizon"] == 1
    assert params["counts"]["train"] == {"anchors": 9, "distinct": 7}
    assert params["inputs_sha256"]["trajectories.jsonl"] == file_sha256(export_folder / "trajectories.jsonl")
    assert params["outputs_sha256"]["copies.parquet"] == file_sha256(export_folder / "copies.parquet")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        main(["--export", str(export_folder)])


def test_a_copy_group_across_splits_is_refused(export_folder: Path):
    # Same snapshots in train and test would mean the split leaks examples; the step stops before writing.
    with (export_folder / "trajectories.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record("p4", "test", [S["s1"], S["s2"]])) + "\n")
    with pytest.raises(AssertionError, match="spans two splits"):
        main(["--export", str(export_folder)])
    assert not (export_folder / "copies.parquet").exists()
