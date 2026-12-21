"""Tests for example rows and tables (spec sections 5.4 and 6.2)."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from nep_eval.anchors import make_example_id, visible_steps
from nep_eval.data import FileState, Step, Trajectory, load_trajectories
from nep_eval.parsing import parse_fenced_v1
from nep_eval.prompts import get_prompt
from nep_train.labels import changed_spans, durable_label
from nep_train.examples import (
    ExampleSettings,
    anchor_examples,
    build_example_table,
    draw_ids,
    target_text,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "trajectories.jsonl"
SETTINGS = ExampleSettings("basic_diffs_v1", 3, 4096, 4096, 2)


def make_trajectory(tid: str, contents: list[str]) -> Trajectory:
    steps = [Step(i, [FileState("f.py", c, None)], {}) for i, c in enumerate(contents)]
    return Trajectory(tid, "d1", "w1", "test", "python", {}, steps)


def anchors_for(trajectories: list[Trajectory]) -> pd.DataFrame:
    records = []
    for t in trajectories:
        n = len(t.steps)
        for a in range(n - 1):
            row = {"trajectory_id": t.trajectory_id, "dpos": a, "split": "test", "developer": t.developer_id}
            for h in (1, 2, 4, 8):
                row[f"status_h{h}"] = "observed" if a + h <= n - 1 else "censored_end_of_stream"
            records.append(row)
    return pd.DataFrame(records)


def fixture_table(arms: tuple[str, ...] = ("A", "B")) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Trajectory]]:
    trajectories = {t.trajectory_id: t for t in load_trajectories(FIXTURE)}
    anchors = anchors_for(list(trajectories.values()))
    rows, excl = build_example_table(trajectories, anchors, "test", SETTINGS, len, arms, 2)
    return rows, excl, trajectories


def test_prompt_is_byte_identical_to_inference_render() -> None:
    rows, _, trajectories = fixture_table()
    assert len(rows) > 0
    for row in rows.to_dict("records"):
        t = trajectories[row["trajectory_id"]]
        a = int(row["example_id"].rsplit(":", 1)[1])
        expected = get_prompt("basic_diffs_v1").render(visible_steps(t, a, 3), t.language, 4096, len)
        assert row["prompt_text"] == expected.text
        assert row["fence"] == expected.fence


def test_target_round_trips_for_every_row() -> None:
    rows, _, _ = fixture_table()
    for row in rows.to_dict("records"):
        assert parse_fenced_v1(row["target_text"], row["fence"]).state == row["target_text"].rsplit("\n" + row["fence"], 1)[0]


def test_arm_a_label_is_next_state() -> None:
    rows, _, trajectories = fixture_table(("A",))
    for row in rows.to_dict("records"):
        t = trajectories[row["trajectory_id"]]
        a = int(row["example_id"].rsplit(":", 1)[1])
        assert row["target_text"] == target_text(t.content(a + 1), row["fence"])
        assert row["n_kept"] == row["n_blocks"]
        assert row["label_equals_next"] is True


def test_row_order_and_columns() -> None:
    rows, _, _ = fixture_table()
    assert list(rows["arm"][:2]) == ["A", "B"]
    assert rows["example_id"].iloc[0] == rows["example_id"].iloc[1]
    for col in ("developer_id", "label_sha256", "prompt_tokens", "target_tokens", "dropped_diffs",
                "n_blocks", "n_kept", "label_equals_next", "label_equals_current",
                "changed_spans", "retention_version"):
        assert col in rows.columns


def test_fence_line_in_label_is_excluded() -> None:
    t = make_trajectory("tf", ["a\n", "a\n```\n", "a\n```\n"])
    assert anchor_examples(t, 0, SETTINGS, len, ("A", "B")) == ([], "round_trip")


def test_target_too_long_excludes_both_arms() -> None:
    t = make_trajectory("tl", ["a\n", "a\nb\n", "a\nb\n"])
    rows, _ = anchor_examples(t, 0, SETTINGS, len, ("A", "B"))
    assert len(rows) == 2
    tight = replace(SETTINGS, max_new_tokens=rows[0]["target_tokens"] - 1)
    assert anchor_examples(t, 0, tight, len, ("A", "B")) == ([], "target_too_long")


def test_prompt_overflow() -> None:
    t = make_trajectory("to", ["a\n", "a\nb\n", "a\nb\n"])
    tiny = replace(SETTINGS, max_input_tokens=10)
    assert anchor_examples(t, 0, tiny, len, ("A",)) == ([], "prompt_overflow")


def test_example_id_matches_nep_eval() -> None:
    rows, _, _ = fixture_table()
    for row in rows.to_dict("records"):
        a = int(row["example_id"].rsplit(":", 1)[1])
        assert row["example_id"] == make_example_id(row["trajectory_id"], a)


def test_follow_up_exclusion_counted() -> None:
    t = make_trajectory("tu", ["a\n", "a\nb\n", "a\nb\nc\n", "a\nb\nc\nd\n"])
    anchors = anchors_for([t])
    anchors.loc[0, "status_h2"] = "censored_end_of_stream"
    rows, excl = build_example_table({"tu": t}, anchors, "test", SETTINGS, len, ("A", "B"), 2)
    assert excl["reason"].tolist() == ["follow_up", "follow_up"]  # anchor 0 (forced) and anchor 2 (h2 censored)
    assert set(rows["example_id"]) == {"tu:1"}
    assert list(excl.columns) == ["example_id", "trajectory_id", "developer_id", "split", "reason"]


def test_draw_ids_deterministic_and_sorted() -> None:
    ids = [f"t:{i}" for i in range(20)]
    first = draw_ids(ids, 5, seed=1)
    assert first == draw_ids(list(reversed(ids)), 5, seed=1)
    assert first == sorted(first) and len(set(first)) == 5


def _check_arms(contents: list[str]) -> tuple[dict, dict, str]:
    t = make_trajectory("tb", contents)
    rows, reason = anchor_examples(t, 0, SETTINGS, len, ("A", "B"))
    assert reason is None
    a_row, b_row = rows
    assert (a_row["arm"], b_row["arm"]) == ("A", "B")
    x, y1 = contents[0], contents[1]
    label = durable_label(x, contents[1:3], 2)
    assert b_row["target_text"] == label.text + "\n" + b_row["fence"]
    assert (b_row["n_blocks"], b_row["n_kept"]) == (label.n_blocks, label.n_kept)
    assert b_row["changed_spans"] == [list(s) for s in changed_spans(x, label.text)]
    assert a_row["target_text"] == y1 + "\n" + a_row["fence"]
    assert a_row["n_kept"] == a_row["n_blocks"]
    assert a_row["label_equals_next"] is True
    assert a_row["changed_spans"] == [list(s) for s in changed_spans(x, y1)]
    return a_row, b_row, label.text


def test_arm_b_drops_transient_block() -> None:
    # X is inserted and undone at y_2; Y is inserted and kept.
    _, b_row, label_text = _check_arms(["a\nb\nc\n", "a\nX\nb\nY\nc\n", "a\nb\nY\nc\n"])
    assert label_text == "a\nb\nY\nc\n"
    assert b_row["n_blocks"] == 2 and b_row["n_kept"] == 1
    assert b_row["label_equals_next"] is False
    assert b_row["label_equals_current"] is False


def test_anchor_without_a_durable_edit_is_excluded_for_both_arms() -> None:
    t = make_trajectory("tn", ["a\nb\n", "a\nX\nb\n", "a\nb\n"])  # the only edit is undone at y_2
    assert anchor_examples(t, 0, SETTINGS, len, ("A", "B")) == ([], "no_durable_edit")


def test_anchor_without_a_durable_edit_stays_in_an_arm_a_table() -> None:
    # The test population is built with arm A alone, so later states must not filter it.
    t = make_trajectory("tn", ["a\nb\n", "a\nX\nb\n", "a\nb\n"])
    rows, reason = anchor_examples(t, 0, SETTINGS, len, ("A",))
    assert reason is None and len(rows) == 1


def test_arm_b_equals_arm_a_when_all_blocks_retained() -> None:
    a_row, b_row, _ = _check_arms(["a\nb\n", "a\nX\nb\n", "a\nX\nb\n"])
    assert b_row["target_text"] == a_row["target_text"]
    assert b_row["n_kept"] == b_row["n_blocks"] == 1
    assert b_row["label_equals_next"] is True
    assert b_row["label_equals_current"] is False


@pytest.mark.parametrize("min_follow_up", [0, 3, 5, 16])
def test_min_follow_up_outside_the_observed_horizons_raises(min_follow_up: int) -> None:
    # Only h in (1, 2, 4, 8) has a status column, so 3 would silently mean 2.
    t = make_trajectory("tv", ["a\n", "a\nb\n", "a\nb\n"])
    with pytest.raises(ValueError, match=r"one of \(1, 2, 4, 8\)"):
        build_example_table({"tv": t}, anchors_for([t]), "test", SETTINGS, len, ("A",), min_follow_up)


def test_min_follow_up_below_window_raises_for_arm_b_only() -> None:
    t = make_trajectory("tv", ["a\n", "a\nb\n", "a\nb\n"])
    anchors = anchors_for([t])
    with pytest.raises(ValueError, match="label_window_k"):
        build_example_table({"tv": t}, anchors, "test", SETTINGS, len, ("A", "B"), 1)
    rows, _ = build_example_table({"tv": t}, anchors, "test", SETTINGS, len, ("A",), 1)
    assert len(rows) == 2
