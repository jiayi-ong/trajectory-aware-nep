"""Tests for nep_data.continuity (protocol DR-06) and nep_data.cut_labels.load_step_labels."""
from pathlib import Path

import pandas as pd
import pytest

from nep_data.continuity import continuity_status
from nep_data.cut_labels import load_step_labels


def _status(sim: float, tie: bool, file_identity: object) -> str:
    return continuity_status(pd.Series([sim]), pd.Series([tie]), pd.Series([file_identity], dtype="object"),
                             low_sim=0.5).iloc[0]


def test_teacher_different_file_ends_follow_up():
    assert _status(0.9, False, "different_file") == "ends"


def test_ends_takes_precedence_over_uncertain():
    assert _status(0.1, True, "different_file") == "ends"


def test_low_similarity_without_a_teacher_label_is_uncertain():
    assert _status(0.3, False, None) == "uncertain"


def test_low_similarity_the_teacher_calls_unclear_is_uncertain():
    assert _status(0.3, False, "unclear") == "uncertain"


def test_low_similarity_the_teacher_calls_the_same_file_continues():
    assert _status(0.3, False, "same_file") == "continues"


def test_a_tie_of_unknown_order_is_uncertain_whatever_the_teacher_says():
    assert _status(0.95, True, "same_file") == "uncertain"


def test_an_ordinary_step_continues():
    assert _status(0.8, False, None) == "continues"


def test_the_threshold_is_strict():
    assert _status(0.5, False, None) == "continues"


def _write_labels(folder: Path, rows: list[dict]) -> Path:
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(folder / "labels.csv", index=False)
    return folder


def _row(run: str, source: str, target: str, cut: str, context: bool = False) -> dict:
    return {"run_id": run, "window_id": "w1", "t": 1, "stream_id": 7, "pos": 3, "source_key": source,
            "target_key": target, "is_context": context, "cut": cut, "intent_change": cut,
            "file_identity": "same_file", "edit_kind": "substantive", "confidence": "high", "prompt_sha": "abc"}


def test_the_first_run_that_labels_a_step_wins_and_context_rows_are_ignored(tmp_path: Path):
    first = _write_labels(tmp_path / "run_a", [_row("run_a", "s1", "t1", "yes"), _row("run_a", "s2", "t2", "no", context=True)])
    second = _write_labels(tmp_path / "run_b", [_row("run_b", "s1", "t1", "no"), _row("run_b", "s2", "t2", "yes")])
    labels = load_step_labels([first, second])
    by_key = labels.set_index(["source_key", "target_key"])
    assert by_key.loc[("s1", "t1"), "cut"] == "yes" and by_key.loc[("s1", "t1"), "run_id"] == "run_a"
    assert by_key.loc[("s2", "t2"), "cut"] == "yes" and by_key.loc[("s2", "t2"), "run_id"] == "run_b"
    assert len(labels) == 2


def test_runs_with_different_prompts_are_refused(tmp_path: Path):
    first = _write_labels(tmp_path / "run_a", [_row("run_a", "s1", "t1", "yes")])
    other = _row("run_b", "s2", "t2", "no") | {"prompt_sha": "xyz"}
    second = _write_labels(tmp_path / "run_b", [other])
    with pytest.raises(ValueError, match="prompt"):
        load_step_labels([first, second])


def test_reference_labels_keep_commas_inside_the_last_field(tmp_path: Path):
    from nep_data.cut_labels import read_reference_labels
    path = tmp_path / "reviewer_labels.csv"
    path.write_text("window_id,t,intent_change,file_identity,edit_kind,note\n"
                    "w1,4,yes,same_file,substantive,moved setup, added headers, compacted\n"
                    "w1,5,no,same_file,substantive,\n", encoding="utf-8")
    labels = read_reference_labels(path)
    assert labels["t"].tolist() == [4, 5]
    assert labels["intent_change"].tolist() == ["yes", "no"]
    assert labels.loc[0, "note"] == "moved setup, added headers, compacted"
