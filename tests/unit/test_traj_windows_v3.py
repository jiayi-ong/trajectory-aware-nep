"""Tests for the trajectory_v3 answer format: the step check, the cut rule, the measured rule breaks and the
label rows."""
import pandas as pd
import pytest

from nep_traj_analysis.prompts import load_prompt
from nep_traj_analysis.request import schema_errors
from nep_traj_analysis.windows.answers_v3 import LABEL_COLUMNS, check_answer, cut_label, flatten_answer, rule_breaks
from traj_helpers import fake_window_response_v3


def test_fake_answer_follows_the_schema() -> None:
    assert schema_errors(fake_window_response_v3(3, change_at=2), load_prompt("trajectory_v3").schema) == []


def test_check_answer_wants_each_step_once_in_order() -> None:
    assert check_answer(fake_window_response_v3(3), 3) == []
    answer = fake_window_response_v3(3)
    answer["transitions"] = answer["transitions"][::-1]
    assert check_answer(answer, 3) == ["steps are ['T3', 'T2', 'T1'], expected T1 to T3 in order"]
    assert check_answer(fake_window_response_v3(2), 3) != []


@pytest.mark.parametrize("intent, file, cut", [
    ("yes", "same_file", "yes"), ("no", "different_file", "yes"), ("unclear", "different_file", "yes"),
    ("no", "same_file", "no"), ("unclear", "same_file", "unclear"), ("no", "unclear", "unclear"),
])
def test_cut_is_an_intent_change_or_a_different_file(intent: str, file: str, cut: str) -> None:
    assert cut_label(intent, file) == cut


def test_rule_breaks_are_named() -> None:
    step = fake_window_response_v3(2)["transitions"][1]  # a clean "no"
    assert rule_breaks(step) == []
    assert rule_breaks({**step, "edit_kind": "presentation_only", "intent_change": "yes"}) == ["excluded_not_no"]
    assert rule_breaks({**step, "intent_change": "unclear", "confidence": "high", "uncertainty": " "}) == \
        ["unclear_without_uncertainty", "unclear_with_confidence"]


def test_flatten_answer_keys_each_step() -> None:
    answer = fake_window_response_v3(3, change_at=3)
    answer["transitions"][1]["file_identity"] = "different_file"
    steps = pd.DataFrame({"window_id": "w1", "t": [1, 2, 3], "stream_id": 5, "pos": [3, 4, 5],
                          "source_key": ["a", "b", "c"], "target_key": ["b", "c", "d"],
                          "is_context": [True, False, False]})
    labels = flatten_answer(answer, steps, {"run_id": "r", "window_id": "w1", "prompt_sha": "x"})["labels"]
    assert list(labels.columns) == LABEL_COLUMNS
    assert labels["cut"].tolist() == ["unclear", "yes", "yes"]
    assert labels["intent_change"].tolist() == ["unclear", "no", "yes"]
    assert labels[["source_key", "target_key"]].values.tolist() == [["a", "b"], ["b", "c"], ["c", "d"]]
    assert labels["rule_breaks"].tolist() == ["", "", ""]


def test_v3_prompt_defines_every_enum_value() -> None:
    spec = load_prompt("trajectory_v3")
    fields = spec.schema["properties"]["transitions"]["items"]["properties"]
    for field in ["edit_kind", "file_identity", "intent_change", "confidence"]:
        for value in fields[field]["enum"]:
            assert f'`"{value}"`' in spec.system, (field, value)
    for field in spec.schema["properties"]["transitions"]["items"]["required"]:
        assert f"`{field}`" in spec.system, field
