"""Tests for nep_data.export: nep_eval trajectory records (protocol DR-12)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nep_data.export import stream_language, trajectory_record
from nep_eval.data import load_trajectories


def test_the_language_is_the_most_frequent_grammar():
    assert stream_language(pd.Series(["javascript", "typescript", "typescript", None])) == "typescript"


def test_a_tie_between_grammars_is_broken_alphabetically():
    assert stream_language(pd.Series(["typescript", "javascript"])) == "javascript"


def test_a_stream_without_a_grammar_is_plain_text():
    assert stream_language(pd.Series([None, None], dtype=object)) == "text"


def test_a_record_loads_with_nep_eval(tmp_path: Path):
    record = trajectory_record("stream_7", "dev", None, "train", "python", {"stream_id": np.int64(7)},
                               ["a\n", "a\nb\n"], [{"multiplicity": np.int64(2), "member_keys": np.array(["k1", "k2"])},
                                                   {"multiplicity": 1, "drops": np.bool_(False)}])
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    [trajectory] = load_trajectories(path)
    assert trajectory.trajectory_id == "stream_7" and trajectory.content(1) == "a\nb\n"
    assert trajectory.steps[0].files[0].file_id == "stream_7"
    assert trajectory.steps[0].metadata == {"multiplicity": 2, "member_keys": ["k1", "k2"]}
    assert trajectory.metadata == {"stream_id": 7}


def test_a_record_needs_two_states():
    with pytest.raises(AssertionError):
        trajectory_record("s", "dev", None, "train", "python", {}, ["a\n"], [{}])
