"""Tests for nep_eda.language: Python vs JS/TS by tree-sitter error bytes, and the stream vote."""
import pandas as pd
import pytest

from nep_eda.language import even_sample, parse, snapshot_family, vote_family

PYTHON = "import os\n\n\ndef f(x):\n    return x + 1\n\n\nclass A:\n    pass\n"
JAVASCRIPT = "import fs from 'fs';\n\nfunction f(x) {\n  return x + 1;\n}\nconst g = () => 2;\n"
TYPESCRIPT = "interface A { x: number }\n\nfunction f(a: A): number {\n  return a.x;\n}\n"


@pytest.mark.parametrize("text, expected", [
    (PYTHON, "python"),
    (JAVASCRIPT, "js_ts"),
    (TYPESCRIPT, "js_ts"),
    ("x = 1\n", "tie"),   # valid in both languages
    ("", "tie"),
])
def test_snapshot_family(text: str, expected: str) -> None:
    assert snapshot_family(text) == expected


def test_broken_python_stays_python() -> None:
    # A half-typed Python file: the Python grammar still leaves fewer error bytes than JS/TS.
    assert snapshot_family(PYTHON + "\ndef g(y:\n    return y\n") == "python"


def test_even_sample_positions() -> None:
    snapshots = pd.DataFrame({"stream_id": [0] * 10 + [1] * 2, "stream_pos": list(range(10)) + [0, 1]})
    sample = even_sample(snapshots, per_stream=3)
    # linspace(0, 9, 3) = 0, 4.5, 9 and numpy rounds 4.5 to the even 4; a stream shorter than 3 keeps everything.
    assert sample[["stream_id", "stream_pos"]].values.tolist() == [[0, 0], [0, 4], [0, 9], [1, 0], [1, 1]]


def test_vote_family() -> None:
    families = pd.DataFrame({
        "stream_id": [0, 0, 0, 1, 1, 2, 2],
        "family": ["python", "python", "js_ts", "python", "js_ts", "tie", "tie"],
    })
    votes = vote_family(families).set_index("stream_id")
    assert votes["family"].to_dict() == {0: "python", 1: "unknown", 2: "unknown"}
    assert votes.loc[0, ["n_python", "n_js_ts", "n_tie"]].tolist() == [2, 1, 0]


def test_parse_returns_root_node() -> None:
    root = parse("def f():\n    return 1\n", "python")
    assert root.type == "module"
    assert root.children[0].type == "function_definition"
    assert not root.has_error
