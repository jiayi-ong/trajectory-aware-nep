"""Tests for durable next-state labels (spec section 5.1)."""

import json
from pathlib import Path

from nep_eval.diffs import extract_blocks
from nep_train.labels import apply_blocks, changed_spans, durable_label

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "trajectories.jsonl"


def test_identities_on_every_fixture_anchor() -> None:
    checked = 0
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        steps = json.loads(line)["steps"]
        contents = [step["files"][0]["content"] for step in steps]
        for a in range(len(contents) - 1):
            x, y1 = contents[a], contents[a + 1]
            blocks = extract_blocks(x, y1)
            n = len(blocks)
            assert apply_blocks(x, blocks, [True] * n) == y1
            assert apply_blocks(x, blocks, [False] * n) == x
            checked += 1
    assert checked > 0


def test_transient_insertion_dropped() -> None:
    lab = durable_label("a\nb\n", ["a\nX\nb\n", "a\nb\n"], k=2)
    assert (lab.text, lab.n_blocks, lab.n_kept) == ("a\nb\n", 1, 0)


def test_transient_deletion_dropped() -> None:
    assert durable_label("a\nb\nc\n", ["a\nc\n", "a\nb\nc\n"], k=2).text == "a\nb\nc\n"


def test_partial_loss_dropped() -> None:
    assert durable_label("a\n", ["a\nX\nY\n", "a\nX\n"], k=2).n_kept == 0


def test_restoration_still_dropped() -> None:
    assert durable_label("a\n", ["a\nX\n", "a\n", "a\nX\n"], k=3).n_kept == 0


def test_all_retained_equals_y1() -> None:
    assert durable_label("a\n", ["a\nX\n", "a\nX\nb\n"], k=2).text == "a\nX\n"


def test_two_blocks_one_kept() -> None:
    lab = durable_label("a\nb\nc\n", ["A\nb\nC\n", "A\nb\nc\n"], k=2)
    assert (lab.text, lab.n_blocks, lab.n_kept) == ("A\nb\nc\n", 2, 1)


def test_changed_spans_cover_insert_and_deletion_positions() -> None:
    assert changed_spans("a\nb\n", "a\nX\nb\n") == [(2, 4)]
    assert changed_spans("a\nb\nc\n", "a\nc\n") == [(2, 3)]
    label = "a\nb\n"
    assert changed_spans("a\nb\nc\n", label) == [(len(label), len(label) + 1)]
