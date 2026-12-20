"""Tests for nep_data.states: the distinct-state clock and the work clock (protocol rule T, DR-04 and DR-04b)."""
import random

import pandas as pd

from nep_data.construction_audit import audit_table, size_bin
from nep_data.states import (change_size, collapse_exact_repeats, distinct_steps, net_work_keep, presentation_class,
                             returns_to_earlier, session_ids, token_hashes)
from nep_eval.diffs import line_work

PLACEHOLDERS = ["<SECRET>"]


def _stream(texts: list[str], keys: list[str], stream_id: int = 1, gaps: list[int] | None = None
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A clean states table and its steps table for one stream, with one capture every 10 seconds by default."""
    gaps = gaps or [10] * (len(texts) - 1)
    times = [0] + list(pd.Series(gaps).cumsum())
    states = pd.DataFrame({"stream_id": stream_id, "pos": range(len(texts)), "kind": "snapshot",
                           "state_key": keys, "text": texts, "time": times})
    steps = pd.DataFrame({"stream_id": stream_id, "pos": range(1, len(texts)), "source_key": keys[:-1],
                          "target_key": keys[1:], "changed": [a != b for a, b in zip(texts, texts[1:])],
                          "gap_s": gaps})
    return states, steps


TEXTS = ["A", "A", "B", "A", "C", "C"]
KEYS = ["k0", "k1", "k2", "k3", "k4", "k5"]


def test_consecutive_repeats_collapse_with_their_members_and_times():
    states, _ = _stream(TEXTS, KEYS)
    distinct = collapse_exact_repeats(states)
    assert distinct["text"].tolist() == ["A", "B", "A", "C"]
    assert distinct["dpos"].tolist() == [0, 1, 2, 3]
    assert distinct["multiplicity"].tolist() == [2, 1, 1, 2]
    assert distinct["member_keys"].map(list).tolist() == [["k0", "k1"], ["k2"], ["k3"], ["k4", "k5"]]
    assert distinct[["first_pos", "last_pos"]].values.tolist() == [[0, 1], [2, 2], [3, 3], [4, 5]]
    assert distinct[["first_time", "last_time"]].values.tolist() == [[0, 10], [20, 20], [30, 30], [40, 50]]


def test_a_return_to_an_earlier_text_is_kept_as_its_own_state():
    states, _ = _stream(["A", "B", "A"], ["k0", "k1", "k2"])
    assert collapse_exact_repeats(states)["text"].tolist() == ["A", "B", "A"]


def test_streams_are_collapsed_separately():
    first, _ = _stream(["A", "A"], ["a0", "a1"], stream_id=1)
    second, _ = _stream(["A", "A"], ["b0", "b1"], stream_id=2)
    distinct = collapse_exact_repeats(pd.concat([first, second], ignore_index=True))
    assert distinct["stream_id"].tolist() == [1, 2]
    assert distinct["dpos"].tolist() == [0, 0]


def test_each_distinct_step_is_the_one_changed_clean_step_between_two_runs():
    states, steps = _stream(TEXTS, KEYS)
    dsteps = distinct_steps(collapse_exact_repeats(states), steps)
    assert dsteps["dpos"].tolist() == [1, 2, 3]
    assert dsteps["source_key"].tolist() == ["k1", "k2", "k3"]  # the last member of the source run
    assert dsteps["target_key"].tolist() == ["k2", "k3", "k4"]  # the first member of the target run
    assert dsteps["pos"].tolist() == [2, 3, 4]  # the clean step it is
    assert dsteps["changed"].all()


def test_an_inserted_duplicate_capture_changes_counts_but_not_targets():
    states, steps = _stream(TEXTS, KEYS)
    texts = ["A", "A", "B", "B", "A", "C", "C"]
    keys = ["k0", "k1", "k2", "kx", "k3", "k4", "k5"]
    states_dup, steps_dup = _stream(texts, keys)
    base = distinct_steps(collapse_exact_repeats(states), steps)
    dup = distinct_steps(collapse_exact_repeats(states_dup), steps_dup)
    assert dup["target_key"].tolist() == base["target_key"].tolist()
    assert dup["dpos"].tolist() == base["dpos"].tolist()
    assert collapse_exact_repeats(states_dup)["multiplicity"].tolist() == [2, 2, 1, 2]


def test_change_size_counts_lines_blocks_and_characters():
    # "b" -> "B" replaces one line (1 removed + 1 added); "d" is one added line: two blocks.
    assert change_size("a\nb\nc\n", "a\nB\nc\nd\n") == (3, 2, 6)
    assert change_size("a\n", "a\n") == (0, 0, 0)


def test_layout_change_is_token_equal():
    source = token_hashes("x = f(1,2)\n", "python", PLACEHOLDERS)
    target = token_hashes("x = f(\n    1, 2)\n", "python", PLACEHOLDERS)
    assert presentation_class(source, target) == "tokens_equal"


def test_comment_change_is_comment_only():
    source = token_hashes("x = 1  # old\n", "python", PLACEHOLDERS)
    target = token_hashes("x = 1  # new\n", "python", PLACEHOLDERS)
    assert presentation_class(source, target) == "comment_only"


def test_whitespace_inside_a_string_is_content():
    source = token_hashes("s = 'a b'\n", "python", PLACEHOLDERS)
    target = token_hashes("s = 'a  b'\n", "python", PLACEHOLDERS)
    assert presentation_class(source, target) == "content"


def test_line_ending_change_is_token_equal():
    source = token_hashes("x = 1\r\ny = 2\r\n", "javascript", PLACEHOLDERS)
    target = token_hashes("x = 1\ny = 2\n", "javascript", PLACEHOLDERS)
    assert presentation_class(source, target) == "tokens_equal"


def test_session_counts_pauses_up_to_the_first_capture_of_each_state():
    # Clean steps at pos 1..5; pauses at pos 1 (inside the first run of "A") and pos 4 (into "C").
    states, steps = _stream(TEXTS, KEYS, gaps=[30000, 10, 10, 30000, 10])
    distinct = collapse_exact_repeats(states)
    assert session_ids(distinct, steps, valley_s=25740).tolist() == [0, 1, 1, 2]


def test_a_return_to_an_earlier_distinct_text_is_flagged():
    states, _ = _stream(TEXTS, KEYS)
    assert returns_to_earlier(collapse_exact_repeats(states)).tolist() == [False, False, True, False]


def test_size_bins_follow_the_declared_edges():
    bins = size_bin(pd.Series([0, 1, 2, 5, 6, 20, 21, 100, 101]))
    assert bins.astype(str).tolist() == ["0", "1", "2-5", "2-5", "6-20", "6-20", "21-100", "21-100", ">100"]


def test_audit_table_compares_counts_before_and_after():
    before = pd.DataFrame({"family": ["py", "py", "py", "js"]})
    after = pd.DataFrame({"family": ["py", "js"]})
    table = audit_table(before, after, "family").set_index("family")
    assert table.loc["py", ["before", "after"]].tolist() == [3, 1]
    assert table.loc["js", "retained"] == 1.0
    assert abs(table.loc["py", "share_before"] - 0.75) < 1e-9


# The work clock (protocol DR-04b).

def test_threshold_one_keeps_every_distinct_state():
    texts = ["a\n", "a\nb\n", "a\nB\n", "a\n"]
    assert net_work_keep(texts, 1) == [True, True, True, True]


def test_churn_on_the_same_lines_stays_inside_one_work_step():
    # Rewriting line 1 keeps the net change from the first state at 2 lines; adding c and d takes it to 4.
    texts = ["a\nb\n", "a\nB1\n", "a\nB2\n", "a\nB3\nc\nd\n"]
    assert net_work_keep(texts, 4) == [True, False, False, True]


def test_a_small_excursion_that_returns_vanishes():
    assert net_work_keep(["a\n", "a\nb\n", "a\n"], 2) == [True, False, False]


def test_a_return_of_at_least_the_threshold_stays_a_change_and_its_restoration():
    assert net_work_keep(["a\n", "a\nb\nc\nd\n", "a\n"], 3) == [True, True, True]


def test_work_after_the_last_work_state_is_a_tail_and_not_kept():
    assert net_work_keep(["a\n", "a\nb\nc\n", "a\nb\nc\nd\n"], 2) == [True, True, False]


def test_every_work_step_changes_at_least_the_threshold():
    rng = random.Random(20261218)
    for _ in range(50):
        lines, texts = ["l0\n"], []
        for _ in range(12):
            position = rng.randrange(len(lines) + 1)
            if rng.random() < 0.3 and len(lines) > 1:
                lines.pop(min(position, len(lines) - 1))
            else:
                lines.insert(position, f"l{rng.randrange(5)}\n")
            texts.append("".join(lines))
        texts = [t for i, t in enumerate(texts) if i == 0 or t != texts[i - 1]]
        for threshold in [2, 3, 5]:
            kept = [t for t, k in zip(texts, net_work_keep(texts, threshold)) if k]
            assert all(line_work(a, b) >= threshold for a, b in zip(kept, kept[1:]))
