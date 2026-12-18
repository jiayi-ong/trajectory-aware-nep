"""The distinct-state clock: consecutive identical captures become one state (protocol rule T and DR-04).

A clean stream (notebook 01) holds every kept capture of a file. When the recorder captures the file again
without any change, the stream holds the same text twice in a row. Read as a target, such a repeat is a
"no-edit" step that the recorder made, not the developer. So the primary target policy is **the next distinct
state**: a run of consecutive captures with identical text becomes one distinct state, which keeps:
- its member keys, in order;
- its multiplicity (the number of captures);
- the time of its first and its last capture.

Only consecutive repeats are collapsed. A → B → A keeps three states: a change and its restoration.

**Keys.** A step between two distinct states joins the last member of the first to the first member of the next.
Those two captures are consecutive in the clean stream, so each distinct step is exactly one changed clean step,
with the same keys. Labels keyed on clean steps therefore join distinct steps unchanged.

Presentation flags are set on distinct steps, never collapsed. Whether a layout-only or comment-only step is a
"no-edit" target is the evaluation's diff-policy decision, not a construction decision.

**The work clock** (protocol DR-04b) was tested on top of the distinct states and not adopted: its rule chose L = 1,
which keeps every distinct state. Along a stream, the first distinct state is kept, and a later one once it differs
from the last kept state by at least L lines.
"""
import hashlib
from bisect import bisect_right
from difflib import SequenceMatcher

import pandas as pd

from nep_data.formatting import normalize_line_endings, token_fingerprints
from nep_data.parsing import neutralize_placeholders
from nep_eda.language import parse
from nep_eval.diffs import line_work, split_lines

__all__ = ["change_size", "collapse_exact_repeats", "distinct_steps", "net_work_keep", "presentation_class",
           "returns_to_earlier", "session_ids", "token_hashes"]


def collapse_exact_repeats(states: pd.DataFrame) -> pd.DataFrame:
    """Collapses each run of consecutive states with identical text into one distinct state.

    Args:
        states: The clean states table (`stream_id`, `pos`, `kind`, `state_key`, `text`, `time`), in any order.

    Returns:
        One row per distinct state, sorted by (`stream_id`, `dpos`): `stream_id`, `dpos` (position among the
        stream's distinct states), `first_pos` and `last_pos` (the clean positions of its first and last member),
        `multiplicity`, `first_key`, `last_key`, `member_keys` (a list), `n_y0` (members that are inserted y0
        states), `first_time`, `last_time` and `text`.
    """
    s = states.sort_values(["stream_id", "pos"]).reset_index(drop=True)
    same_as_previous = (s["stream_id"] == s["stream_id"].shift()) & (s["text"] == s["text"].shift())
    run = (~same_as_previous).cumsum()
    distinct = s.groupby(run, sort=True).agg(
        stream_id=("stream_id", "first"), first_pos=("pos", "first"), last_pos=("pos", "last"),
        multiplicity=("pos", "size"), first_key=("state_key", "first"), last_key=("state_key", "last"),
        member_keys=("state_key", list), n_y0=("kind", lambda k: int((k == "y0").sum())),
        first_time=("time", "first"), last_time=("time", "last"), text=("text", "first"))
    distinct.insert(1, "dpos", distinct.groupby("stream_id").cumcount())
    assert (distinct["last_pos"] - distinct["first_pos"] + 1 == distinct["multiplicity"]).all(), \
        "a run is a block of consecutive positions"
    return distinct.reset_index(drop=True)


def distinct_steps(distinct: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """The steps between consecutive distinct states, each joined to the one clean step it is.

    Args:
        distinct: The output of `collapse_exact_repeats`.
        steps: The clean steps table (`stream_id`, `pos` = the target's clean position, `source_key`,
            `target_key`, `changed` and any other columns, which are carried along).

    Returns:
        One row per distinct step, sorted by (`stream_id`, `dpos`): `dpos` (the target's distinct position) and
        every column of the clean step, whose `pos` is the target's first clean position.

    Raises:
        AssertionError: If a distinct step is not one changed clean step with the same keys.
    """
    target = distinct[distinct["dpos"] > 0]
    source = distinct.set_index(["stream_id", "dpos"]).loc[list(zip(target["stream_id"], target["dpos"] - 1))]
    assert (source["last_pos"].to_numpy() == target["first_pos"].to_numpy() - 1).all(), "runs are adjacent"
    joined = pd.DataFrame({"stream_id": target["stream_id"].to_numpy(), "pos": target["first_pos"].to_numpy(),
                           "dpos": target["dpos"].to_numpy(), "expected_source": source["last_key"].to_numpy(),
                           "expected_target": target["first_key"].to_numpy()})
    out = joined.merge(steps, on=["stream_id", "pos"], how="left", validate="one_to_one")
    assert out["source_key"].notna().all(), "every distinct step has its clean step"
    assert (out["source_key"] == out["expected_source"]).all() and (out["target_key"] == out["expected_target"]).all(), \
        "a distinct step keeps the keys of its clean step"
    assert out["changed"].all(), "a distinct step changes the text"
    out = out.drop(columns=["expected_source", "expected_target"])
    first = ["stream_id", "dpos", "pos"]
    return out[first + [c for c in out.columns if c not in first]].sort_values(["stream_id", "dpos"]).reset_index(drop=True)


def change_size(old: str, new: str) -> tuple[int, int, int]:
    """The size of one change, under the evaluation's line diff (difflib over split_lines, autojunk off).

    Args:
        old: The text before.
        new: The text after.

    Returns:
        (line work, changed blocks, changed characters). Line work is removed plus added lines, as
        nep_eval.diffs.line_work. A block is one non-equal opcode, as nep_data.edits.changed_blocks. Changed
        characters are the characters of the removed and added lines, line ends included: a coarse size that
        does not credit a one-character fix inside a long line as small.
    """
    old_lines, new_lines = split_lines(old), split_lines(new)
    work = blocks = chars = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        work += (i2 - i1) + (j2 - j1)
        blocks += 1
        chars += sum(len(line) for line in old_lines[i1:i2]) + sum(len(line) for line in new_lines[j1:j2])
    return work, blocks, chars


def token_hashes(text: str, grammar: str, placeholders: list[str]) -> tuple[str, str]:
    """Hashes of a text's syntax tree and tokens, with and without comments (nep_data.formatting's token rule).

    Redaction tags are neutralised and line endings normalised first, as in the exploratory round, so that
    neither creates parse errors or token differences of its own.

    Args:
        text: The state's text.
        grammar: "python", "javascript" or "typescript".
        placeholders: The redaction tags of the dataset.

    Returns:
        (hash with comments, hash without comments).
    """
    data = normalize_line_endings(neutralize_placeholders(text, placeholders))
    return token_fingerprints(parse(data, grammar), data.encode("utf-8"))


def presentation_class(source: tuple[str, str], target: tuple[str, str]) -> str:
    """Classifies a step by its token hashes.

    Args:
        source: token_hashes of the state before.
        target: token_hashes of the state after, under the same grammar.

    Returns:
        "tokens_equal" when the tokens, comments included, are equal (only layout changed: whitespace between
        tokens, line wrapping, line endings); "comment_only" when they differ but are equal without comments;
        "content" otherwise.
    """
    if source[0] == target[0]:
        return "tokens_equal"
    return "comment_only" if source[1] == target[1] else "content"


def session_ids(distinct: pd.DataFrame, steps: pd.DataFrame, valley_s: float) -> pd.Series:
    """Numbers each distinct state by the pauses at or above the gap valley so far in its stream.

    A pause is a clean step whose gap is at least `valley_s`. A distinct state's session is the number of pauses
    at clean positions up to its first capture. A pause between two identical captures (inside a run) therefore
    puts the next distinct state in a new session. Sessions describe temporal structure; they never end
    follow-up.

    Args:
        distinct: The output of `collapse_exact_repeats`.
        steps: The clean steps table (`stream_id`, `pos`, `gap_s`).
        valley_s: The pause threshold in seconds.

    Returns:
        One integer per row of `distinct`, aligned with it.
    """
    pauses = steps.loc[steps["gap_s"] >= valley_s]
    pause_positions = pauses.groupby("stream_id")["pos"].apply(sorted).to_dict()
    counts = [bisect_right(pause_positions.get(stream, []), first)
              for stream, first in zip(distinct["stream_id"], distinct["first_pos"])]
    return pd.Series(counts, index=distinct.index, name="session_id")


def returns_to_earlier(distinct: pd.DataFrame) -> pd.Series:
    """Whether each distinct state's text equals that of an earlier distinct state of its stream.

    Consecutive distinct states differ by construction, so an equal earlier state is at least two back: this
    marks the end of an A → B → A return.

    Args:
        distinct: The output of `collapse_exact_repeats`, sorted by (`stream_id`, `dpos`).

    Returns:
        A boolean Series aligned with `distinct`.
    """
    digest = distinct["text"].map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    return pd.Series(pd.DataFrame({"s": distinct["stream_id"], "h": digest}).duplicated(keep="first").to_numpy(),
                     index=distinct.index, name="returns_to_earlier")


def net_work_keep(texts: list[str], threshold: int) -> list[bool]:
    """Which distinct states of one stream are work states (protocol DR-04b).

    The first state is kept. A later state is kept once its net line work from the last kept state reaches the
    threshold. The net change is used, not the work along the path, so rewriting the same lines again and again
    does not build up to a work step, and an excursion that returns before reaching the threshold stays inside one
    step. Whether a state is kept depends only on it and earlier states.

    Args:
        texts: The stream's distinct states, in order.
        threshold: L, the least number of changed lines (removed + added, `nep_eval.diffs.line_work`) between two
            consecutive work states.

    Returns:
        One flag per state, aligned with `texts`.
    """
    assert threshold >= 1, "L counts changed lines, so it is at least 1"
    keep, last_kept = [], None
    for text in texts:
        kept = last_kept is None or line_work(last_kept, text) >= threshold
        keep.append(kept)
        if kept:
            last_kept = text
    return keep
