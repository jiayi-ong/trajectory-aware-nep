"""Nuisance and capture transforms of one example (P4 and P7).

Each transform takes a MetricInput and returns a changed copy; the prediction
is never re-drawn, so original and transformed examples are paired.

Nuisance transforms (P4) leave the developer's edits and the prediction's
edits the same, so an anchor-relative metric should not move:
    shift            unrelated code prepended to every state (all line numbers move)
    add_scaffold     unrelated unchanged code appended to every state
    unrelated_edit   unrelated code appended to the futures from offset 2 on

Capture transforms (P7) change how often snapshots were taken, not what was
written. y_1 is never touched, so immediate metrics stay fixed and any change
comes from the temporal clock:
    duplicate_snapshots  after each y_h, an identical copy with probability rate
    drop_snapshots       each y_h with 2 <= h < F removed with probability rate
"""

from dataclasses import replace

import numpy as np

from nep_assess.simulation.codegen import CodeStyle, statement
from nep_eval.metrics.base import MetricInput


def unrelated_function(rng: np.random.Generator, n_lines: int, name: str) -> str:
    """A function of n_lines statements, as text ending in a newline."""
    style = CodeStyle(generic_line_rate=0.0)
    body = [statement(rng, style.generic_line_rate) for _ in range(n_lines)]
    return "".join(line + "\n" for line in [f"def {name}(value, total):", *body, "    return value"])


def shift(item: MetricInput, prefix: str) -> MetricInput:
    """Prepends prefix (text ending in a newline) to the anchor, prediction and futures."""
    return replace(
        item, current=prefix + item.current,
        predicted=None if item.predicted is None else prefix + item.predicted,
        futures=tuple(prefix + y for y in item.futures))


def add_scaffold(item: MetricInput, suffix: str) -> MetricInput:
    """Appends unchanged code to the anchor, prediction and futures."""
    return replace(
        item, current=item.current + suffix,
        predicted=None if item.predicted is None else item.predicted + suffix,
        futures=tuple(y + suffix for y in item.futures))


def unrelated_edit(item: MetricInput, suffix: str, from_offset: int = 2) -> MetricInput:
    """Appends unrelated code to the futures y_h with h >= from_offset only."""
    assert from_offset >= 2, "y_1 stays fixed so that the immediate target is unchanged"
    futures = tuple(y + suffix if h >= from_offset else y
                    for h, y in enumerate(item.futures, start=1))
    return replace(item, futures=futures)


def duplicate_snapshots(item: MetricInput, rate: float, uniforms: np.ndarray) -> MetricInput:
    """After each y_h, inserts an identical copy when uniforms[h - 1] < rate.

    Shared uniforms make the result monotone in rate: a higher rate only adds copies.
    """
    assert len(uniforms) >= len(item.futures)
    futures: list[str] = []
    for h, y in enumerate(item.futures, start=1):
        futures.append(y)
        if uniforms[h - 1] < rate:
            futures.append(y)
    return replace(item, futures=tuple(futures))


def drop_snapshots(item: MetricInput, rate: float, uniforms: np.ndarray) -> MetricInput:
    """Removes y_h for 2 <= h < F when uniforms[h - 1] < rate; y_1 and y_F stay.

    Dropping a snapshot merges two transitions into one.
    """
    assert len(uniforms) >= len(item.futures)
    last = len(item.futures)
    futures = tuple(y for h, y in enumerate(item.futures, start=1)
                    if h in (1, last) or uniforms[h - 1] >= rate)
    return replace(item, futures=futures)
