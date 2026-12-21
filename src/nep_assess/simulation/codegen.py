"""Procedurally generated Python-like code: base files, unit lines and edit sites.

The code only needs to look like code to a line diff: indented statements
built from a small vocabulary. It is not meant to run. Two settings matter
for the metrics:

- generic_line_rate: the share of generated lines drawn from a few generic
  lines (`    return result`, `    print(result)`, ...). Repeated text is the
  main stress for line alignment (retention_v1), so the `repeated_text`
  scenario raises it.
- the number and length of functions, which bound how many disjoint edit
  sites a file offers.
"""

from dataclasses import dataclass

import numpy as np

VERBS = ("load", "parse", "compute", "update", "render", "validate", "merge", "build", "fetch",
         "score")
NOUNS = ("config", "record", "price", "batch", "user", "token", "report", "cache", "path",
         "event")
NAMES = ("value", "total", "count", "items", "result", "index", "name", "data", "limit",
         "offset", "scale", "window")
CALLS = ("len", "sum", "max", "min", "sorted", "str", "int", "abs", "round")
KEYS = ("id", "size", "mode", "kind", "step", "rate")
WORDS = ("check", "fix", "tune", "retry", "guard", "note")
GENERIC_LINES = ("    return result", "    print(result)", "    pass", "    result = None",
                 "    count += 1")


@dataclass(frozen=True)
class CodeStyle:
    """Settings of the generated code.

    Attributes:
        min_functions: Functions in every base file.
        functions_per_step: Extra functions per snapshot of the trajectory,
            so long trajectories have room for all their edit units.
        body_lines: Inclusive range of statements per function body,
            including its final return line.
        generic_line_rate: Probability that a generated line is generic.
    """

    min_functions: int = 3
    functions_per_step: float = 0.5
    body_lines: tuple[int, int] = (6, 10)
    generic_line_rate: float = 0.1


@dataclass(frozen=True)
class BaseFile:
    """A generated base file.

    Attributes:
        lines: The file's lines, without line ends.
        bodies: For each function, the base line range [start, end) of its
            body statements. The last body line is the return line.
    """

    lines: tuple[str, ...]
    bodies: tuple[tuple[int, int], ...]


def statement(rng: np.random.Generator, generic_line_rate: float) -> str:
    """One indented statement, generic with probability generic_line_rate."""
    if rng.random() < generic_line_rate:
        return str(rng.choice(GENERIC_LINES))
    a, b = rng.choice(NAMES, size=2, replace=False)
    n = int(rng.integers(1, 100))
    template = int(rng.integers(0, 6))
    if template == 0:
        return f"    {a} = {b} {rng.choice(['+', '-', '*', '//'])} {n}"
    if template == 1:
        return f"    {a} = {rng.choice(CALLS)}({b})"
    if template == 2:
        return f'    {a} = {b}.get("{rng.choice(KEYS)}", {n})'
    if template == 3:
        return f"    if {a} > {n}: {a} = {n}"
    if template == 4:
        return f"    {a}.append({b})"
    return f'    log.debug("{a}=%s", {a})'


def generate_base(rng: np.random.Generator, style: CodeStyle, n_snapshots: int) -> BaseFile:
    """Generates a base file with enough functions for a trajectory of n_snapshots."""
    n_functions = style.min_functions + int(np.ceil(style.functions_per_step * n_snapshots))
    lines: list[str] = []
    bodies: list[tuple[int, int]] = []
    for f in range(n_functions):
        if f > 0:
            lines.extend(["", ""])
        a, b = rng.choice(NAMES, size=2, replace=False)
        verb, noun = rng.choice(VERBS), rng.choice(NOUNS)
        lines.append(f"def {verb}_{noun}_{f}({a}, {b}):")
        lines.append(f'    """{str(verb).capitalize()} the {noun}."""')
        n_body = int(rng.integers(style.body_lines[0], style.body_lines[1] + 1))
        start = len(lines)
        lines.extend(statement(rng, style.generic_line_rate) for _ in range(n_body - 1))
        lines.append(f"    return {a}")
        bodies.append((start, len(lines)))
    return BaseFile(tuple(lines), tuple(bodies))


def unique_lines(rng: np.random.Generator, n: int, style: CodeStyle,
                 avoid: tuple[str, ...] = ()) -> tuple[str, ...]:
    """n distinct statements, none equal to a line in `avoid`.

    Distinct lines keep the latent truth unambiguous: a unit's own lines can
    be told apart by their text.
    """
    out: list[str] = []
    for _ in range(1000 * n):
        line = statement(rng, style.generic_line_rate)
        if line not in out and line not in avoid:
            out.append(line)
        if len(out) == n:
            return tuple(out)
    raise AssertionError(f"could not draw {n} distinct lines; the vocabulary is too small")


def changed_line(rng: np.random.Generator, line: str, avoid: tuple[str, ...]) -> str:
    """A partial edit of one line: a number is changed, or else a comment is appended."""
    for _ in range(100):
        digits = [i for i, ch in enumerate(line) if ch.isdigit()]
        if digits:
            i = digits[0]
            j = i
            while j < len(line) and line[j].isdigit():
                j += 1
            new = f"{line[:i]}{int(rng.integers(100, 1000))}{line[j:]}"
        else:
            new = f"{line}  # {rng.choice(WORDS)} {int(rng.integers(1, 100))}"
        if new != line and new not in avoid:
            return new
    raise AssertionError(f"could not change line {line!r}")


def variants_of(rng: np.random.Generator, new_lines: tuple[str, ...]
                ) -> tuple[tuple[str, ...], ...]:
    """Variants 0 (as written), 1 (developer edit) and 2 (model corruption).

    Variants 1 and 2 each change one line of variant 0, by a different edit.
    """
    taken = new_lines
    out = [new_lines]
    for _ in range(2):
        i = int(rng.integers(0, len(new_lines)))
        line = changed_line(rng, new_lines[i], taken)
        taken = taken + (line,)
        out.append(new_lines[:i] + (line,) + new_lines[i + 1:])
    return tuple(out)


def insert_gaps(base: BaseFile) -> list[int]:
    """Gaps where an insert may go: before any body statement, never after the return."""
    return [g for start, end in base.bodies for g in range(start, end)]


def overlaps(footprint: tuple[int, int], used: list[tuple[int, int]]) -> bool:
    """True when a footprint shares a gap with any used footprint."""
    lo, hi = footprint
    return any(lo <= u_hi and u_lo <= hi for u_lo, u_hi in used)


def free_spans(base: BaseFile, op: str, size: int, used: list[tuple[int, int]]
               ) -> list[tuple[int, int]]:
    """All (start, end) sites for a new unit whose footprint is free.

    Deletes and replaces cover `size` body lines, never the return line.
    Inserts take one gap.
    """
    if op == "insert":
        return [(g, g) for g in insert_gaps(base) if not overlaps((g, g), used)]
    sites = []
    for start, end in base.bodies:
        for s in range(start, end - 1 - size + 1):
            if not overlaps((s, s + size), used):
                sites.append((s, s + size))
    return sites
