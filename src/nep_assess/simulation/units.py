"""Latent edit units and how a latent state is rendered to file text.

A trajectory is generated as a fixed base file plus a set of edit units. Each
unit is one change at one place of the base file. A latent state says which
units are active, and in which variant. The metrics only ever see the
rendered text; the latent states are the ground truth the metrics are
checked against.

Units never overlap. Their footprints (below) are disjoint, so at least one
untouched base line separates any two trajectory units.
"""

from collections.abc import Mapping
from dataclasses import dataclass

# Variant indices of a unit's new lines. Variant 0 is the unit as first
# written. Variant 1 is the developer's later partial modification (one line
# changed). Variant 2 is a model's corrupted copy (a different line change).
ORIGINAL, MODIFIED, CORRUPTED = 0, 1, 2

# A latent state: the active units, each with its variant.
LatentState = frozenset[tuple[int, int]]


@dataclass(frozen=True)
class EditUnit:
    """One latent change at one place of the base file.

    Attributes:
        unit_id: Id, unique within a trajectory and its predictions.
        op: "insert", "delete" or "replace".
        start: First base line replaced or deleted; the gap for an insert.
        end: One past the last base line replaced or deleted; equals start
            for an insert.
        old_lines: The base lines [start, end) the unit removes.
        variants: New lines for each variant index. Empty for a delete,
            which has no new lines and so no variants beyond ().
        origin: "planned", "transient" (trajectory units) or "hallucinated",
            "wrong_site", "repeat" (units that only a prediction contains).
    """

    unit_id: int
    op: str
    start: int
    end: int
    old_lines: tuple[str, ...]
    variants: tuple[tuple[str, ...], ...]
    origin: str

    def __post_init__(self) -> None:
        assert self.op in ("insert", "delete", "replace"), self.op
        assert (self.op == "insert") == (self.start == self.end), "only inserts are empty spans"
        assert len(self.old_lines) == self.end - self.start
        if self.op == "delete":
            assert self.variants == ((),), "a delete has one empty variant"
        else:
            assert all(len(v) == len(self.variants[0]) > 0 for v in self.variants)

    @property
    def footprint(self) -> tuple[int, int]:
        """The gaps the unit touches, inclusive: an insert touches its gap,
        a span [s, e) touches the gaps s..e."""
        return (self.start, self.end)

    def lines(self, variant: int | None) -> tuple[str, ...]:
        """The lines at the unit's place: base lines when inactive (None), else the variant."""
        return self.old_lines if variant is None else self.variants[variant]


def status(state: LatentState, unit_id: int) -> int | None:
    """The unit's variant in a state, or None when it is inactive."""
    for active_id, variant in state:
        if active_id == unit_id:
            return variant
    return None


def render(
    base: tuple[str, ...], units: Mapping[int, EditUnit], state: LatentState
) -> tuple[str, dict[int, tuple[int, int]]]:
    """Renders a latent state to text, with each unit's line span in the output.

    Inserts at the same gap are written in unit-id order (a repeated copy is
    created with a larger id, so it lands after its original). The base
    lines replaced or deleted by an inactive unit stay in place.

    Args:
        base: The base file's lines, without line ends.
        units: Every unit that may be active, by id.
        state: The active units and their variants.

    Returns:
        (text, positions). positions[unit_id] = (start, end) is the unit's
        line range in the rendered text; start == end for an inactive insert.
    """
    active = dict(state)
    assert set(active) <= set(units), "the state names a unit that is not given"
    inserts: dict[int, list[EditUnit]] = {}
    spans: dict[int, EditUnit] = {}
    for unit in sorted(units.values(), key=lambda u: u.unit_id):
        if unit.op == "insert":
            inserts.setdefault(unit.start, []).append(unit)
        else:
            assert unit.start not in spans, f"two spans start at base line {unit.start}"
            spans[unit.start] = unit
    out: list[str] = []
    positions: dict[int, tuple[int, int]] = {}
    i = 0
    while True:
        for unit in inserts.get(i, []):
            begin = len(out)
            out.extend(unit.lines(active.get(unit.unit_id)))
            positions[unit.unit_id] = (begin, len(out))
        if i == len(base):
            break
        if i in spans:
            unit = spans[i]
            begin = len(out)
            out.extend(unit.lines(active.get(unit.unit_id)))
            positions[unit.unit_id] = (begin, len(out))
            i = unit.end
            continue
        out.append(base[i])
        i += 1
    assert len(positions) == len(units), "a unit was not visited; spans overlap"
    text = "".join(line + "\n" for line in out)
    return text, positions
