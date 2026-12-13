"""Prediction policies: simulated models that act on latent edit units.

A policy reads the trajectory's latent future, because that is how model skill
is simulated (a skilled policy "knows" more of what the developer does next).
The metrics never see any of this: they get the rendered predicted text only.

All policies draw from the same per-example uniforms (one generator per
purpose, see seeding). A unit is included when its uniform is below the
policy's probability, so raising a probability only ever adds units, and two
policies differ only where their settings differ (common random numbers).

Policy names follow docs/metric-definitions.md, section 6.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import poisson

from nep_assess.simulation.codegen import insert_gaps, overlaps, unique_lines
from nep_assess.simulation.developer import Scenario, SimTrajectory
from nep_assess.simulation.seeding import (
    ABSTAIN, CORRUPT, FUTURE, HALLUCINATE_COUNT, HALLUCINATE_SITE, HALLUCINATE_TEXT, INVALID,
    MODEL, NEXT, WRONG_SITE, WRONG_SITE_SITE, name_code, rng_for,
)
from nep_assess.simulation.units import CORRUPTED, EditUnit, LatentState, render, status

SYNTHETIC_ID_START = 1_000_000  # ids of units that only a prediction contains
MAX_SYNTHETIC = 64  # length of the site and count uniform arrays per example


@dataclass(frozen=True)
class PolicySpec:
    """Settings of one prediction policy.

    Attributes:
        name: Policy name; it is not part of any seed.
        p_next: Probability of including each eligible next-step change.
        next_filter: Which next-step changes are eligible: "all", "stable"
            (still in place through offset stable_k) or "transient" (undone
            before stable_k). A change whose fate is not observed is
            eligible for neither filter.
        stable_k: The k of the stable and transient filters.
        p_next_transient: Probability of including an eligible next-step
            change that the developer undoes before stable_k (its fate must
            be observed). None means p_next. When set, p_next applies to the
            other next-step changes: lasting ones and those whose fate is not
            yet observed. This separates a model's recall of lasting edits
            from its recall of edits that are soon undone (notebook 10).
        p_future: Probability of including each eligible future change.
        future_offsets: Offsets j >= 2. A change is eligible when its unit
            first changes at offset j and then stays for future_k snapshots.
        future_k: Snapshots a future change must stay to be eligible.
        hallucinations: Mean number (Poisson) of invented insert units.
        p_wrong_site: Probability that an included insert is moved to a free gap.
        p_corrupt: Probability that an included change with new lines uses
            the corrupted variant (one line changed).
        repeat_last: Add a copy of every unit that the step into the anchor
            added, right after it.
        p_abstain: Probability of returning the anchor unchanged.
        invalid_rate: Probability of an invalid output (None).
        invalid_mode: "random", or "on_miss": the invalid draw applies only
            when the prediction's latent state differs from y_1's, so the
            missing outputs are the wrong ones (informative missingness).
    """

    name: str
    p_next: float = 0.0
    next_filter: str = "all"
    stable_k: int = 2
    p_next_transient: float | None = None
    p_future: float = 0.0
    future_offsets: tuple[int, ...] = ()
    future_k: int = 2
    hallucinations: float = 0.0
    p_wrong_site: float = 0.0
    p_corrupt: float = 0.0
    repeat_last: bool = False
    p_abstain: float = 0.0
    invalid_rate: float = 0.0
    invalid_mode: str = "random"

    def __post_init__(self) -> None:
        assert self.next_filter in ("all", "stable", "transient"), self.next_filter
        assert self.invalid_mode in ("random", "on_miss"), self.invalid_mode
        assert all(j >= 2 for j in self.future_offsets), "future offsets start at 2"
        transient = self.p_next if self.p_next_transient is None else self.p_next_transient
        for p in (self.p_next, transient, self.p_future, self.p_wrong_site, self.p_corrupt,
                  self.p_abstain, self.invalid_rate):
            assert 0.0 <= p <= 1.0, f"{self.name}: probability {p} outside [0, 1]"


def realistic(theta: float, future_scale: float = 0.5, max_hallucinations: float = 1.0,
              max_wrong_site: float = 0.3, max_corrupt: float = 0.3) -> PolicySpec:
    """realistic(theta): more true next and future units, and fewer errors, as theta rises."""
    assert 0.0 <= theta <= 1.0
    return PolicySpec(
        name=f"realistic({theta:g})", p_next=theta, p_future=theta * future_scale,
        future_offsets=(2, 3), hallucinations=(1 - theta) * max_hallucinations,
        p_wrong_site=(1 - theta) * max_wrong_site, p_corrupt=(1 - theta) * max_corrupt,
    )


PRESETS: dict[str, PolicySpec] = {
    "no_change": PolicySpec("no_change"),
    "next_oracle": PolicySpec("next_oracle", p_next=1.0),
    "stable_oracle": PolicySpec("stable_oracle", p_next=1.0, next_filter="stable"),
    "transient_chaser": PolicySpec("transient_chaser", p_next=1.0, next_filter="transient"),
    "anticipator_2": PolicySpec("anticipator_2", p_future=1.0, future_offsets=(2,)),
    "hallucinator": PolicySpec("hallucinator", hallucinations=1.0),
    "over_editor": PolicySpec("over_editor", p_next=1.0, hallucinations=2.0),
    "wrong_site": PolicySpec("wrong_site", p_next=1.0, p_wrong_site=1.0),
    "partial_content": PolicySpec("partial_content", p_next=1.0, p_corrupt=1.0),
    "repeat_last": PolicySpec("repeat_last", repeat_last=True),
    "abstainer": PolicySpec("abstainer", p_next=1.0, p_abstain=0.5),
}


def policy(name: str, **overrides: object) -> PolicySpec:
    """A preset by name ("realistic(0.6)" is allowed), with optional field overrides."""
    if name.startswith("realistic(") and name.endswith(")"):
        spec = realistic(float(name[len("realistic("):-1]))
    else:
        assert name in PRESETS, f"unknown policy {name!r}; presets: {sorted(PRESETS)}"
        spec = PRESETS[name]
    return replace(spec, **overrides) if overrides else spec


@dataclass(frozen=True)
class Change:
    """One latent change of a prediction, relative to the anchor.

    Attributes:
        unit: The unit changed (a trajectory unit or a synthetic one).
        before: The unit's variant in the anchor, or None when inactive.
        after: The unit's variant in the prediction, or None when inactive.
        kind: Why the policy made it: "next", "future", "hallucinated",
            "wrong_site" or "repeat".
        corrupted: True when the corrupted variant was used.
        matches_next: True when the change equals a next-step change exactly.
    """

    unit: EditUnit
    before: int | None
    after: int | None
    kind: str
    corrupted: bool
    matches_next: bool


@dataclass(frozen=True)
class Prediction:
    """A policy's output for one anchor: text (None when invalid) and its latent changes."""

    text: str | None
    changes: tuple[Change, ...]
    abstained: bool


def unit_changes(traj: SimTrajectory, a: int, b: int) -> list[tuple[int, int | None, int | None]]:
    """The units whose status differs between states a and b: (unit id, before, after)."""
    out = []
    for unit_id in sorted(traj.units):
        before, after = status(traj.states[a], unit_id), status(traj.states[b], unit_id)
        if before != after:
            out.append((unit_id, before, after))
    return out


def stays(traj: SimTrajectory, unit_id: int, variant: int | None, first: int, last: int) -> bool:
    """True when the unit has this status at every state index first..last."""
    return all(status(traj.states[i], unit_id) == variant for i in range(first, last + 1))


def free_insert_gaps(traj: SimTrajectory) -> list[int]:
    """Insert gaps outside every trajectory unit's footprint, in base order."""
    used = [u.footprint for u in traj.units.values()]
    return [g for g in insert_gaps(traj.base) if not overlaps((g, g), used)]


def pick_gaps(pool: list[int], uniforms: np.ndarray, n: int) -> list[int]:
    """Takes n gaps from the pool without replacement, the i-th chosen by uniforms[i]."""
    assert n <= len(pool), f"only {len(pool)} free gaps for {n} synthetic units"
    assert n <= len(uniforms), f"more than {len(uniforms)} synthetic units"
    picked = []
    for i in range(n):
        picked.append(pool.pop(int(uniforms[i] * len(pool))))
    return picked


def predict(spec: PolicySpec, traj: SimTrajectory, a: int, scenario: Scenario,
            root_seed: int, replicate: int) -> Prediction:
    """Predicts the state after anchor a of a trajectory.

    Steps: choose next-step and future changes, move or corrupt some, add
    repeated copies and invented units, render, then apply abstention and
    invalidity. The draws of each step come from that step's own generator.
    """
    keys = (name_code(scenario.name), replicate, traj.developer, traj.trajectory, a)

    def uniforms(purpose: int, n: int) -> np.ndarray:
        return rng_for(root_seed, MODEL, *keys, purpose).random(n)

    n_units = len(traj.units)
    last = len(traj.states) - 1  # index of y_F
    anchor_state = traj.states[a]
    next_set = set(unit_changes(traj, a, a + 1))

    chosen: list[tuple[int, int | None, int | None, str]] = []
    u_next = uniforms(NEXT, n_units)
    for unit_id, before, after in sorted(next_set):
        k_end = a + spec.stable_k
        observed = k_end <= last  # the change's fate within k is observed
        undone = observed and not stays(traj, unit_id, after, a + 1, k_end)
        if spec.next_filter == "all":
            eligible = True
        elif not observed:
            eligible = False
        else:
            eligible = undone if spec.next_filter == "transient" else not undone
        p = spec.p_next
        if undone and spec.p_next_transient is not None:
            p = spec.p_next_transient
        # The same uniform serves both probabilities, so common random numbers hold.
        if eligible and u_next[unit_id] < p:
            chosen.append((unit_id, before, after, "next"))
    u_future = uniforms(FUTURE, n_units)
    for j in spec.future_offsets:
        if a + j + spec.future_k - 1 > last:
            continue
        for unit_id, before, after in unit_changes(traj, a, a + j):
            first_here = stays(traj, unit_id, before, a, a + j - 1)
            lasting = stays(traj, unit_id, after, a + j, a + j + spec.future_k - 1)
            if first_here and lasting and u_future[unit_id] < spec.p_future:
                chosen.append((unit_id, before, after, "future"))

    units = dict(traj.units)
    pool = free_insert_gaps(traj)
    changes: list[Change] = []
    synthetic = SYNTHETIC_ID_START

    # Invented units take their gaps first, so their sites do not depend on p_wrong_site.
    n_invented = int(poisson.ppf(uniforms(HALLUCINATE_COUNT, 1)[0], spec.hallucinations))
    invented_gaps = pick_gaps(pool, uniforms(HALLUCINATE_SITE, MAX_SYNTHETIC), n_invented)

    u_corrupt = uniforms(CORRUPT, n_units)
    u_wrong = uniforms(WRONG_SITE, n_units)
    wrong_gap_uniforms = uniforms(WRONG_SITE_SITE, MAX_SYNTHETIC)
    n_moved = 0
    for unit_id, before, after, kind in chosen:
        unit = traj.units[unit_id]
        corrupted = after is not None and unit.op != "delete" and u_corrupt[unit_id] < spec.p_corrupt
        new_after = CORRUPTED if corrupted else after
        moved = unit.op == "insert" and before is None and u_wrong[unit_id] < spec.p_wrong_site
        if moved:
            gap = pick_gaps(pool, wrong_gap_uniforms[n_moved:], 1)[0]
            n_moved += 1
            copy = EditUnit(synthetic, "insert", gap, gap, (), unit.variants, "wrong_site")
            units[copy.unit_id] = copy
            synthetic += 1
            changes.append(Change(copy, None, new_after, "wrong_site", corrupted, False))
        else:
            exact = (unit_id, before, new_after) in next_set
            changes.append(Change(unit, before, new_after, kind, corrupted, exact))

    if spec.repeat_last and a >= 1:
        for unit_id, before, after in unit_changes(traj, a - 1, a):
            unit = traj.units[unit_id]
            if before is None and after is not None and unit.op != "delete":
                copy = EditUnit(synthetic, "insert", unit.end, unit.end, (), unit.variants,
                                "repeat")
                units[copy.unit_id] = copy
                synthetic += 1
                changes.append(Change(copy, None, after, "repeat", False, False))

    text_rng = rng_for(root_seed, MODEL, *keys, HALLUCINATE_TEXT)
    for gap in invented_gaps:
        size = int(text_rng.geometric(1 / scenario.edit_size_mean))
        lines = unique_lines(text_rng, size, scenario.code)
        invented = EditUnit(synthetic, "insert", gap, gap, (), (lines,), "hallucinated")
        units[invented.unit_id] = invented
        synthetic += 1
        changes.append(Change(invented, None, 0, "hallucinated", False, False))

    abstained = bool(uniforms(ABSTAIN, 1)[0] < spec.p_abstain)
    if abstained:
        changes = []
    predicted_state: dict[int, int] = dict(anchor_state)
    for change in changes:
        if change.after is None:
            predicted_state.pop(change.unit.unit_id, None)
        else:
            predicted_state[change.unit.unit_id] = change.after
    predicted: LatentState = frozenset(predicted_state.items())
    text, _ = render(traj.base.lines, units, predicted)

    u_invalid = uniforms(INVALID, 1)[0]
    miss = predicted != traj.states[a + 1]
    if spec.invalid_mode == "on_miss":
        invalid = miss and u_invalid < spec.invalid_rate
    else:
        invalid = u_invalid < spec.invalid_rate
    return Prediction(None if invalid else text, tuple(changes), abstained)
