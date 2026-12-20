"""The developer process: developers, their trajectories and the edit events of each step.

Hierarchy (nep-evaluation 3: anchors of one developer are not independent):

- A developer has random effects: each event probability is multiplied by a
  Gamma(mean 1, coefficient of variation = developer_heterogeneity) factor,
  then renormalized. Some developers roll back more, some explore more.
- A developer has 1 + Poisson(trajectories_per_developer - 1) trajectories.
- A trajectory has T snapshots y_0 .. y_{T-1}, with T drawn from a rounded
  log-normal (median length_median) truncated to [2, length_cap].
- At each step the transient units whose lifetime ends are removed, then one
  event is drawn:
    add_planned    a new lasting unit
    add_transient  a new unit removed again after a Geometric lifetime
    rollback       an active planned unit is removed
    restore        a rolled-back unit comes back as first written
    modify         one line of an active unit is changed (variant 1)
    idle           nothing changes (a duplicate capture)
  Events that are impossible in the current state (rollback with no active
  planned unit, ...) are dropped and the others renormalized.
"""

from dataclasses import dataclass, field

import numpy as np

from nep_assess.simulation.codegen import (
    BaseFile, CodeStyle, free_spans, generate_base, unique_lines, variants_of,
)
from nep_assess.simulation.seeding import CODE, DATA, name_code, rng_for
from nep_assess.simulation.units import MODIFIED, ORIGINAL, EditUnit, LatentState, render

EVENTS = ("add_planned", "add_transient", "rollback", "restore", "modify", "idle")


@dataclass(frozen=True)
class Scenario:
    """Settings of one simulated development scenario.

    Attributes:
        name: Scenario name; part of every seed.
        event_probs: Base probability of each event in EVENTS; must sum to 1.
        transient_mean_life: Mean snapshots a transient unit stays (>= 1).
        op_mix: Probabilities of insert, replace and delete for a new unit.
        edit_size_mean: Mean lines per unit (Geometric, at least 1).
        length_median: Median snapshots per trajectory.
        length_sigma: Log-normal sigma of the trajectory length.
        length_cap: Largest trajectory length.
        trajectories_per_developer: Mean trajectories per developer.
        developer_heterogeneity: Coefficient of variation of the developer
            multipliers on event probabilities (0 = identical developers).
        code: Settings of the generated code.
    """

    name: str
    event_probs: dict[str, float] = field(default_factory=lambda: {
        "add_planned": 0.5, "add_transient": 0.2, "rollback": 0.07, "restore": 0.03,
        "modify": 0.05, "idle": 0.15})
    transient_mean_life: float = 1.5
    op_mix: dict[str, float] = field(default_factory=lambda: {
        "insert": 0.55, "replace": 0.25, "delete": 0.2})
    edit_size_mean: float = 2.0
    length_median: float = 4.0
    length_sigma: float = 1.37
    length_cap: int = 25
    trajectories_per_developer: float = 5.0
    developer_heterogeneity: float = 0.5
    code: CodeStyle = CodeStyle()

    def __post_init__(self) -> None:
        assert set(self.event_probs) == set(EVENTS), f"event_probs needs exactly {EVENTS}"
        assert abs(sum(self.event_probs.values()) - 1) < 1e-9, "event_probs must sum to 1"
        assert set(self.op_mix) == {"insert", "replace", "delete"}
        assert abs(sum(self.op_mix.values()) - 1) < 1e-9, "op_mix must sum to 1"
        assert self.transient_mean_life >= 1 and self.edit_size_mean >= 1
        assert 2 <= self.length_median <= self.length_cap


@dataclass(frozen=True)
class SimTrajectory:
    """One simulated trajectory with its latent truth.

    Attributes:
        developer: Developer index.
        trajectory: Trajectory index within the developer.
        developer_id: e.g. "d007".
        trajectory_id: e.g. "d007-t02".
        base: The base file.
        units: Every trajectory unit, by id.
        states: Latent states y_0 .. y_{T-1}.
        texts: Rendered states.
        events: The event drawn at each step (len T - 1).
    """

    developer: int
    trajectory: int
    developer_id: str
    trajectory_id: str
    base: BaseFile
    units: dict[int, EditUnit]
    states: tuple[LatentState, ...]
    texts: tuple[str, ...]
    events: tuple[str, ...]


def developer_event_probs(scenario: Scenario, rng: np.random.Generator) -> dict[str, float]:
    """The scenario's event probabilities times this developer's random multipliers."""
    cv = scenario.developer_heterogeneity
    raw = {}
    for event in EVENTS:
        multiplier = rng.gamma(1 / cv**2, cv**2) if cv > 0 else 1.0
        raw[event] = scenario.event_probs[event] * multiplier
    total = sum(raw.values())
    return {event: p / total for event, p in raw.items()}


def trajectory_length(scenario: Scenario, rng: np.random.Generator) -> int:
    """T, a rounded log-normal length truncated to [2, length_cap]."""
    draw = np.exp(rng.normal(np.log(scenario.length_median), scenario.length_sigma))
    return int(min(max(round(draw), 2), scenario.length_cap))


def new_unit(unit_id: int, origin: str, scenario: Scenario, base: BaseFile,
             used: list[tuple[int, int]], data_rng: np.random.Generator,
             code_rng: np.random.Generator) -> EditUnit:
    """Draws a unit's operation, size and free site (DATA), and its lines (CODE)."""
    ops = list(scenario.op_mix)
    op = str(data_rng.choice(ops, p=[scenario.op_mix[o] for o in ops]))
    size = int(data_rng.geometric(1 / scenario.edit_size_mean))
    sites = free_spans(base, op, size, used)
    while not sites and size > 1:
        size -= 1
        sites = free_spans(base, op, size, used)
    assert sites, f"no free site for a {op} unit; raise CodeStyle.functions_per_step"
    start, end = sites[int(data_rng.integers(0, len(sites)))]
    old_lines = base.lines[start:end]
    if op == "delete":
        variants: tuple[tuple[str, ...], ...] = ((),)
    else:
        new_lines = unique_lines(code_rng, size, scenario.code, avoid=old_lines)
        variants = variants_of(code_rng, new_lines)
    return EditUnit(unit_id, op, start, end, old_lines, variants, origin)


def simulate_trajectory(scenario: Scenario, root_seed: int, replicate: int, developer: int,
                        trajectory: int, event_probs: dict[str, float]) -> SimTrajectory:
    """Simulates one trajectory: its base file, units and latent states."""
    keys = (name_code(scenario.name), replicate, developer, trajectory)
    data_rng = rng_for(root_seed, DATA, *keys)
    code_rng = rng_for(root_seed, CODE, *keys)
    n_snapshots = trajectory_length(scenario, data_rng)
    base = generate_base(code_rng, scenario.code, n_snapshots)

    units: dict[int, EditUnit] = {}
    active: dict[int, int] = {}  # unit id -> variant
    expiry: dict[int, int] = {}  # transient unit id -> step at which it is removed
    rolled_back: list[int] = []
    states = [frozenset()]
    events: list[str] = []
    for step in range(1, n_snapshots):
        for unit_id in [u for u, t in expiry.items() if t == step]:
            active.pop(unit_id, None)
            del expiry[unit_id]
        planned_active = [u for u in active if units[u].origin == "planned"]
        modifiable = [u for u, v in active.items() if v == ORIGINAL and units[u].op != "delete"]
        feasible = {
            "add_planned": True, "add_transient": True, "idle": True,
            "rollback": bool(planned_active), "restore": bool(rolled_back),
            "modify": bool(modifiable),
        }
        names = [e for e in EVENTS if feasible[e]]
        weights = np.array([event_probs[e] for e in names])
        event = str(data_rng.choice(names, p=weights / weights.sum()))
        if event in ("add_planned", "add_transient"):
            origin = "planned" if event == "add_planned" else "transient"
            unit_id = len(units)
            used = [u.footprint for u in units.values()]
            units[unit_id] = new_unit(unit_id, origin, scenario, base, used, data_rng, code_rng)
            active[unit_id] = ORIGINAL
            if origin == "transient":
                expiry[unit_id] = step + int(data_rng.geometric(1 / scenario.transient_mean_life))
        elif event == "rollback":
            unit_id = planned_active[int(data_rng.integers(0, len(planned_active)))]
            del active[unit_id]
            rolled_back.append(unit_id)
        elif event == "restore":
            unit_id = rolled_back.pop(int(data_rng.integers(0, len(rolled_back))))
            active[unit_id] = ORIGINAL
        elif event == "modify":
            active[modifiable[int(data_rng.integers(0, len(modifiable)))]] = MODIFIED
        states.append(frozenset(active.items()))
        events.append(event)

    texts = tuple(render(base.lines, units, state)[0] for state in states)
    developer_id = f"d{developer:03d}"
    return SimTrajectory(developer, trajectory, developer_id, f"{developer_id}-t{trajectory:02d}",
                         base, units, tuple(states), texts, tuple(events))


def simulate_developer(scenario: Scenario, root_seed: int, replicate: int,
                       developer: int) -> list[SimTrajectory]:
    """Simulates all trajectories of one developer."""
    rng = rng_for(root_seed, DATA, name_code(scenario.name), replicate, developer)
    event_probs = developer_event_probs(scenario, rng)
    n_trajectories = 1 + int(rng.poisson(scenario.trajectories_per_developer - 1))
    return [simulate_trajectory(scenario, root_seed, replicate, developer, t, event_probs)
            for t in range(n_trajectories)]
