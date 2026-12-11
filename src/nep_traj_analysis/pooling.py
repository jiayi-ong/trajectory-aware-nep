"""Pooling several runs into one cumulative sample, each trajectory once (design 6.13, amended 2026-12-10).

The pool stage (stages.run_pool) recomputes every results table on the union
of the samples of all compatible runs up to and including one run. The
results folders cannot simply be merged: their tables are aggregates, from
which a trajectory sampled twice cannot be removed.

Why the existing weights still hold. Each run draws a stratified simple
random sample from the same eligible population, so within a stratum no
trajectory is more likely than another to be in the union of the samples.
The response-adjusted weight w_g = N_h / n_ok,h (statistics.response_weights)
therefore applies to the pooled sample unchanged, with n_ok,h counting each
answered trajectory once.

Why runs must match. Pooled labels are only comparable if every run measured
them the same way, on the same population: the same dataset, eligibility
settings, rule and vocabulary versions, trajectory prompt, model and effort
(COMPATIBILITY_FIELDS). Coverage, seed and budget settings may differ.
"""
import pandas as pd

# Dotted paths into run_metadata.yaml; the trajectory prompt's hash is added by compatibility_key.
COMPATIBILITY_FIELDS = (
    "dataset.version",
    "config.sampling.min_snapshots", "config.sampling.max_trajectory_chars", "config.sampling.strata_edges",
    "versions.validation", "versions.format_rules", "versions.vocabularies",
    "config.llm.trajectory_prompt", "config.llm.model", "config.llm.effort",
)
SELECTION_RULE = ("each trajectory once: the answer of the earliest pooled run whose latest answer is ok; "
                  "without one, the latest run with any answer; without that, the latest run that sampled it")


def _lookup(metadata: dict, dotted: str) -> object:
    """The value at a dotted path such as "config.llm.model"."""
    value = metadata
    for key in dotted.split("."):
        value = value[key]
    return value


def compatibility_key(metadata: dict) -> dict[str, object]:
    """The settings that two runs must share to be pooled, read from a run's metadata."""
    key = {field: _lookup(metadata, field) for field in COMPATIBILITY_FIELDS}
    key["trajectory_prompt_sha256"] = metadata["versions"]["prompts"][metadata["config"]["llm"]["trajectory_prompt"]]
    return key


def select_runs(metadatas: dict[str, dict], through: str) -> tuple[list[str], dict[str, str]]:
    """Chooses the runs to pool: every run up to and including `through` that can be pooled with it.

    Runs are ordered by run ID. A run is skipped, with its reason, if it has
    not finished the annotate stage or differs from `through` in a
    compatibility field. Runs after `through` are not considered at all, so a
    pool does not change when later runs are added.

    Args:
        metadatas: Each run's run_metadata.yaml, by run ID.
        through: The run the pool is named after.

    Returns:
        The pooled run IDs in order, and the skipped run IDs with their reasons.

    Raises:
        FileNotFoundError: If `through` is missing or has not finished annotate.
    """
    if through not in metadatas:
        raise FileNotFoundError(f"no run folder for {through}")
    if "annotate" not in metadatas[through].get("stages", {}):
        raise FileNotFoundError(f"{through} has no annotate results; run the annotate stage first")
    target = compatibility_key(metadatas[through])
    pooled, skipped = [], {}
    for run_id in sorted(r for r in metadatas if r <= through):
        if "annotate" not in metadatas[run_id].get("stages", {}):
            skipped[run_id] = "the annotate stage has not run"
            continue
        key = compatibility_key(metadatas[run_id])
        differing = [field for field in target if key[field] != target[field]]
        if differing:
            skipped[run_id] = f"differs from {through} in {', '.join(differing)}"
            continue
        pooled.append(run_id)
    return pooled, skipped


def choose_sources(sampled_by_run: dict[str, set[str]], latest_by_run: dict[str, dict[str, dict]]) -> dict[str, str]:
    """Chooses, for every group sampled by any run, the run whose answer and rows it keeps.

    The rule is SELECTION_RULE. Keeping the earliest ok answer means that adding
    a run never changes a trajectory already answered in the pool.

    Args:
        sampled_by_run: The sampled group IDs of each run, by run ID.
        latest_by_run: Each run's latest record per group (runner.latest_by_group), by run ID.

    Returns:
        The source run ID of each sampled group.
    """
    runs = sorted(sampled_by_run)
    source = {}
    for group in sorted(set().union(*sampled_by_run.values())):
        samplers = [r for r in runs if group in sampled_by_run[r]]
        answered = [r for r in samplers if group in latest_by_run[r]]
        ok = [r for r in answered if latest_by_run[r][group]["status"] == "ok"]
        source[group] = ok[0] if ok else (answered or samplers)[-1]
    return source


def pool_groups(groups_by_run: dict[str, pd.DataFrame], through: str) -> pd.DataFrame:
    """The population table of the pool: `through`'s, with `sampled` set to the union of the runs' samples.

    inclusion_prob is dropped: the union has no single design probability, and
    no statistic uses it (the weights come from statistics.response_weights).

    Raises:
        ValueError: If a run's group IDs, eligibility or strata differ from `through`'s.
    """
    columns = ["group_id", "eligible", "stratum"]
    base = groups_by_run[through].sort_values("group_id").reset_index(drop=True)
    for run_id, groups in groups_by_run.items():
        other = groups.sort_values("group_id").reset_index(drop=True)
        if not other[columns].equals(base[columns]):
            raise ValueError(f"run {run_id} has a different population (group IDs, eligibility or strata) "
                             f"from {through}; its sample cannot be pooled with it")
    sampled = set().union(*(set(g.loc[g["sampled"].astype(bool), "group_id"]) for g in groups_by_run.values()))
    pooled = groups_by_run[through].drop(columns="inclusion_prob")
    pooled["sampled"] = pooled["group_id"].isin(sampled)
    return pooled


def take_rows(frames_by_run: dict[str, pd.DataFrame], source: dict[str, str]) -> pd.DataFrame:
    """Keeps each group's rows from its source run only, runs in ID order.

    Args:
        frames_by_run: One table per run with a group_id column, by run ID.
        source: The source run of each group (choose_sources); rows of other groups are dropped.
    """
    parts = [frame[frame["group_id"].map(source) == run_id] for run_id, frame in sorted(frames_by_run.items())]
    return pd.concat(parts, ignore_index=True)
