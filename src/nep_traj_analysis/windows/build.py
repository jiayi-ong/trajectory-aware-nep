"""Reserved developers, windows cut from clean streams, and the stratified draw of windows.

Labelling is developed on a reserved set of developers only, so that the labels shaped by prompt development never
come from developers that data engineering may put in its test split. The set is a hash rule (stable whatever the
other developers are) widened by the developer clusters of the EDA (notebook 03, A03.12): developers who share
file content go together.
"""
import hashlib
import math
from collections.abc import Iterable

import numpy as np
import pandas as pd


def is_reserved(developer: str, seed: int, share: float) -> bool:
    """The hash rule: the developer is reserved when SHA-256("<seed>:<developer>"), read as a number in [0, 1),
    is below `share`.

    Args:
        developer: The developer ID.
        seed: The run's seed.
        share: The share of developers to reserve.

    Returns:
        Whether the rule reserves the developer.
    """
    digest = hashlib.sha256(f"{seed}:{developer}".encode("utf-8")).hexdigest()
    return int(digest[:15], 16) / 16 ** 15 < share


def reserved_developers(developers: Iterable[str], clusters: pd.DataFrame, seed: int, share: float) -> pd.DataFrame:
    """The developers reserved for labelling development: the hash rule's, plus their whole clusters.

    Args:
        developers: Every developer ID.
        clusters: `developer` and `cluster_id`, for developers in a cluster (nep_data.clean_streams).
        seed: The run's seed.
        share: The hash rule's share.

    Returns:
        One row per reserved developer: `developer` and `reason` ("hash", or "cluster" for a developer added because
        a member of its cluster is reserved by the hash), sorted by developer.
    """
    by_hash = {d for d in developers if is_reserved(d, seed, share)}
    hit_clusters = set(clusters.loc[clusters["developer"].isin(by_hash), "cluster_id"])
    by_cluster = set(clusters.loc[clusters["cluster_id"].isin(hit_clusters), "developer"]) - by_hash
    table = pd.DataFrame({"developer": sorted(by_hash | by_cluster)})
    table["reason"] = np.where(table["developer"].isin(by_hash), "hash", "cluster")
    return table


def cut_windows(streams: pd.DataFrame, window_steps: int, context_steps: int, min_steps: int) -> pd.DataFrame:
    """Cuts each stream into windows of consecutive steps; each step is labelled in at most one window.

    Step k of a stream goes from state k - 1 to state k (k = 1 .. n_states - 1). Window b labels steps
    b * window_steps + 1 to (b + 1) * window_steps (fewer in the stream's last window), and shows up to
    `context_steps` steps before them. A window with fewer than `min_steps` labelled steps is left out.

    Args:
        streams: `stream_id` and `n_states`.
        window_steps: The most labelled steps in one window.
        context_steps: Steps shown before the labelled ones.
        min_steps: The fewest labelled steps a window must have.

    Returns:
        One row per window: `window_id` ("w<stream>_<block>"), `stream_id`, `block`, `first_pos` (the first state
        shown), `last_pos` (the last state shown), `n_context` and `n_labelled`, sorted by window_id.
    """
    records = []
    for stream_id, n_states in zip(streams["stream_id"], streams["n_states"]):
        n_steps = int(n_states) - 1
        for block in range(math.ceil(max(n_steps, 0) / window_steps)):
            first_labelled = block * window_steps + 1
            last_pos = min((block + 1) * window_steps, n_steps)
            n_labelled = last_pos - first_labelled + 1
            if n_labelled < min_steps:
                continue
            first_pos = max(0, first_labelled - 1 - context_steps)
            records.append({"window_id": f"w{int(stream_id):05d}_{block:03d}", "stream_id": int(stream_id),
                            "block": block, "first_pos": first_pos, "last_pos": last_pos,
                            "n_context": first_labelled - 1 - first_pos, "n_labelled": n_labelled})
    columns = ["window_id", "stream_id", "block", "first_pos", "last_pos", "n_context", "n_labelled"]
    return pd.DataFrame(records, columns=columns).sort_values("window_id").reset_index(drop=True)


def draw_windows(windows: pd.DataFrame, seed: int, per_stratum: int, per_developer: int | None) -> pd.DataFrame:
    """Draws up to `per_stratum` eligible windows from each stratum, with one seeded generator.

    With `per_developer`, the draw has two phases:
    1. Keep a random `per_developer` of each developer's eligible windows (all of them if fewer). Over all strata, a
       window of a developer with n_d windows is kept with probability min(1, per_developer / n_d).
    2. Draw `per_stratum` of the N_h windows kept in each stratum.

    The inclusion probability is the product of the two: min(1, per_developer / n_d) * n_h / N_h. Weights of 1 over it
    reweight the sample to the population (the two-phase estimator of Särndal et al. 1992, chapter 9). Without
    `per_developer`, it is n_h / N_h over all eligible windows.

    Developers, strata and window IDs are visited in sorted order, so the draw does not depend on the row order. Equal
    numbers per stratum make the strata comparable.

    Args:
        windows: Windows with `window_id`, `stratum` and `eligible`, and `developer` if `per_developer` is given.
        seed: Seeds numpy.random.default_rng.
        per_stratum: Windows to draw per stratum.
        per_developer: The most windows of one developer, or None for no limit.

    Returns:
        A copy with `sampled` and `inclusion_prob` (NaN for ineligible windows).
    """
    out = windows.copy()
    out["sampled"] = False
    out["inclusion_prob"] = np.nan
    rng = np.random.default_rng(seed)

    kept, kept_prob = out["eligible"].copy(), pd.Series(1.0, index=out.index)
    if per_developer is not None:
        for _, ids in out[out["eligible"]].sort_values("window_id").groupby("developer")["window_id"]:
            n = min(per_developer, len(ids))
            chosen = rng.choice(ids.to_numpy(), size=n, replace=False)
            kept.loc[ids.index] = ids.isin(chosen)
            kept_prob.loc[ids.index] = n / len(ids)

    for stratum in sorted(out.loc[out["eligible"], "stratum"].unique()):
        in_stratum = out["eligible"] & (out["stratum"] == stratum)
        ids = sorted(out.loc[in_stratum & kept, "window_id"])
        if not ids:
            continue
        n = min(per_stratum, len(ids))
        chosen = set(rng.choice(ids, size=n, replace=False))
        out.loc[in_stratum, "inclusion_prob"] = kept_prob[in_stratum] * n / len(ids)
        out.loc[in_stratum & out["window_id"].isin(chosen), "sampled"] = True
    return out
