"""Cross-trajectory aggregate tables for the results folder (design 6.7 and 6.10, step 1).

Every table in STATISTICS_TABLES is aggregate-only: counts, shares and
quantiles, with no code, no model prose and no row-level IDs. "ok groups" are
the sampled groups whose latest response is ok; LLM-based tables use only
those, and say so through their denominators.

boundary_points is the one exception (design 6.11, amended 2026-12-03): one
row per labelled transition, holding only its group ID, boundary label and
numeric features, so the report can test and plot the features per transition.
It is not in STATISTICS_TABLES, so it never reaches the synthesis prompt or
the cross-trajectory report.

Population estimates (design 6.3) appear only as weighted_share, in
tag_frequencies and outcome_relations:
- share = sum of x_g / sum of d_g over ok groups: a description of the sample;
- weighted_share = sum of w_g * x_g / sum of w_g * d_g, with the response-adjusted
  weight w_g = N_h / n_ok,h (see response_weights), so strata sampled or
  answered at different rates count in proportion to the eligible population.

The other tables (segment_sizes, reversals, the pooled formatting_rules rows,
formatting_aspects, recommendation_actions, uncertainty) describe the
answered sample, unweighted. They are evidence about the labels, not
population estimates; per-stratum rows are given where the design asks for them.
"""
import math

import numpy as np
import pandas as pd

from nep_traj_analysis.measures import FORMAT_RULES
from nep_traj_analysis.runner import FINAL_STATUSES

STATISTICS_TABLES = (
    "coverage", "segment_sizes", "tag_frequencies", "reversals", "boundary_features", "formatting_rules",
    "formatting_aspects", "outcome_relations", "recommendation_actions", "uncertainty", "cost_summary",
)
# The per-transition table (see boundary_points); deliberately not in STATISTICS_TABLES.
POINTS_TABLE = "boundary_points"
STATUSES = (*sorted(FINAL_STATUSES), "api_error")
DROP_REASONS = ("too_few_snapshots", "too_long", "validation_error")
ALL = "all"
QUANTILES = (10, 25, 50, 75, 90)
BOUNDARY_FEATURES = ("gap_s", "normalized_churn", "char_similarity",
                     *(f"{rule}_substantive_line_work" for rule in FORMAT_RULES))


def _strata_order(labels: list[str]) -> list[str]:
    """Sorts stratum labels by lower edge, below_min first."""
    def key(label: str) -> int:
        return -1 if label == "below_min" else int(label[1:].split(",")[0])
    return sorted(set(labels), key=key)


def _share(numerator: float, denominator: float) -> float:
    """numerator / denominator, NaN when the denominator is 0."""
    return numerator / denominator if denominator else float("nan")


def coverage(groups: pd.DataFrame, latest: dict[str, dict]) -> pd.DataFrame:
    """Counts groups per stratum: total, dropped by reason, eligible, sampled, and response statuses.

    A group can be dropped for several reasons at once, so the drop counts can
    sum to more than the number of ineligible groups.
    """
    status = {g: rec["status"] for g, rec in latest.items()}
    records = []
    for stratum in [*_strata_order(list(groups["stratum"])), ALL]:
        part = groups if stratum == ALL else groups[groups["stratum"] == stratum]
        reasons = [r for value in part["drop_reason"].fillna("") for r in str(value).split(";") if r]
        sampled = list(part.loc[part["sampled"].astype(bool), "group_id"])
        row = {"stratum": stratum, "n_groups": len(part)}
        row.update({f"dropped_{reason}": reasons.count(reason) for reason in DROP_REASONS})
        row.update(n_eligible=int(part["eligible"].astype(bool).sum()), n_sampled=len(sampled))
        row.update({f"n_{s}": sum(status.get(g) == s for g in sampled) for s in STATUSES})
        row["n_not_attempted"] = sum(g not in status for g in sampled)
        records.append(row)
    return pd.DataFrame(records)


def response_weights(groups: pd.DataFrame, ok: set[str]) -> dict[str, float]:
    """Weight of each ok group: w_g = N_h / n_ok,h for the group's stratum h.

    N_h is the number of eligible groups in the stratum, and n_ok,h the number
    of its sampled groups whose latest response is ok. Without non-response
    this is exactly 1 / pi_h = N_h / n_h. With non-response it assumes that,
    within a stratum, the answered groups are a random subset of the sampled
    ones (missing at random within strata), the usual weighting-class
    adjustment. Plain 1 / pi_h would instead make a stratum with failed calls
    stand for fewer groups than it has.
    """
    n_eligible = groups[groups["eligible"].astype(bool)].groupby("stratum").size()
    answered = groups[groups["group_id"].isin(ok)]
    n_ok = answered.groupby("stratum").size()
    return {g: float(n_eligible[s] / n_ok[s]) for g, s in zip(answered["group_id"], answered["stratum"])}


def segment_sizes(segments: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """Distributions of phases per trajectory (ok groups, including those with none) and snapshots per phase.

    Sample counts, unweighted.
    """
    per_group = segments[segments["group_id"].isin(ok)].groupby("group_id").size()
    phases = pd.Series([int(per_group.get(g, 0)) for g in sorted(ok)], dtype=int)
    sizes = segments.loc[segments["group_id"].isin(ok), "n_snapshots"].astype(int)
    records = [{"measure": "phases_per_trajectory", "value": int(v), "n": int(n)}
               for v, n in phases.value_counts().sort_index().items()]
    records += [{"measure": "snapshots_per_phase", "value": int(v), "n": int(n)}
                for v, n in sizes.value_counts().sort_index().items()]
    return pd.DataFrame(records, columns=["measure", "value", "n"])


def tag_frequencies(annotations: pd.DataFrame, transitions: pd.DataFrame, snapshots: pd.DataFrame,
                    groups: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """Tag frequencies per scope with explicit denominators, per stratum and pooled.

    For group g:
    - x_g counts distinct targets carrying the tag: transitions (transition
      scope), outcome variants (outcome_variant scope), or 1 if the group has
      the tag at all (group scope);
    - d_g is the group's transitions, its outcome variants, or 1.
    The weighted share (response-adjusted weights) is given on the pooled ("all")
    rows only; within one stratum all weights are equal, so it equals share.
    """
    columns = ["scope", "tag_kind", "tag", "stratum", "n_assigned", "denominator", "share", "weighted_share"]
    mine = annotations[annotations["group_id"].isin(ok)]
    ok_groups = groups[groups["group_id"].isin(ok)].set_index("group_id")
    n_transitions = transitions[transitions["group_id"].isin(ok)].groupby("group_id").size()
    n_variants = snapshots.dropna(subset=["outcome_variant_id"]).groupby("group_id")["outcome_variant_id"].nunique()
    denominators = {"transition": n_transitions, "outcome_variant": n_variants}
    w = response_weights(groups, ok)
    records = []
    for (scope, kind, tag), rows in mine.groupby(["scope", "tag_kind", "tag"], sort=True):
        targets = rows.groupby("group_id")["target_ref"].nunique()
        x = {g: (1 if g in targets.index else 0) if scope == "group" else int(targets.get(g, 0))
             for g in ok_groups.index}
        d = {g: 1 if scope == "group" else int(denominators[scope].get(g, 0)) for g in ok_groups.index}
        for stratum in [*_strata_order(list(ok_groups["stratum"])), ALL]:
            members = list(ok_groups.index) if stratum == ALL else list(
                ok_groups.index[ok_groups["stratum"] == stratum])
            sum_x, sum_d = sum(x[g] for g in members), sum(d[g] for g in members)
            weighted = float("nan")
            if stratum == ALL:
                weighted = _share(sum(x[g] * w[g] for g in members), sum(d[g] * w[g] for g in members))
            records.append({"scope": scope, "tag_kind": kind, "tag": tag, "stratum": stratum, "n_assigned": sum_x,
                            "denominator": sum_d, "share": _share(sum_x, sum_d), "weighted_share": weighted})
    return pd.DataFrame(records, columns=columns)


def reversals(links: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """Distribution of rollback and context_return links per ok trajectory, counting trajectories with none.

    Sample counts, unweighted.
    """
    non_adjacent = links[(links["link_type"] == "non_adjacent") & links["group_id"].isin(ok)]
    records = []
    for kind in ("rollback", "context_return"):
        per_group = non_adjacent[non_adjacent["label"] == kind].groupby("group_id").size()
        counts = pd.Series([int(per_group.get(g, 0)) for g in sorted(ok)], dtype=int).value_counts().sort_index()
        records += [{"kind": kind, "links_per_trajectory": int(v), "n_trajectories": int(n)} for v, n in counts.items()]
    return pd.DataFrame(records, columns=["kind", "links_per_trajectory", "n_trajectories"])


def _labelled_transitions(transitions: pd.DataFrame, links: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """The transitions of ok groups joined to their LLM boundary label (column "label"), in transition order.

    A transition without a boundary entry is left out.
    """
    labels = links[(links["link_type"] == "boundary") & links["group_id"].isin(ok)][["group_id", "link_id", "label"]]
    return transitions.merge(labels, left_on=["group_id", "transition_id"], right_on=["group_id", "link_id"])


def boundary_features(transitions: pd.DataFrame, links: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """For each LLM boundary label: n, mean and quantiles of the deterministic change features.

    This is the core evidence on whether change-point features recover the
    reviewed boundaries; the model never saw these features. Missing values
    are dropped per feature, so n counts non-missing values. For
    restores_earlier the mean is the rate and the quantiles are left blank.
    """
    columns = ["boundary_label", "feature", "n", "mean", *(f"p{q}" for q in QUANTILES)]
    joined = _labelled_transitions(transitions, links, ok)
    records = []
    for label, rows in joined.groupby("label", sort=True):
        for feature in BOUNDARY_FEATURES:
            values = pd.to_numeric(rows[feature], errors="coerce").dropna()
            quantiles = np.percentile(values, QUANTILES) if len(values) else [float("nan")] * len(QUANTILES)
            records.append({"boundary_label": label, "feature": feature, "n": len(values),
                            "mean": values.mean() if len(values) else float("nan"),
                            **{f"p{q}": float(v) for q, v in zip(QUANTILES, quantiles)}})
        rate = rows["restores_earlier"].astype(bool)
        records.append({"boundary_label": label, "feature": "restores_earlier", "n": len(rate),
                        "mean": float(rate.mean()), **{f"p{q}": float("nan") for q in QUANTILES}})
    return pd.DataFrame(records, columns=columns)


def boundary_points(transitions: pd.DataFrame, links: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """One row per labelled transition of an ok group: group ID, LLM boundary label and the numeric features.

    This is the per-transition table behind boundary_features. The report uses
    it for tests and scatter plots that need paired values per transition, and
    for a bootstrap that resamples whole trajectories by group_id. It holds no
    transition ID, no text and no prose, and it is not one of STATISTICS_TABLES.
    """
    columns = ["group_id", "boundary_label", *BOUNDARY_FEATURES, "restores_earlier"]
    joined = _labelled_transitions(transitions, links, ok).rename(columns={"label": "boundary_label"})
    return joined[columns].reset_index(drop=True)


def _has_tag(annotations: pd.DataFrame, kind: str, tag: str) -> set[tuple[str, str]]:
    """The (group_id, target_ref) pairs carrying one tag."""
    rows = annotations[(annotations["tag_kind"] == kind) & (annotations["tag"] == tag)]
    return set(zip(rows["group_id"], rows["target_ref"]))


def formatting_rules(transitions: pd.DataFrame, annotations: pd.DataFrame, groups: pd.DataFrame,
                     ok: set[str]) -> pd.DataFrame:
    """Agreement of each candidate formatting rule with the LLM's formatting_only tag (design 6.7).

    Population: transitions of ok groups with line_work > 0. For each rule and
    stratum (and pooled), the counts of both / rule only / LLM only / neither.
    These are sample counts; the pooled row is unweighted.
    """
    columns = ["rule", "stratum", "n_transitions", "both", "rule_only", "llm_only", "neither"]
    changed = transitions[transitions["group_id"].isin(ok) & (transitions["line_work"] > 0)]
    stratum_of = groups.set_index("group_id")["stratum"]
    llm = _has_tag(annotations, "behavior", "formatting_only")
    llm_flags = pd.Series([(g, t) in llm for g, t in zip(changed["group_id"], changed["transition_id"])],
                          index=changed.index, dtype=bool)
    strata = _strata_order([stratum_of[g] for g in changed["group_id"]])
    records = []
    for rule in FORMAT_RULES:
        rule_flags = changed[f"{rule}_only"].astype(bool)
        for stratum in [*strata, ALL]:
            if stratum == ALL:
                mask = pd.Series(True, index=changed.index)
            else:
                mask = changed["group_id"].map(stratum_of) == stratum
            r, m = rule_flags[mask], llm_flags[mask]
            records.append({"rule": rule, "stratum": stratum, "n_transitions": int(mask.sum()),
                            "both": int((r & m).sum()), "rule_only": int((r & ~m).sum()),
                            "llm_only": int((~r & m).sum()), "neither": int((~r & ~m).sum())})
    return pd.DataFrame(records, columns=columns)


def formatting_aspects(annotations: pd.DataFrame, transitions: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """Counts of each formatting aspect, against the changed transitions of ok groups."""
    n_changed = int((transitions["group_id"].isin(ok) & (transitions["line_work"] > 0)).sum())
    rows = annotations[(annotations["tag_kind"] == "formatting_aspect") & annotations["group_id"].isin(ok)]
    counts = rows.groupby("tag").size()
    return pd.DataFrame([{"aspect": a, "n_assigned": int(n), "n_transitions_with_change": n_changed}
                         for a, n in counts.items()], columns=["aspect", "n_assigned", "n_transitions_with_change"])


def outcome_relations(annotations: pd.DataFrame, snapshots: pd.DataFrame, groups: pd.DataFrame,
                      ok: set[str]) -> pd.DataFrame:
    """Counts of each provisional outcome relation, out of the outcome variants of ok groups.

    The "no_entry" row counts outcome variants the model gave no entry for.
    share is the sample share; weighted_share uses the response-adjusted
    weights, with x_g = the group's variants carrying the relation and d_g =
    the group's variants (see the module docstring).
    """
    columns = ["provisional_relation", "n", "denominator", "share", "weighted_share"]
    variants = snapshots[snapshots["group_id"].isin(ok)].dropna(subset=["outcome_variant_id"])
    all_variants = set(zip(variants["group_id"], variants["outcome_variant_id"]))
    rows = annotations[(annotations["tag_kind"] == "outcome_relation") & annotations["group_id"].isin(ok)]
    w = response_weights(groups, ok)
    d = variants.groupby("group_id")["outcome_variant_id"].nunique()
    weighted_denominator = sum(w[g] * n for g, n in d.items())
    labelled = {tag: set(zip(part["group_id"], part["target_ref"])) for tag, part in rows.groupby("tag")}
    labelled["no_entry"] = all_variants - set(zip(rows["group_id"], rows["target_ref"]))
    records = []
    for tag, pairs in labelled.items():
        # n counts distinct outcome variants, so a variant listed twice with one relation counts once.
        pairs = pairs & all_variants
        # pairs is a set, whose order changes with Python's per-process hash seed. math.fsum is exactly
        # rounded, so the weighted sum (and the synthesis input built from it) does not depend on that order.
        records.append({"provisional_relation": tag, "n": len(pairs), "denominator": len(all_variants),
                        "share": _share(len(pairs), len(all_variants)),
                        "weighted_share": _share(math.fsum(w[g] for g, _ in pairs), weighted_denominator)})
    return pd.DataFrame(records, columns=columns)


def recommendation_actions(recommendations: pd.DataFrame, ok: set[str]) -> pd.DataFrame:
    """Counts of each provisional action, and how many ok groups received it. Sample counts, unweighted."""
    rows = recommendations[recommendations["group_id"].isin(ok)]
    records = [{"provisional_action": action, "n_recommendations": len(part),
                "n_groups_with_action": part["group_id"].nunique(), "denominator_groups": len(ok)}
               for action, part in rows.groupby("provisional_action")]
    return pd.DataFrame(records, columns=["provisional_action", "n_recommendations", "n_groups_with_action",
                                          "denominator_groups"])


def uncertainty(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Shares of each confidence level per LLM table, plus the share of "uncertain" behavior tags.

    Shares of table rows in the answered sample, unweighted.
    """
    records = []
    for name, frame in tables.items():
        counts = frame["confidence"].value_counts()
        records += [{"table": name, "confidence": level, "n": int(n), "share": _share(n, len(frame))}
                    for level, n in counts.sort_index().items()]
    behavior = tables["annotations"][tables["annotations"]["tag_kind"] == "behavior"]
    n_uncertain = int((behavior["tag"] == "uncertain").sum())
    records.append({"table": "annotations", "confidence": "uncertain_tag", "n": n_uncertain,
                    "share": _share(n_uncertain, len(behavior))})
    return pd.DataFrame(records, columns=["table", "confidence", "n", "share"])


def cost_summary(records: list[dict]) -> pd.DataFrame:
    """Calls by status, tokens, cost and latency quantiles over every attempt of the annotate stage."""
    statuses = [r["status"] for r in records]
    latency = [r["latency_s"] for r in records if r.get("latency_s") is not None]
    usage = [r.get("usage") or {} for r in records]
    rows = {"calls": len(records)}
    rows.update({f"calls_{s}": statuses.count(s) for s in STATUSES})
    rows.update(input_tokens=sum(u.get("input_tokens") or 0 for u in usage),
                output_tokens=sum(u.get("output_tokens") or 0 for u in usage),
                cost_usd=sum(r.get("cost_usd") or 0.0 for r in records),
                latency_p50=float(np.percentile(latency, 50)) if latency else float("nan"),
                latency_p90=float(np.percentile(latency, 90)) if latency else float("nan"),
                latency_max=max(latency) if latency else float("nan"))
    return pd.DataFrame({"metric": list(rows), "value": list(rows.values())})
