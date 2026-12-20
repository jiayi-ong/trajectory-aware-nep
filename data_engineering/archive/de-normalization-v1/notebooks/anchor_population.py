# %% [markdown]
# # Who an export's anchors are: step size, context exposure and candidate boundaries
#
# nep_eval scores one prediction per anchor (every step except a piece's last, h = 1). This notebook
# describes that population so the decisions in docs/normalization_decisions.md rest on numbers:
#
# 1. **Step size.** How much time and editing does one step (anchor -> target) cover? h = 1 counts
#    merged recorded steps, not time or work (trajectory_normalization.md §6; nep-evaluation.md §11
#    "alternative clocks"), so the spread is reported, not removed.
# 2. **Context exposure.** How many anchors have fewer than CONTEXT_CAP visible steps, and are those
#    early anchors different from the rest? nep-evaluation.md §10 suggests anchors with enough history
#    for the largest context as the common population, with shorter histories reported separately.
# 3. **Candidate boundaries.** How many anchors have a target that crosses a boundary of the unvalidated
#    rules-offline detector (`rule_segment` changes), or a context that spans one? This sizes the
#    planned conditional analysis before any scores exist.
#
# Every number is reported for two populations: all scheduled anchors (what the harness runs today, option A
# in the decisions doc) and distinct examples (option B: the first copy of each identical
# context-and-target, keyed exactly as in notebooks/shared_snapshots.py).
#
# The anchor table is built with nep_eval's own loader, schedule and diff functions
# (load_trajectories, build_schedule, visible_steps, extract_blocks, line_work), so it matches what the
# harness will score. Edit size is therefore measured in nep_eval's diff_v1 blocks and line work.
#
# These are descriptions of the data, not model results. Privacy: every cell prints counts only, never
# IDs or code. Run from the normalization/ folder with the repo's root environment:
#
#     DECODE_EXPORT=../data/processed/decode_nep/v1 #     DECODE_FEATURES=<transition_features.parquet the export was built from> #     uv run python notebooks/anchor_population.py
#
# The last cells write results/anchor_population_<version>.csv and results/figures/step_size_<version>.png,
# named after the export's dataset_version
# (rerunning replaces them; the numbers depend only on the hashed export).

# %%
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; no window
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import yaml

from nep_eval.anchors import build_schedule, visible_steps
from nep_eval.data import load_trajectories
from nep_eval.diffs import DIFF_VERSION, extract_blocks, line_work, split_lines

EXPORT = Path(os.environ["DECODE_EXPORT"])
# Raw transitions before the merge and the gap cut; used only in section 2b, to tell the dataset's own
# capture pattern apart from what the export's merge removed.
FEATURES = Path(os.environ["DECODE_FEATURES"])
FIGURES = Path("results") / "figures"
# The context cap used in the Dec 3 loader check (anchor included). Shuyin has not yet confirmed the
# prompt's context length; context-level and distinct-example counts depend on it (section 2 varies it).
CONTEXT_CAP = 3
SPLITS = ("train", "validation", "test")
SNAP = "edit_completion_id"

rows_out: list[tuple] = []  # (section, split, population, metric, value), written by the last cell


def record(section: str, split: str, population: str, metric: str, value: object) -> None:
    """Keep one aggregate number for the CSV, and print it."""
    rows_out.append((section, split, population, metric, value))
    shown = f"{value:,}" if isinstance(value, (int, np.integer)) else value
    print(f"  [{split} / {population}] {metric}: {shown}")


# %% [markdown]
# ## 0. Check the export matches its manifest

# %%
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


manifest = yaml.safe_load((EXPORT / "manifest.yaml").read_text(encoding="utf-8"))
jsonl_sha = sha256(EXPORT / "trajectories.jsonl")
assert jsonl_sha == manifest["trajectories_sha256"], "trajectories.jsonl does not match its manifest"
features_sha = sha256(FEATURES)
assert features_sha == manifest["inputs_sha256"]["features"], "this features file is not the export's input"
VERSION = manifest["dataset_version"]  # outputs are named after the export, e.g. anchor_population_v1.csv
RESULTS = Path("results") / f"anchor_population_{VERSION}.csv"
trajectories = load_trajectories(EXPORT / "trajectories.jsonl")  # also runs nep_eval's spec §6.2 checks
print(f"export {manifest['dataset_version']}: {len(trajectories):,} pieces, both inputs match the manifest")

# %% [markdown]
# ## 1. One row per scheduled anchor
#
# Columns: split, developer, piece number, anchor index, visible context length, follow-up steps,
# seconds from anchor to target, raw snapshots merged into the target, edit size from anchor to target
# (diff_v1 blocks and line work), whether the target equals the anchor, the anchor's line count, and
# whether the target or the visible context crosses a candidate boundary.

# %%
def step_key(step) -> tuple[str, str]:
    """A step's identity for spotting repeated examples: snapshot ID and code hash (seg/copies.py)."""
    return step.metadata[SNAP], hashlib.sha256(step.files[0].content.encode("utf-8")).hexdigest()


by_id = {t.trajectory_id: (piece, t) for piece, t in enumerate(trajectories)}
rows = []
for item in build_schedule(trajectories, CONTEXT_CAP, num_candidates=1):
    piece, t = by_id[item.trajectory_id]
    a = item.anchor_index
    seen = visible_steps(t, a, CONTEXT_CAP)
    anchor_text, target_text = t.content(a), t.content(a + 1)
    target_meta = t.steps[a + 1].metadata
    segs = [s.metadata["rule_segment"] for s in seen]
    rows.append({
        "split": t.split,
        "developer": t.developer_id,
        "piece": piece,
        "anchor_index": a,
        "context_length": item.context_length,
        "follow_up": item.available_follow_up,
        "seconds": target_meta["seconds_since_prev"],
        "target_merged": target_meta["merged_snapshots"],
        # The context span is the time from the first visible step to the anchor.
        "context_seconds": sum(s.metadata["seconds_since_prev"] or 0.0 for s in seen[1:]),
        "blocks": len(extract_blocks(anchor_text, target_text)),
        "line_work": line_work(anchor_text, target_text),
        "no_change": anchor_text == target_text,
        "anchor_lines": len(split_lines(anchor_text)),
        "target_crosses_boundary": target_meta["rule_segment"] != t.steps[a].metadata["rule_segment"],
        "context_spans_boundary": len(set(segs)) > 1,
        # Same key as seg/copies.py and shared_snapshots.py: the visible context, then the target, each
        # step as (snapshot ID, hash of its code).
        "key": tuple(step_key(s) for s in seen) + (step_key(t.steps[a + 1]),),
    })
anchors = pd.DataFrame(rows)
assert anchors["seconds"].notna().all(), "every target has a previous step, so its gap must be known"
assert (anchors["seconds"] >= 0).all(), "steps must be in time order"
assert anchors["target_merged"].ge(1).all()
# Snapshot keys never cross splits (shared_snapshots.py), so the first copy is the same within a split
# and over the whole export.
anchors["distinct"] = ~anchors["key"].duplicated()
anchors["full_context"] = anchors["context_length"] == CONTEXT_CAP
print(f"{len(anchors):,} anchors; {int(anchors['distinct'].sum()):,} distinct examples at context {CONTEXT_CAP}")


def populations(split: str):
    """Yield (population name, rows) for one split: all anchors, then distinct examples."""
    g = anchors if split == "all" else anchors[anchors["split"] == split]
    yield "all_anchors", g
    yield "distinct_examples", g[g["distinct"]]


# %% [markdown]
# ## 2. Step size: time and editing covered by one step
#
# Quantiles of the anchor -> target transition. `no_change` targets are steps whose code equals the
# anchor's (a later, separate save of identical code); the scorecard's `fir` uses them as its
# denominator. `context_seconds` is reported for full-context anchors only, so it describes the history
# a CONTEXT_CAP-step input covers.

# %%
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
for split in ("all",) + SPLITS:
    for pop, g in populations(split):
        record("step_size", split, pop, "anchors", len(g))
        for col in ("seconds", "line_work", "blocks"):
            for q in QUANTILES:
                record("step_size", split, pop, f"{col}_p{int(q * 100)}", round(float(g[col].quantile(q)), 1))
        for limit, name in ((10, "10s"), (60, "1min"), (600, "10min"), (3600, "1h")):
            record("step_size", split, pop, f"share_seconds_at_most_{name}", round(float((g["seconds"] <= limit).mean()), 3))
        record("step_size", split, pop, "share_no_change", round(float(g["no_change"].mean()), 3))
        record("step_size", split, pop, "no_change_anchors", int(g["no_change"].sum()))
        record("step_size", split, pop, "share_line_work_1_or_2", round(float(g["line_work"].between(1, 2).mean()), 3))
        record("step_size", split, pop, "share_line_work_over_50", round(float((g["line_work"] > 50).mean()), 3))
        record("step_size", split, pop, "share_target_merged_from_2plus_snapshots",
               round(float((g["target_merged"] > 1).mean()), 3))
        # Rank correlation: does a longer step also mean more editing?
        record("step_size", split, pop, "spearman_seconds_vs_line_work",
               round(float(g["seconds"].corr(g["line_work"], method="spearman")), 3))
        full = g[g["full_context"]]
        for q in (0.1, 0.5, 0.9):
            record("step_size", split, pop, f"context_seconds_p{int(q * 100)}_full_context",
                   round(float(full["context_seconds"].quantile(q)), 1))

# %% [markdown]
# ## 2b. Raw gaps before the merge
#
# Very few exported steps are 10 s or shorter. This cell asks whether that comes from the export's merge
# (which joins near-identical snapshots at most 10 s apart) or from how DECODE captured snapshots.
# One row = one raw transition between consecutive snapshots of a DECODE trajectory, before any cut.

# %%
raw = pd.read_parquet(FEATURES, columns=["dt_seconds", "char_sim"])
record("raw_gaps", "all", "raw_transitions", "raw_transitions", len(raw))
for limit in (1, 10, 15, 30, 60):
    record("raw_gaps", "all", "raw_transitions", f"share_dt_at_most_{limit}s", round(float((raw["dt_seconds"] <= limit).mean()), 3))
for q in (0.05, 0.1, 0.5):
    record("raw_gaps", "all", "raw_transitions", f"dt_p{int(q * 100)}", round(float(raw["dt_seconds"].quantile(q)), 1))
quick = raw[raw["dt_seconds"] <= 10]
record("raw_gaps", "all", "raw_transitions", "share_of_dt_at_most_10s_with_char_sim_at_least_0.98",
       round(float((quick["char_sim"] >= 0.98).mean()), 3))

# %% [markdown]
# ## 3. Context exposure
#
# The first CONTEXT_CAP - 1 anchors of every piece see fewer than CONTEXT_CAP steps. Scoring only
# full-context anchors drops them; that is only harmless if early anchors resemble later ones, so the
# two groups are compared on the descriptions above (not on scores, which do not exist yet).

# %%
for split in ("all",) + SPLITS:
    for pop, g in populations(split):
        full, short = g[g["full_context"]], g[~g["full_context"]]
        record("context", split, pop, "full_context_anchors", len(full))
        record("context", split, pop, "short_context_anchors", len(short))
        record("context", split, pop, "share_short_context", round(len(short) / len(g), 3))
        record("context", split, pop, "pieces_with_no_full_context_anchor",
               int((~g.groupby("piece")["full_context"].any()).sum()))
        for name, part in (("full", full), ("short", short)):
            record("context", split, pop, f"{name}_median_seconds", round(float(part["seconds"].median()), 1))
            record("context", split, pop, f"{name}_median_line_work", float(part["line_work"].median()))
            record("context", split, pop, f"{name}_share_no_change", round(float(part["no_change"].mean()), 3))
            record("context", split, pop, f"{name}_share_seconds_over_1h", round(float((part["seconds"] > 3600).mean()), 3))

# %% [markdown]
# ### How the context cap changes the counts
#
# The anchor set does not depend on the cap (build_schedule), but the number of full-context anchors
# and of distinct examples does: a longer context makes fewer anchors full-context, and makes repeated
# examples rarer because more of the context must match.

# %%
for cap in range(1, 7):
    keys = []
    for piece, t in enumerate(trajectories):
        ids = [step_key(s) for s in t.steps]
        for a in range(len(ids) - 1):
            keys.append((t.split, a >= cap - 1, tuple(ids[max(0, a - cap + 1): a + 1]) + (ids[a + 1],)))
    k = pd.DataFrame(keys, columns=["split", "full", "key"])
    k["distinct"] = ~k["key"].duplicated()
    for split in ("all", "test"):
        g = k if split == "all" else k[k["split"] == split]
        record("context_cap", split, "all_anchors", f"cap{cap}_full_context_anchors", int(g["full"].sum()))
        record("context_cap", split, "distinct_examples", f"cap{cap}_distinct_examples", int(g["distinct"].sum()))
        record("context_cap", split, "distinct_examples", f"cap{cap}_distinct_full_context_examples",
               int((g["distinct"] & g["full"]).sum()))

# %% [markdown]
# ## 4. Candidate boundaries (unvalidated rules-offline detector)
#
# "Crosses" means the target's `rule_segment` differs from the anchor's. The conditional analysis would
# compare scores on these anchors with the rest, on the same anchors and models. Its precision depends
# on how many anchors and developers fall in the crossing group, so both are counted. The descriptive
# comparison of step size is reported because a difference there would confound a score comparison.

# %%
for split in ("all",) + SPLITS:
    for pop, g in populations(split):
        cross = g[g["target_crosses_boundary"]]
        record("boundaries", split, pop, "anchors_whose_target_crosses_a_candidate_boundary", len(cross))
        record("boundaries", split, pop, "share_crossing", round(len(cross) / len(g), 3))
        record("boundaries", split, pop, "developers_with_a_crossing_anchor", int(cross["developer"].nunique()))
        record("boundaries", split, pop, "developers", int(g["developer"].nunique()))
        per_dev = cross["developer"].value_counts()
        record("boundaries", split, pop, "share_of_crossing_anchors_from_top_5_developers",
               round(float(per_dev.iloc[:5].sum() / max(len(cross), 1)), 3))
        record("boundaries", split, pop, "anchors_whose_context_spans_a_candidate_boundary",
               int(g["context_spans_boundary"].sum()))
        for name, part in (("crossing", cross), ("not_crossing", g[~g["target_crosses_boundary"]])):
            record("boundaries", split, pop, f"{name}_median_line_work", float(part["line_work"].median()))
            record("boundaries", split, pop, f"{name}_median_seconds", round(float(part["seconds"].median()), 1))
            record("boundaries", split, pop, f"{name}_share_no_change", round(float(part["no_change"].mean()), 3))

# %% [markdown]
# ## 5. Follow-up available for Stable F1 at k = 2
#
# Ruochen's plan: k = 2 needs states a+1 and a+2, and a missing a+2 is censored. With h = 1 that is the
# last anchor of every piece, so the censored count equals the number of pieces.

# %%
for split in ("all",) + SPLITS:
    for pop, g in populations(split):
        record("follow_up", split, pop, "anchors_with_a_plus_2_observed", int((g["follow_up"] >= 2).sum()))
        record("follow_up", split, pop, "anchors_censored_for_stable_f1_k2", int((g["follow_up"] < 2).sum()))

# %% [markdown]
# ## Save the aggregate numbers (no IDs)

# %%
RESULTS.parent.mkdir(exist_ok=True)
with RESULTS.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["section", "split", "population", "metric", "value"])
    w.writerow(["provenance", "", "", "export_version", manifest["dataset_version"]])
    w.writerow(["provenance", "", "", "trajectories_sha256", jsonl_sha])
    w.writerow(["provenance", "", "", "features_sha256", features_sha])
    w.writerow(["provenance", "", "", "context_cap", CONTEXT_CAP])
    w.writerow(["provenance", "", "", "diff_version", DIFF_VERSION])
    w.writerows(rows_out)
print("wrote", RESULTS)

# %% [markdown]
# ## Figure for the poster: what one step covers
#
# Two cumulative-share curves over all of the export's anchors (every split): the share of anchors whose step took
# at most x seconds, and whose diff_v1 line work is at most x lines. Cumulative curves need no bin
# choices and read directly ("53% of steps take a minute or less"). Both x-axes are logarithmic because
# the spread covers several orders of magnitude, so unchanged targets (line work 0) are left off the
# right panel and their share is stated beside it. One series per panel, so no legend; one hue
# (reference palette slot 1, 2 px line); recessive grid; text in ink colors, not the series color.

# %%
INK, INK_2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
FIGURES.mkdir(parents=True, exist_ok=True)


def plain_number(x: float, _pos: int) -> str:
    """Tick label without powers of ten: 1, 10, 100, 1k, 10k."""
    return f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"


def ecdf(ax, values: pd.Series) -> None:
    """Draw the share of values at or below each x as a step line."""
    v = np.sort(values.to_numpy())
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=BLUE, linewidth=2)


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200)

secs = anchors["seconds"].clip(lower=1)  # gaps under 1 s (tied timestamps) are drawn at 1 s
ecdf(left, secs)
# Label offsets (points) chosen so no label touches the curve, a tick label or the panel edge.
for x, label, offset, align in ((10, "10 s", (-4, 8), "right"), (60, "1 min", (4, -10), "left"),
                                (600, "10 min", (4, -10), "left"), (7200, "2 h cut", (-4, -60), "right")):
    left.axvline(x, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
    share = (anchors["seconds"] <= x).mean()
    shown = "<1%" if share < 0.01 else f"{share:.0%}"
    left.annotate(f"{label}: {shown}", (x, share), xytext=offset, textcoords="offset points",
                  color=INK, fontsize=8, ha=align)
left.set_xlabel("Seconds from anchor to target (log scale)", color=INK)
left.set_title(f"Time per step: median {anchors['seconds'].median():.0f} s", color=INK, fontsize=10, loc="left")

work = anchors.loc[anchors["line_work"] > 0, "line_work"]
ecdf(right, work)
for q in (0.5, 0.9):
    x = work.quantile(q)
    right.plot([x], [q], marker="o", markersize=5, color=BLUE, markeredgecolor="white", markeredgewidth=1.5)
    right.annotate(f"{q:.0%} of steps change at most {x:.0f} lines", (x, q), xytext=(8, -4),
                   textcoords="offset points", color=INK, fontsize=8)
right.set_xlabel("Lines removed + added, diff_v1 line work (log scale)", color=INK)
right.set_title(f"Editing per step ({anchors['no_change'].mean():.1%} unchanged steps not shown)",
                color=INK, fontsize=10, loc="left")

for ax in (left, right):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(plain_number))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Share of anchors at or below", color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
fig.suptitle(f"One step in {VERSION} = the next merged recorded snapshot ({len(anchors):,} anchors, all splits)",
             color=INK, fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(FIGURES / f"step_size_{VERSION}.png", facecolor="white")
plt.close(fig)
print("wrote", FIGURES / f"step_size_{VERSION}.png")
