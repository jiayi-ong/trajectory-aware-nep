# %% [markdown]
# # Coverage of an export: what each rule keeps, and who is excluded
#
# trajectory_normalization.md §8 asks results to disclose coverage: which trajectories, developers and
# prediction opportunities survive each rule, and how the excluded ones differ. This notebook answers:
#
# 1. **Funnel.** How many prediction opportunities, trajectories and developers remain after each rule,
#    in the exporter's order (merge near-duplicates, cut at gaps over 2 h, keep pieces with at least 4
#    steps), and then after the two proposed scoring rules (score each distinct example once; score only
#    full-context anchors). The last two are proposals, shown so their cost is visible.
# 2. **Kept versus excluded trajectories.** Do the DECODE trajectories with no exported piece differ in
#    length, duration, file size or source model?
# 3. **The "3,896 eligible trajectories" quoted at the Dec 3 meeting.** It is the sampling pool of
#    Jia Yi's LLM trajectory analysis. The cell applies its rules and compares the pool with the export.
#
# Privacy: every cell prints counts only, never IDs or code. Run from the normalization/ folder:
#
#     DECODE_SNAPSHOTS=<snapshots.parquet the export was built from> \
#     DECODE_EXPORT=../data/processed/decode_nep/v1 \
#     uv run python notebooks/coverage.py
#
# The last cells write results/coverage_<version>.csv and results/figures/coverage_funnel_<version>.png,
# named after the export (rerunning
# replaces them; the numbers depend only on the hashed inputs).

# %%
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; no window
import matplotlib.pyplot as plt
import pandas as pd
import yaml

SNAPSHOTS = Path(os.environ["DECODE_SNAPSHOTS"])
EXPORT = Path(os.environ["DECODE_EXPORT"])
FIGURES = Path("results") / "figures"
# Same context cap and distinct-example key as notebooks/shared_snapshots.py and anchor_population.py.
CONTEXT_CAP = 3
ID, SNAP = "outcome_completion_id", "edit_completion_id"

rows_out: list[tuple] = []  # (section, metric, value), written by the last cell


def record(section: str, metric: str, value: object) -> None:
    """Keep one aggregate number for the CSV, and print it."""
    rows_out.append((section, metric, value))
    print(f"  {metric}: {value:,}" if isinstance(value, int) else f"  {metric}: {value}")


# %% [markdown]
# ## 0. Check the inputs are the files the export was built from

# %%
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


manifest = yaml.safe_load((EXPORT / "manifest.yaml").read_text(encoding="utf-8"))
snapshots_sha = sha256(SNAPSHOTS)
jsonl_sha = sha256(EXPORT / "trajectories.jsonl")
assert snapshots_sha == manifest["inputs_sha256"]["snapshots"], "this snapshots file is not the export's input"
assert jsonl_sha == manifest["trajectories_sha256"], "trajectories.jsonl does not match its manifest"
report = json.loads((EXPORT / "export_report.json").read_text(encoding="utf-8"))
assert report["trajectories_sha256"] == jsonl_sha, "export_report.json belongs to a different export"
# cutoff_report.csv is written by the same seg.export run; it has no hash of its own in the manifest.
cutoffs = pd.read_csv(EXPORT / "cutoff_report.csv", dtype={"gap_hours": str})
VERSION = manifest["dataset_version"]  # outputs are named after the export, e.g. coverage_v1.csv
RESULTS = Path("results") / f"coverage_{VERSION}.csv"
print(f"export {VERSION}: inputs match the manifest")

# %% [markdown]
# ## 1. One row per exported piece and per scheduled anchor
#
# Anchors follow nep_eval's rule: every step except a piece's last (h = 1). The distinct-example key is
# the visible context (up to CONTEXT_CAP steps ending at the anchor) and the target, each step identified
# by its snapshot ID and its code (the rule in seg/copies.py).

# %%
pieces, anchors = [], []
with (EXPORT / "trajectories.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        # A step's identity is its snapshot ID and a hash of its code, as in seg/copies.py: examples are
        # copies only if every visible step and the target match on both.
        ids = [(s["metadata"][SNAP], hashlib.sha256(s["files"][0]["content"].encode("utf-8")).hexdigest())
               for s in r["steps"]]
        pieces.append({"split": r["split"], "developer": r["developer_id"],
                       "source": r["metadata"]["source_trajectory"], "steps": len(ids)})
        for a in range(len(ids) - 1):
            anchors.append({"split": r["split"], "full_context": a >= CONTEXT_CAP - 1,
                            "key": tuple(ids[max(0, a - CONTEXT_CAP + 1): a + 1]) + (ids[a + 1],)})
pieces, anchors = pd.DataFrame(pieces), pd.DataFrame(anchors)
anchors["distinct"] = ~anchors["key"].duplicated()
assert len(anchors) == sum(report["splits"][s]["anchors"] for s in ("train", "validation", "test"))

snaps = pd.read_parquet(SNAPSHOTS, columns=[ID, "idx", "edit_ts", "edit_full_file", "user_id", "model"])
assert snaps[ID].nunique() == report["raw"]["trajectories"]

# %% [markdown]
# ## 2. Funnel
#
# Prediction opportunities are transitions: a trajectory or piece with n steps gives n - 1. The rows
# without a gap cut come from the exporter's own cutoff grid (cutoff_report.csv, gap "none", minimum
# length 1); the others are recomputed here and checked against export_report.json.

# %%
no_cut = cutoffs[(cutoffs["gap_hours"] == "none") & (cutoffs["min_steps"] == 1)].iloc[0]
gap_cut = cutoffs[(cutoffs["gap_hours"] == "2.0") & (cutoffs["min_steps"] == 1)].iloc[0]
kept_sources = set(pieces["source"])
raw_transitions = len(snaps) - snaps[ID].nunique()
funnel = [
    # (stage, prediction opportunities, trajectories, developers)
    ("DECODE, exact duplicate events dropped", raw_transitions, snaps[ID].nunique(), snaps["user_id"].nunique()),
    ("Near-duplicate snapshots merged", int(no_cut["anchors"]), snaps[ID].nunique(), snaps["user_id"].nunique()),
    ("Cut at gaps over 2 h", int(gap_cut["anchors"]), snaps[ID].nunique(), snaps["user_id"].nunique()),
    (f"Pieces with at least 4 steps ({VERSION})", len(anchors), len(kept_sources), pieces["developer"].nunique()),
    ("Proposed: each distinct example once", int(anchors["distinct"].sum()), len(kept_sources),
     pieces["developer"].nunique()),
    (f"Proposed: and full context ({CONTEXT_CAP} steps)", int((anchors["distinct"] & anchors["full_context"]).sum()),
     len(kept_sources), pieces["developer"].nunique()),
]
assert funnel[3][2] == sum(report["splits"][s]["source_trajectories"] for s in ("train", "validation", "test"))
for stage, opportunities, trajectories, developers in funnel:
    record("funnel", f"{stage} | opportunities", int(opportunities))
    record("funnel", f"{stage} | trajectories", int(trajectories))
    record("funnel", f"{stage} | developers", int(developers))
for split in ("train", "validation", "test"):
    g = anchors[anchors["split"] == split]
    record("funnel_by_split", f"{split} | anchors", len(g))
    record("funnel_by_split", f"{split} | distinct examples", int(g["distinct"].sum()))
    record("funnel_by_split", f"{split} | distinct full-context examples", int((g["distinct"] & g["full_context"]).sum()))

# %% [markdown]
# ## 3. Kept versus excluded DECODE trajectories
#
# "Kept" means at least one piece of the trajectory is in the export. A trajectory with one snapshot can never be
# kept (no transition), so excluded trajectories are also described without those. File size is the
# line count of the trajectory's last snapshot.

# %%
snaps = snaps.sort_values([ID, "idx"])
per = snaps.groupby(ID).agg(
    snapshots=("idx", "size"),
    span_s=("edit_ts", lambda t: (t.max() - t.min()).total_seconds()),
    last_lines=("edit_full_file", lambda c: c.iloc[-1].count("\n") + 1),
    model=("model", "first"),
)
per["kept"] = per.index.isin(kept_sources)
groups = {"kept": per[per["kept"]], "excluded": per[~per["kept"]],
          "excluded_with_2plus_snapshots": per[~per["kept"] & (per["snapshots"] >= 2)]}
for name, g in groups.items():
    record("kept_vs_excluded", f"{name} | trajectories", len(g))
    record("kept_vs_excluded", f"{name} | median snapshots", float(g["snapshots"].median()))
    record("kept_vs_excluded", f"{name} | median span minutes", round(float(g["span_s"].median()) / 60, 1))
    record("kept_vs_excluded", f"{name} | median last-snapshot lines", float(g["last_lines"].median()))
    record("kept_vs_excluded", f"{name} | p90 last-snapshot lines", float(g["last_lines"].quantile(0.9)))
# Source model is provenance of the original completion, not the NEP predictor (nep-evaluation.md §13).
top_models = per["model"].value_counts().index[:5]
for m in top_models:
    record("kept_vs_excluded", f"share kept among trajectories from model {m}",
           round(float(per.loc[per["model"] == m, "kept"].mean()), 3))
record("kept_vs_excluded", "share kept among all trajectories", round(float(per["kept"].mean()), 3))

# %% [markdown]
# ## 4. Where "3,896 eligible trajectories" comes from, and how it relates to the export
#
# The count quoted at the Dec 3 meeting is the sampling pool of Jia Yi's LLM trajectory analysis: the
# report `llm-trajectory-analysis/notebooks/run_0001_report.ipynb`, with its rules in
# `llm-trajectory-analysis/configs/run_0001.yaml`, both on branch `feat/llm-trajectory-analysis`. A
# DECODE trajectory is eligible there if it has at least 2 snapshots and the code of all its snapshots
# sums to at most 80,000 characters. It is a pool to sample LLM prompts from, not an evaluation
# population. Her third rule (no validation error) removes nothing beyond these two.
#
# Her report counts raw DECODE, where the two rules give exactly 3,896. This notebook's snapshots file
# has the 11 exact duplicate events removed. That moves one trajectory under the character limit, so the
# same rules give 3,897 here; dropping the duplicates from raw DECODE alone gives 3,897 too (checked
# Dec 6). The comparison with the export uses this file, like the rest of the notebook.

# %%
LLM_MIN_SNAPSHOTS, LLM_MAX_CHARS = 2, 80_000  # min_snapshots and max_trajectory_chars in run_0001.yaml
chars = snaps.groupby(ID)["edit_full_file"].apply(lambda c: int(c.str.len().sum())).reindex(per.index)
too_few = per["snapshots"] < LLM_MIN_SNAPSHOTS
too_long = chars > LLM_MAX_CHARS
in_pool = ~too_few & ~too_long
record("eligible_3896", "LLM pool | dropped: fewer than 2 snapshots", int(too_few.sum()))
record("eligible_3896", "LLM pool | dropped: over 80,000 characters", int(too_long.sum()))
record("eligible_3896", "LLM pool | eligible", int(in_pool.sum()))
# The pool and the export overlap only partly, so their similar sizes (3,897 trajectories vs 3,929 pieces)
# are a coincidence. A trajectory needs at least 4 snapshots to give a piece of 4 merged steps.
record("eligible_3896", "LLM pool | eligible, has an exported piece", int((in_pool & per["kept"]).sum()))
record("eligible_3896", "LLM pool | eligible, no exported piece", int((in_pool & ~per["kept"]).sum()))
record("eligible_3896", "LLM pool | eligible, no exported piece, 2-3 snapshots",
       int((in_pool & ~per["kept"] & (per["snapshots"] < 4)).sum()))
record("eligible_3896", "LLM pool | not eligible (over 80,000 characters), has an exported piece",
       int((~in_pool & per["kept"]).sum()))
assert int(in_pool.sum()) == 3897, "the pool no longer matches the explanation above: update it and the decisions doc"

# %% [markdown]
# ## Save the aggregate numbers (no IDs)

# %%
RESULTS.parent.mkdir(exist_ok=True)
with RESULTS.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["section", "metric", "value"])
    w.writerow(["provenance", "export_version", manifest["dataset_version"]])
    w.writerow(["provenance", "snapshots_sha256", snapshots_sha])
    w.writerow(["provenance", "trajectories_sha256", jsonl_sha])
    w.writerow(["provenance", "context_cap", CONTEXT_CAP])
    w.writerows(rows_out)
print("wrote", RESULTS)

# %% [markdown]
# ## Figure for the poster: the funnel of prediction opportunities
#
# One horizontal bar per stage, longest first, so the cost of each rule reads as the step between bars.
# A single measure, so one hue (reference palette slot 1) and no legend; export stages solid, proposed
# stages lighter and labeled "Proposed", so the two kinds never rely on color alone. Each bar is labeled
# with its count and its share of the first stage; trajectories and developers are in the stage label.

# %%
INK, INK_2, GRID, BLUE, BLUE_LIGHT = "#191919", "#666666", "#e6e6e6", "#257de0", "#a8cbf3"
FIGURES.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 3.9), dpi=200)
first = funnel[0][1]
for i, (stage, opportunities, trajectories, developers) in enumerate(funnel):
    proposed = stage.startswith("Proposed")
    ax.barh(i, opportunities, height=0.62, color=BLUE_LIGHT if proposed else BLUE)
    ax.text(opportunities + first * 0.01, i, f"{opportunities:,}  ({opportunities / first:.0%})",
            va="center", color=INK, fontsize=8.5)
    ax.text(-first * 0.01, i, f"{stage}\n{trajectories:,} trajectories · {developers:,} developers",
            va="center", ha="right", color=INK, fontsize=8, linespacing=1.3)
ax.set_ylim(len(funnel) - 0.5, -0.5)  # first stage on top
ax.set_xlim(0, first * 1.18)
ax.set_yticks([])
ax.set_xlabel("Prediction opportunities (anchors, h = 1)", color=INK)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _p: f"{x / 1000:g}k" if x else "0"))
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=INK_2, labelsize=8)
ax.set_title(f"Coverage of the {VERSION} export: {funnel[3][2]:,} of {funnel[0][2]:,} DECODE trajectories "
             f"and {funnel[3][3]:,} of {funnel[0][3]:,} developers keep at least one anchor",
             color=INK, fontsize=10, loc="left", x=-0.42)
fig.subplots_adjust(left=0.30, right=0.97, top=0.88, bottom=0.14)
fig.savefig(FIGURES / f"coverage_funnel_{VERSION}.png", facecolor="white")
plt.close(fig)
print("wrote", FIGURES / f"coverage_funnel_{VERSION}.png")
