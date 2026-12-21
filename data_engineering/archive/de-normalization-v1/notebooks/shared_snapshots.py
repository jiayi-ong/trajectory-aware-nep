# %% [markdown]
# # Snapshots shared across DECODE trajectories, and what an export scores more than once
#
# In the raw data, 46% of rows share an `edit_completion_id` (a snapshot ID) with another trajectory.
# This notebook asks three questions:
#
# 1. How widespread is the sharing, and are the copies the same observation (same code, time, developer)?
# 2. How do trajectories that share snapshots relate: identical, one inside the other, or partly overlapping?
# 3. In the export, how many prediction examples would nep_eval score more than once, and how would
#    the anchor counts change if each distinct example were scored once?
#
# Why it matters: trajectory_normalization.md §2 says a unit must not silently gain weight because the
# data repeats it, and §1 says shared identifiers do not establish a single task. This notebook only
# records observations. The decision belongs in docs/normalization_decisions.md.
#
# Privacy: every cell prints counts only, never IDs or code. Run from the normalization/ folder:
#
#     DECODE_SNAPSHOTS=<snapshots.parquet the export was built from> \
#     DECODE_EXPORT=../data/processed/decode_nep/v1 \
#     python notebooks/shared_snapshots.py
#
# The "# %%" cells also run one at a time in VS Code. The last cell writes the aggregate counts to
# results/shared_snapshots_<version>.csv, named after the export (rerunning replaces that file; the counts depend only on the hashed inputs).

# %%
from __future__ import annotations

import csv
import difflib
import hashlib
import itertools
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

SNAPSHOTS = Path(os.environ["DECODE_SNAPSHOTS"])
EXPORT = Path(os.environ["DECODE_EXPORT"])
# The context cap used in the Dec 3 loader check (nep_eval's build_schedule, anchor included).
# Shuyin has not yet confirmed the prompt's context length; the context-level counts below depend on it.
CONTEXT_CAP = 3
ID, SNAP = "outcome_completion_id", "edit_completion_id"

res: dict[str, object] = {}  # every aggregate count, in the order computed; written by the last cell


def show(prefix: str) -> None:
    """Print the counts whose names start with `prefix`."""
    for k, v in res.items():
        if k.startswith(prefix):
            print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")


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
VERSION = manifest["dataset_version"]  # outputs are named after the export, e.g. shared_snapshots_v1.csv
RESULTS = Path("results") / f"shared_snapshots_{VERSION}.csv"
print(f"export {VERSION}: both inputs match the manifest")

# %% [markdown]
# ## 1. How widespread is the sharing?
#
# One row = one snapshot of one trajectory, after seg.load dropped exact duplicate events.

# %%
snaps = pd.read_parquet(SNAPSHOTS, columns=[ID, "idx", SNAP, "edit_ts", "state_hash", "user_id", "outcome_ts"])
assert snaps[[ID, SNAP]].notna().all().all(), "missing trajectory or snapshot IDs"
assert not snaps.duplicated([ID, SNAP]).any(), "a snapshot appears twice in one trajectory"

trajectories_per_snapshot = snaps.groupby(SNAP)[ID].nunique()
snaps["is_shared"] = snaps[SNAP].map(trajectories_per_snapshot) > 1
shared = snaps[snaps["is_shared"]]
by_traj = snaps.groupby(ID)["is_shared"]

res["raw_snapshot_rows"] = len(snaps)
res["raw_trajectories"] = int(snaps[ID].nunique())
res["raw_distinct_snapshot_ids"] = int(snaps[SNAP].nunique())
res["raw_rows_whose_snapshot_is_in_another_trajectory"] = len(shared)
res["raw_share_of_rows_shared"] = round(len(shared) / len(snaps), 3)
res["raw_distinct_shared_snapshot_ids"] = int(shared[SNAP].nunique())
res["raw_trajectories_with_any_shared_row"] = int(by_traj.any().sum())
res["raw_trajectories_with_every_row_shared"] = int(by_traj.all().sum())
res["raw_most_trajectories_holding_one_snapshot"] = int(trajectories_per_snapshot.max())
buckets = pd.cut(trajectories_per_snapshot[trajectories_per_snapshot > 1], [1, 2, 3, 5, 10, float("inf")],
                 labels=["2", "3", "4-5", "6-10", "over_10"])
for label, n in buckets.value_counts().sort_index().items():
    res[f"raw_shared_snapshot_ids_held_by_{label}_trajectories"] = int(n)
show("raw_")

# %% [markdown]
# ## 1b. Are the copies the same observation?
#
# If a shared snapshot ID always has the same code, timestamp and developer, the copies are one recorded
# event listed under several trajectories, not different events that happen to share an ID.

# %%
copies = shared.groupby(SNAP)
res["copies_snapshot_ids_with_different_code"] = int((copies["state_hash"].nunique(dropna=False) > 1).sum())
res["copies_snapshot_ids_with_different_timestamp"] = int((copies["edit_ts"].nunique(dropna=False) > 1).sum())
res["copies_snapshot_ids_with_different_developer"] = int((copies["user_id"].nunique(dropna=False) > 1).sum())
show("copies_")

# %% [markdown]
# ## 1c. How do the copies with different code differ?
#
# Section 3 treats one snapshot ID as one model input, which is wrong for these IDs. This cell describes
# them, and section 3 counts how many repeated examples touch them.

# %%
differing_ids = set(copies["state_hash"].nunique(dropna=False).loc[lambda n: n > 1].index)
code = pd.read_parquet(SNAPSHOTS, columns=[SNAP, "is_empty", "edit_full_file"],
                       filters=[(SNAP, "in", sorted(differing_ids))])
code["length"] = code["edit_full_file"].fillna("").str.len()
per_id = code.groupby(SNAP).agg(any_empty=("is_empty", "any"), all_empty=("is_empty", "all"),
                                lengths=("length", "nunique"))
res["differing_ids_one_copy_empty_other_not"] = int((per_id["any_empty"] & ~per_id["all_empty"]).sum())
res["differing_ids_all_copies_nonempty_different_length"] = int((~per_id["any_empty"] & (per_id["lengths"] > 1)).sum())
res["differing_ids_all_copies_nonempty_same_length"] = int((~per_id["any_empty"] & (per_id["lengths"] == 1)).sum())


def shorter_copies_are_prefixes(texts: pd.Series) -> bool:
    """True if every shorter copy is the beginning of the longest copy, which looks like truncation (§4)."""
    longest = max(texts.fillna(""), key=len)
    return all(longest.startswith(t) for t in texts.fillna(""))


res["differing_ids_shorter_copy_is_start_of_longer"] = int(
    code.groupby(SNAP)["edit_full_file"].agg(shorter_copies_are_prefixes).sum())
same_after_crlf = code["edit_full_file"].fillna("").str.replace("\r\n", "\n").groupby(code[SNAP]).nunique() == 1
same_after_strip = code["edit_full_file"].fillna("").str.rstrip().groupby(code[SNAP]).nunique() == 1
res["differing_ids_equal_after_crlf_to_lf"] = int(same_after_crlf.sum())
res["differing_ids_equal_after_stripping_trailing_whitespace"] = int(same_after_strip.sum())
show("differing_")

# %% [markdown]
# ## 1d. Does each differing copy continue its own trajectory?
#
# One explanation for these IDs: the edit event is the same, but each trajectory stored the code of a
# different file or view (DECODE has no file identifier). If so, the copies should be dissimilar to each
# other while each copy resembles the previous snapshot of its own trajectory. Similarity is difflib's
# line ratio (autojunk off, as in nep_eval's diff_v1). Counts only.

# %%
def line_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False).ratio()


holders = snaps[snaps[SNAP].isin(differing_ids)]
texts = pd.read_parquet(SNAPSHOTS, columns=[ID, "idx", "edit_full_file"],
                        filters=[(ID, "in", sorted(set(holders[ID])))]).set_index([ID, "idx"])["edit_full_file"].fillna("")
between, continues = [], []
for snap_id, rows in holders.groupby(SNAP):
    copy_texts = [texts[(t, i)] for t, i in zip(rows[ID], rows["idx"])]
    between.append(min(line_ratio(a, b) for a, b in itertools.combinations(copy_texts, 2)))
    own_prev = []  # each copy's similarity to its own trajectory's previous snapshot, if it has one
    for (t, i), text in zip(zip(rows[ID], rows["idx"]), copy_texts):
        if (t, i - 1) in texts.index:
            own_prev.append(line_ratio(text, texts[(t, i - 1)]))
    others = [line_ratio(a, b) for a, b in itertools.combinations(copy_texts, 2)]
    # "Continues its own trajectory": every copy with a predecessor is closer to it than the copies are to each other.
    continues.append(bool(own_prev) and min(own_prev) > max(others))
between = pd.Series(between)
res["differing_ids_held_by_2_trajectories"] = int((holders.groupby(SNAP)[ID].nunique() == 2).sum())
res["differing_ids_held_by_3_or_more_trajectories"] = int((holders.groupby(SNAP)[ID].nunique() >= 3).sum())
res["differing_ids_with_2_code_versions"] = int((holders.groupby(SNAP)["state_hash"].nunique() == 2).sum())
res["differing_ids_with_3_or_more_code_versions"] = int((holders.groupby(SNAP)["state_hash"].nunique() >= 3).sum())
for lo, hi in ((0.0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)):
    res[f"differing_ids_least_similar_copies_line_ratio_{lo}_to_{min(hi, 1.0)}"] = int(between.between(lo, hi, inclusive="left").sum())
res["differing_ids_where_each_copy_is_closer_to_its_own_previous_snapshot"] = int(sum(continues))
show("differing_ids_")

# %% [markdown]
# ## 2. How do trajectories that share snapshots relate?
#
# For every pair of trajectories with at least one snapshot in common, compare their snapshot sets.
# When one sits inside the other, record where (start, end, middle, or scattered) and whose
# completion (`outcome_ts`) came later.

# %%
order = snaps.sort_values([ID, "idx"]).groupby(ID)[SNAP].apply(list)
sets = {t: frozenset(v) for t, v in order.items()}
completion_time = snaps.groupby(ID)["outcome_ts"].first()

pairs: set[tuple[str, str]] = set()
for holders in shared.groupby(SNAP)[ID].apply(lambda s: sorted(set(s))):
    pairs.update(itertools.combinations(holders, 2))


def position_of(inner: frozenset, outer: list[str]) -> str:
    """Where the inner trajectory's snapshots sit inside the outer trajectory's ordered snapshots."""
    pos = [i for i, s in enumerate(outer) if s in inner]
    if pos[-1] - pos[0] + 1 != len(pos):
        return "scattered"
    if pos[0] == 0:
        return "at_start"
    return "at_end" if pos[-1] == len(outer) - 1 else "in_middle"


def is_one_block(common: frozenset, seq: list[str]) -> bool:
    pos = [i for i, s in enumerate(seq) if s in common]
    return pos[-1] - pos[0] + 1 == len(pos)


kinds: Counter = Counter()
for a, b in pairs:
    sa, sb = sets[a], sets[b]
    if sa == sb:
        kinds["identical_snapshot_sets"] += 1
    elif sa < sb or sb < sa:
        inner, outer = (a, b) if sa < sb else (b, a)
        kinds[f"one_inside_other_{position_of(sets[inner], order[outer])}"] += 1
        ti, to = completion_time[inner], completion_time[outer]
        when = "unknown" if pd.isna(ti) or pd.isna(to) else ("later" if ti > to else "earlier" if ti < to else "same")
        kinds[f"one_inside_other_inner_completion_{when}"] += 1
    else:
        common = sa & sb
        block = is_one_block(common, order[a]) and is_one_block(common, order[b])
        kinds["partial_overlap_one_block" if block else "partial_overlap_scattered"] += 1

res["pairs_of_trajectories_sharing_snapshots"] = len(pairs)
for k in sorted(kinds):
    res[f"pairs_{k}"] = kinds[k]
show("pairs_")

# %% [markdown]
# ## 3. What would the export score more than once?
#
# nep_eval makes every step except the last an anchor (h = 1), and shows the model up to CONTEXT_CAP
# steps ending at the anchor. Two examples whose context and target are the same snapshots give the model
# exactly the same input (file_id is not used in the prompt; Dec 3 check of src/nep_eval), so scoring
# both only repeats one result. Examples with the same anchor and target but different earlier context
# are different prediction problems, and are counted separately. Each step is identified by its snapshot
# ID and a hash of its code, as in seg/copies.py, so copies of the 83 IDs above whose code differs are
# not counted as repeats.

# %%
rows = []  # one row per scheduled example: split, developer, piece, (anchor, target), (context..., target)
with (EXPORT / "trajectories.jsonl").open(encoding="utf-8") as f:
    for piece, line in enumerate(f):
        r = json.loads(line)
        ids = [(s["metadata"][SNAP], hashlib.sha256(s["files"][0]["content"].encode("utf-8")).hexdigest())
               for s in r["steps"]]
        for t in range(len(ids) - 1):
            context = tuple(ids[max(0, t - CONTEXT_CAP + 1): t + 1])
            rows.append((r["split"], r["developer_id"], piece, (ids[t], ids[t + 1]), context + (ids[t + 1],)))
ex = pd.DataFrame(rows, columns=["split", "developer", "piece", "anchor_target", "context_target"])

# Splitting by developer only prevents leakage if no snapshot crosses developers or splits.
steps = ex.assign(snapshot=ex["context_target"]).explode("snapshot")
steps["snapshot"] = steps["snapshot"].str[0]  # the snapshot ID, without the code hash
res["export_snapshot_ids_in_more_than_one_split"] = int((steps.groupby("snapshot")["split"].nunique() > 1).sum())
res["export_snapshot_ids_in_more_than_one_developer"] = int(
    (steps.groupby("snapshot")["developer"].nunique() > 1).sum())

seen_elsewhere = ex["context_target"].map(ex["context_target"].value_counts()) > 1
pieces_all_repeated = seen_elsewhere.groupby(ex["piece"]).all()
res["export_examples"] = len(ex)
res["export_pieces"] = int(ex["piece"].nunique())
res["export_pieces_whose_every_example_also_appears_in_another_piece"] = int(pieces_all_repeated.sum())
show("export_")

for split in ("train", "validation", "test"):
    g = ex[ex["split"] == split]
    same_pair = g["anchor_target"].value_counts()
    same_input = g["context_target"].value_counts()
    extra_by_dev = g.groupby("developer")["context_target"].agg(lambda s: len(s) - s.nunique())
    extra = int(extra_by_dev.sum())
    top = extra_by_dev.sort_values(ascending=False)
    res[f"{split}_examples"] = len(g)
    res[f"{split}_examples_whose_anchor_and_target_repeat"] = int(same_pair[same_pair > 1].sum())
    res[f"{split}_examples_whose_full_input_and_target_repeat"] = int(same_input[same_input > 1].sum())
    repeated = g[g["context_target"].map(same_input) > 1]
    res[f"{split}_repeated_examples_touching_an_id_with_differing_code"] = int(
        repeated["context_target"].map(lambda key: bool(differing_ids.intersection(i for i, _ in key))).sum())
    res[f"{split}_examples_if_each_distinct_input_scored_once"] = len(same_input)
    res[f"{split}_share_of_examples_that_are_extra_copies"] = round(1 - len(same_input) / len(g), 3)
    res[f"{split}_developers"] = int(g["developer"].nunique())
    res[f"{split}_developers_with_extra_copies"] = int((extra_by_dev > 0).sum())
    res[f"{split}_share_of_extra_copies_from_top_developer"] = round(top.iloc[0] / extra, 3) if extra else 0.0
    res[f"{split}_share_of_extra_copies_from_top_5_developers"] = round(top.iloc[:5].sum() / extra, 3) if extra else 0.0
    print(split)
    show(f"{split}_")

# %% [markdown]
# ## Save the aggregate counts (no IDs)

# %%
RESULTS.parent.mkdir(exist_ok=True)
with RESULTS.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["metric", "value"])
    w.writerow(["export_version", manifest["dataset_version"]])
    w.writerow(["snapshots_sha256", snapshots_sha])
    w.writerow(["trajectories_sha256", jsonl_sha])
    w.writerow(["context_cap", CONTEXT_CAP])
    for k, v in res.items():
        w.writerow([k, v])
print("wrote", RESULTS)
