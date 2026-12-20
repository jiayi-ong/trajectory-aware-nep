"""Export DECODE trajectories in nep_eval's data format (team repo, iteration-1 design spec section 6).

One JSONL line per trajectory piece, plus manifest.yaml and the reports. Steps, in order:
1. Order each DECODE trajectory (outcome_completion_id) by snapshot idx.
2. Cut it into pieces at every gap longer than --gap-hours. This is a filter, so that no example spans a long
   gap. It is not a claimed workflow boundary. With --cut-at rules or both, also cut at the detector's
   boundaries (unvalidated, so off by default).
3. Inside each piece only, merge runs of consecutive, nearly identical snapshots taken seconds apart. The run's
   last snapshot is kept. The horizon is then counted in merged steps.
4. Drop pieces with fewer than --min-steps steps after merging.
5. Split by developer (user_id), seeded hash. Developers of trajectories the team has studied go to train.

Writes only to --out, which must not exist yet. Never commit the output: it contains code from DECODE.

    python -m seg.export --snapshots S --features F --segments G --out DIR [--studied FILE ...]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .files import file_sha256, git_version
from .load import ID, STATE

SPLITS = ("train", "validation", "test")


def split_of(user: str, seed: str, ratios: tuple[float, float, float]) -> str:
    u = int(hashlib.sha256(f"{seed}:{user}".encode()).hexdigest()[:15], 16) / 16 ** 15
    return "train" if u < ratios[0] else "validation" if u < ratios[0] + ratios[1] else "test"


def plan_pieces(g: pd.DataFrame, a) -> list[dict]:
    """Return the pieces of one trajectory: kept snapshot rows, merge counts and cut reasons."""
    n = len(g)
    ts = g["edit_ts"].to_numpy()
    dt = np.r_[np.nan, (ts[1:] - ts[:-1]) / np.timedelta64(1, "s")]
    sim = g["char_sim"].to_numpy()
    rule_cut = g["rule_boundary"].to_numpy()
    cuts, reasons = [0], ["start"]
    for i in range(1, n):
        why = []
        if a.gap_hours is not None and dt[i] > a.gap_hours * 3600:
            why.append("gap")
        if a.cut_at in ("rules", "both") and rule_cut[i]:
            why.append("rules")
        if why:
            cuts.append(i)
            reasons.append("+".join(why))
    out = []
    for k, (s, e) in enumerate(zip(cuts, cuts[1:] + [n])):
        keep, merged, run_start = [], [], None
        for i in range(s, e):
            if (keep and dt[i] <= a.merge_max_gap_s and sim[i] >= a.merge_min_sim
                    and (ts[i] - ts[run_start]) / np.timedelta64(1, "s") <= a.merge_max_span_s):
                keep[-1], merged[-1] = i, merged[-1] + 1  # the run's last snapshot stands for the run
            else:
                keep.append(i)
                merged.append(1)
                run_start = i
        out.append(dict(piece=k, rows=keep, merged=merged, cut_reason=reasons[k], n_raw=e - s))
    return out


def load_inputs(a) -> pd.DataFrame:
    snaps = pd.read_parquet(a.snapshots)
    missing = [c for c in (ID, "idx", "edit_ts", STATE, "user_id", "edit_completion_id") if c not in snaps]
    if missing:
        raise SystemExit(f"snapshots file lacks {missing}")
    if snaps["user_id"].isna().any():
        raise SystemExit(f"{int(snaps['user_id'].isna().sum())} snapshots have no user_id; cannot split by developer")
    feats = pd.read_parquet(a.features, columns=[ID, "to_idx", "char_sim"]).rename(columns={"to_idx": "idx"})
    d = snaps.merge(feats, on=[ID, "idx"], how="left")
    d["char_sim"] = d["char_sim"].fillna(0.0)  # missing features: never merge
    d["rule_boundary"] = False
    d["rule_segment"] = pd.NA
    if a.segments:
        seg = pd.read_parquet(a.segments, columns=[ID, "segment_no", "start_idx", "end_idx"])
        rows = [(t, i, no) for t, no, s0, e0 in seg.itertuples(index=False) for i in range(int(s0), int(e0) + 1)]
        lab = pd.DataFrame(rows, columns=[ID, "idx", "seg_no"])
        d = d.merge(lab, on=[ID, "idx"], how="left")
        d["rule_segment"] = d.pop("seg_no").astype("Int64")
        prev = d.groupby(ID)["rule_segment"].shift()
        d["rule_boundary"] = (d["rule_segment"].notna() & prev.notna() & (d["rule_segment"] != prev)).astype(bool)
    return d.sort_values([ID, "idx"]).reset_index(drop=True)


def all_pieces(d: pd.DataFrame, a) -> list[tuple[str, pd.DataFrame, dict]]:
    return [(tid, g, p) for tid, g in d.groupby(ID, sort=True) for p in plan_pieces(g, a)]


def cutoff_report(d: pd.DataFrame, a, out: Path) -> None:
    """How much data each gap cutoff and minimum length keeps, single-snapshot trajectories included."""
    raw_snaps, raw_traj = len(d), d[ID].nunique()
    rows = []
    for gap in (None, 8.0, 4.0, 2.0, 1.0, 0.5):
        b = argparse.Namespace(**{**vars(a), "gap_hours": gap})
        ps = [(p, tid) for tid, _, p in all_pieces(d, b)]
        lens = np.array([len(p["rows"]) for p, _ in ps])
        raw = np.array([p["n_raw"] for p, _ in ps])
        tids = np.array([t for _, t in ps])
        for m in range(1, 9):
            k = lens >= m
            rows.append(dict(gap_hours="none" if gap is None else gap, min_steps=m, pieces=int(k.sum()),
                             source_trajectories=len(set(tids[k])), steps=int(lens[k].sum()),
                             anchors=int((lens[k] - 1).sum()),
                             raw_snapshots_kept_pct=round(100 * raw[k].sum() / raw_snaps, 1),
                             raw_trajectories=raw_traj, raw_snapshots=raw_snaps))
    pd.DataFrame(rows).to_csv(out / "cutoff_report.csv", index=False)


def yaml_str(x) -> str:
    return json.dumps(x, ensure_ascii=False)  # a JSON string is a valid YAML double-quoted scalar


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--features", required=True, help="transition_features.parquet from the current seg.features")
    ap.add_argument("--segments", help="segments.parquet from seg.detect; recorded per step, and cut at with --cut-at")
    ap.add_argument("--detector", default="rules-offline", help="name recorded for --segments")
    # segments.parquet records no code version (seg.detect writes none), and this repo's git HEAD says
    # nothing about the commit that produced it. So the version is stated explicitly, never inferred.
    ap.add_argument("--detector-version", help="commit that produced --segments, e.g. e7edadf; required with it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut-at", choices=["gaps", "rules", "both"], default="gaps")
    ap.add_argument("--gap-hours", type=float, default=2.0)
    ap.add_argument("--merge-max-gap-s", type=float, default=10.0)
    ap.add_argument("--merge-min-sim", type=float, default=0.98)
    ap.add_argument("--merge-max-span-s", type=float, default=60.0)
    ap.add_argument("--min-steps", type=int, default=4, help="h + 3 for a two-diff prompt at h = 1")
    ap.add_argument("--split-ratios", default="0.70,0.15,0.15")
    ap.add_argument("--split-seed", default="nep-v0")
    ap.add_argument("--studied", nargs="*", default=[], help="text files of studied trajectory IDs, one per line")
    ap.add_argument("--dataset-version", default="v0")
    a = ap.parse_args(argv)
    if a.cut_at != "gaps" and not a.segments:
        ap.error("--cut-at rules/both needs --segments")
    if a.segments and not a.detector_version:
        ap.error("--segments needs --detector-version (the commit that produced the segments file)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    ratios = tuple(float(x) for x in a.split_ratios.split(","))
    assert len(ratios) == 3 and abs(sum(ratios) - 1) < 1e-9

    d = load_inputs(a)
    studied = {}
    for f in a.studied:
        for line in Path(f).read_text(encoding="utf-8").split():
            studied.setdefault(line.strip(), Path(f).stem)
    user_of = d.groupby(ID)["user_id"].first()
    if (d.groupby(ID)["user_id"].nunique() > 1).any():
        raise SystemExit("a trajectory has more than one user_id")
    forced = {user_of[t] for t in studied if t in user_of.index}
    users = sorted(d["user_id"].unique())
    split = {u: ("train" if u in forced else split_of(u, a.split_seed, ratios)) for u in users}

    pieces = all_pieces(d, a)
    version = git_version()
    detector = f"{a.detector}@{a.detector_version}" if a.segments else None
    counts = {s: dict(developers=set(), developers_assigned=0, pieces=0, steps=0, anchors=0,
                      source_trajectories=set()) for s in SPLITS}
    dropped = dict(pieces_below_min_steps=0, snapshots_in_dropped_pieces=0)
    edit_use: dict[str, int] = {}
    with open(out / "trajectories.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for tid, g, p in pieces:
            if len(p["rows"]) < a.min_steps:
                dropped["pieces_below_min_steps"] += 1
                dropped["snapshots_in_dropped_pieces"] += p["n_raw"]
                continue
            r = g.iloc[p["rows"]]
            user = str(r["user_id"].iloc[0])
            s = split[user]
            ts = r["edit_ts"].tolist()
            steps = []
            for j, (row, m) in enumerate(zip(r.itertuples(index=False), p["merged"])):
                code = getattr(row, STATE)
                empty = bool(row.is_empty)
                steps.append({"step_index": j,
                              "files": [{"file_id": f"decode/{tid}", "content": "" if empty else str(code),
                                         "cursor": None}],
                              "metadata": {"source_idx": int(row.idx), "edit_completion_id": row.edit_completion_id,
                                           "timestamp": ts[j].isoformat(),
                                           "seconds_since_prev": None if j == 0 else (ts[j] - ts[j - 1]).total_seconds(),
                                           "merged_snapshots": m, "empty_placeholder": empty,
                                           "rule_segment": None if pd.isna(row.rule_segment) else int(row.rule_segment)}})
                edit_use[row.edit_completion_id] = edit_use.get(row.edit_completion_id, 0) + 1
            rec = {"trajectory_id": f"{tid}:p{p['piece']}", "developer_id": user, "work_id": tid, "split": s,
                   "language": "", "metadata": {"source_trajectory": tid, "piece": p["piece"],
                                                "cut_reason": p["cut_reason"], "raw_snapshots": p["n_raw"],
                                                "detector": detector, "model": str(r["model"].iloc[0]) if "model" in r else None},
                   "steps": steps}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            c = counts[s]
            c["pieces"] += 1
            c["steps"] += len(steps)
            c["anchors"] += len(steps) - 1
            c["source_trajectories"].add(tid)
            c["developers"].add(user)
    for s in SPLITS:
        # developers: those with at least one exported piece, i.e. what nep_eval sees and clusters on.
        # developers_assigned: all developers the hash put in this split, including those whose pieces
        # were all dropped by --min-steps. Only the first is the size of the split.
        counts[s]["developers"] = len(counts[s]["developers"])
        counts[s]["developers_assigned"] = sum(1 for u in users if split[u] == s)
        counts[s]["source_trajectories"] = len(counts[s]["source_trajectories"])

    normalization = (f"v0: pieces cut at gaps > {a.gap_hours} h (a filter, not a claimed boundary)"
                     + ("" if a.cut_at == "gaps" else f" and at {a.detector} boundaries")
                     + f"; within pieces, consecutive snapshots <= {a.merge_max_gap_s:g} s apart with char_sim >= "
                     f"{a.merge_min_sim:g} merged (last kept, run span <= {a.merge_max_span_s:g} s); pieces with "
                     f"< {a.min_steps} steps dropped; empty/'None' states written as ''; code otherwise as stored; "
                     f"split by developer, seeded hash '{a.split_seed}' {a.split_ratios}, studied developers in train")
    jsonl_sha = file_sha256(out / "trajectories.jsonl")
    with open(out / "manifest.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"dataset_name: {yaml_str('decode_nep')}\n")
        f.write(f"dataset_version: {yaml_str(a.dataset_version)}\n")
        f.write(f"normalization: {yaml_str(normalization)}\n")
        f.write(f"source: {yaml_str('jtliang/decode (gated, research use only)')}\n")
        f.write(f"exporter: {yaml_str('decode-nep-capstone seg.export @ ' + version)}\n")
        if detector:
            f.write(f"detector: {yaml_str(detector)}\n")
        f.write(f"trajectories_sha256: {yaml_str(jsonl_sha)}\n")
        f.write("inputs_sha256:\n")
        for name in ("snapshots", "features", "segments"):
            if getattr(a, name):
                f.write(f"  {name}: {yaml_str(file_sha256(Path(getattr(a, name))))}\n")
    shared_steps = sum(1 for v in edit_use.values() if v > 1)
    report = dict(params={k: v for k, v in vars(a).items()}, exporter_version=version,
                  raw=dict(trajectories=int(d[ID].nunique()), snapshots=len(d),
                           single_snapshot_trajectories=int((d.groupby(ID).size() == 1).sum()),
                           developers=len(users)),
                  pieces_before_min_steps=len(pieces),
                  cuts=dict(pd.Series([p["cut_reason"] for _, _, p in pieces]).value_counts().to_dict()),
                  snapshots_merged_away=int(sum(sum(p["merged"]) - len(p["merged"]) for _, _, p in pieces)),
                  dropped=dropped, splits=counts,
                  studied=dict(trajectories=len(studied), found=sum(t in user_of.index for t in studied),
                               developers_forced_to_train=len(forced)),
                  edit_ids_in_more_than_one_exported_step=shared_steps,
                  trajectories_sha256=jsonl_sha)
    (out / "export_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    with open(out / "studied_trajectories.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trajectory_id", "source", "developer_split"])
        for t, src in sorted(studied.items()):
            w.writerow([t, src, split.get(user_of.get(t), "not in data")])
    cutoff_report(d, a, out)
    print(json.dumps({k: report[k] for k in ("raw", "pieces_before_min_steps", "cuts", "snapshots_merged_away",
                                             "dropped", "splits", "studied")}, indent=1, default=str))


if __name__ == "__main__":
    main()
