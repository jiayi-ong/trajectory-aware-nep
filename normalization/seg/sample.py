"""Row 45: pick trajectories that cover each pattern, then build the row-46 labeling kit.

Usage:
    python -m seg.sample --features out/ --out out/labeling --target 70 --known-ids data/studied/rule_calibration.txt
--known-ids lists trajectories that are always included, one ID per line. The original kit used the two
rule-calibration trajectories; that file is gitignored because this repo is public.
Refuses to run if any of the files below already exists in --out, so filled-in sheets are never replaced.
Writes:
    sample_trajectories.csv   why each trajectory was picked
    sample_transitions.csv    the transitions to label
    label_sheet_A.xlsx / label_sheet_B.xlsx  identical blank sheets, one per reviewer
    review.html               rendered diffs: every transition of each sampled trajectory, labeled ones open
"""
from __future__ import annotations

import argparse
import html
import random
from difflib import HtmlDiff
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .files import read_id_file, refuse_to_overwrite
from .load import ID, STATE

GAP_SECONDS = 3600
PATTERNS = ["sharp_drop", "reversion", "long_gap", "variant_switch", "empty_state", "deletion_heavy",
            "refactor_like", "smooth"]
MAX_PER_TRAJ = 5


def summarize(feats: pd.DataFrame) -> pd.DataFrame:
    g = feats.groupby(ID)
    s = pd.DataFrame({
        "n_snapshots": g["n_snapshots"].first(),
        "min_line_sim": g["line_sim"].min(),
        "n_reversion": g["reversion"].sum(),
        "n_long_gap": g["dt_seconds"].apply(lambda x: int((x > GAP_SECONDS).sum())),
        "n_variant_switch": g["variant_switch"].sum(),
        "n_empty": g["empty_cur"].sum(),
        "added": g["added_lines"].sum(),
        "deleted": g["deleted_lines"].sum(),
        # big change that still keeps most tokens: renames / restructuring rather than new work
        "n_refactor_like": g.apply(lambda x: int(((x.line_sim < 0.7) & (x.token_jaccard > 0.85)).sum()),
                                   include_groups=False),
    })
    s["sharp_drop"] = s.min_line_sim < 0.5
    s["reversion"] = s.n_reversion > 0
    s["long_gap"] = s.n_long_gap > 0
    s["variant_switch"] = s.n_variant_switch > 0
    s["empty_state"] = s.n_empty > 0
    s["deletion_heavy"] = (s.deleted >= 20) & (s.deleted > 2 * s.added)
    s["refactor_like"] = s.n_refactor_like > 0
    s["smooth"] = (s.min_line_sim > 0.9) & ~s[[p for p in PATTERNS if p != "smooth"]].any(axis=1)
    q1, q2 = s.n_snapshots.quantile([1 / 3, 2 / 3])
    s["length_bucket"] = pd.cut(s.n_snapshots, [-1, q1, q2, float("inf")], labels=["short", "medium", "long"],
                                duplicates="drop").astype(str)
    return s


def pick_trajectories(summary: pd.DataFrame, per_pattern: int, seed: int, known_ids: list[str]) -> pd.DataFrame:
    rng = random.Random(seed)
    chosen: dict[str, str] = {}
    for k in known_ids:
        if k in summary.index:
            chosen[k] = "already investigated (GPT analysis)"
    orders = [("long", "medium", "short"), ("short", "long", "medium"), ("medium", "short", "long")]
    for pi, p in enumerate(PATTERNS):
        pool = [t for t in summary.index[summary[p]] if t not in chosen]
        rng.shuffle(pool)
        # spread across length buckets: take round-robin from short/medium/long
        by_bucket = {b: [t for t in pool if summary.at[t, "length_bucket"] == b] for b in ("short", "medium", "long")}
        taken = 0
        while taken < per_pattern and any(by_bucket.values()):
            for b in orders[pi % 3]:  # rotate which length bucket goes first, so short ones get in too
                if by_bucket[b] and taken < per_pattern:
                    chosen[by_bucket[b].pop()] = p
                    taken += 1
    out = summary.loc[list(chosen)].copy()
    out["picked_for"] = [chosen[t] for t in out.index]
    return out


def pick_transitions(feats: pd.DataFrame, trajs: pd.DataFrame, target: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    picks = []
    for tid in trajs.index:
        f = feats[feats[ID] == tid]
        flagged = f[(f.line_sim < 0.7) | f.reversion | (f.dt_seconds > GAP_SECONDS) | f.variant_switch | f.empty_cur]
        idx = list(flagged.to_idx)[:MAX_PER_TRAJ - 1]
        rest = [i for i in f.to_idx if i not in idx]
        rng.shuffle(rest)
        idx += rest[: max(1, min(2, MAX_PER_TRAJ - len(idx)))]  # one or two unflagged, so labels aren't all edge cases
        picks += [(tid, int(i)) for i in sorted(idx)]
    if len(picks) > target:  # trim longest contributors first, never below 2 per trajectory
        while len(picks) > target:
            counts = pd.Series([p[0] for p in picks]).value_counts()
            top = counts.index[0]
            if counts.iloc[0] <= 2:
                break
            drop = [p for p in picks if p[0] == top][-1]
            picks.remove(drop)
    df = pd.DataFrame(picks, columns=[ID, "to_idx"])
    df["transition_id"] = [f"T{n:03d}" for n in range(1, len(df) + 1)]
    return df


LABEL_COLS = [
    ("transition_id", 12), ("trajectory", 40), ("from_idx", 9), ("to_idx", 8), ("minutes_since_prev", 12),
    ("related (Y/N/unsure)", 14), ("what changed (short)", 40), ("undoes earlier change? (idx or blank)", 18),
    ("boundary here? (Y/N)", 14), ("confidence (1-3)", 12), ("apparent intent", 30), ("notes", 40),
]


def write_sheet(path: Path, trans: pd.DataFrame, feats: pd.DataFrame, reviewer: str):
    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    ws.append([c for c, _ in LABEL_COLS])
    for col, (_, w) in enumerate(LABEL_COLS, 1):
        ws.column_dimensions[ws.cell(1, col).column_letter].width = w
        ws.cell(1, col).font = Font(bold=True, color="FFFFFF")
        ws.cell(1, col).fill = PatternFill("solid", fgColor="1F3A5F")
        ws.cell(1, col).alignment = Alignment(wrap_text=True, vertical="top")
    f = feats.set_index([ID, "to_idx"])
    for _, r in trans.iterrows():
        dt = f.at[(r[ID], r.to_idx), "dt_seconds"]
        ws.append([r.transition_id, r[ID], int(r.to_idx) - 1, int(r.to_idx), round(dt / 60, 1)] + [None] * 7)
    n = len(trans) + 1
    for rng_, opts in ((f"F2:F{n}", '"Y,N,unsure"'), (f"I2:I{n}", '"Y,N"'), (f"J2:J{n}", '"1,2,3"')):
        dv = DataValidation(type="list", formula1=opts, allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(rng_)
    ws.freeze_panes = "F2"
    info = wb.create_sheet("about")
    info.append(["reviewer", reviewer])
    info.append(["instructions", "See labeling_guide.md. Open review.html side by side; label only the rows in this sheet."])
    wb.save(path)


def write_review_html(path: Path, trans: pd.DataFrame, snaps: pd.DataFrame, trajs: pd.DataFrame):
    hd = HtmlDiff(wrapcolumn=90)
    labeled = {(r[ID], int(r.to_idx)): r.transition_id for _, r in trans.iterrows()}
    parts = ["<html><head><meta charset='utf-8'><title>Trajectory review</title><style>",
             "body{font-family:system-ui,sans-serif;margin:24px;max-width:1500px}"
             "table.diff{font-family:ui-monospace,monospace;font-size:12px;border-collapse:collapse}"
             ".diff_header{background:#eee}.diff_next{display:none}.diff_add{background:#cfc}"
             ".diff_chg{background:#ffa}.diff_sub{background:#fcc}"
             "details{margin:6px 0;border:1px solid #ddd;border-radius:6px;padding:4px 10px}"
             "details.lab{border:2px solid #c60}summary{cursor:pointer}.tag{background:#c60;color:#fff;"
             "padding:1px 6px;border-radius:4px;margin-right:6px}h2{margin-top:40px}</style></head><body>",
             "<h1>Trajectory review</h1><p>Each trajectory lists every transition in order. Orange = in your label "
             "sheet (open by default). Others are there for context, e.g. to see whether a change is undone later. "
             "Detector features are hidden on purpose.</p>"]
    for tid in trajs.index:
        g = snaps[snaps[ID] == tid].sort_values("idx")
        states = [("" if e else str(s)) for s, e in zip(g[STATE], g["is_empty"])]
        ts = list(g["edit_ts"])
        parts.append(f"<h2>{html.escape(tid)}</h2><p>{len(states)} snapshots · "
                     f"{html.escape(str(ts[0]))} → {html.escape(str(ts[-1]))}</p>")
        parts.append(f"<details><summary>Initial state S0 ({len(states[0].splitlines())} lines)</summary>"
                     f"<pre>{html.escape(states[0][:20000])}</pre></details>")
        lab_here = [i for (t, i) in labeled if t == tid]
        show = set(range(1, len(states)))
        if len(states) > 40:  # long trajectory: only show context around labeled transitions
            show = {j for i in lab_here for j in range(i - 3, i + 4) if 1 <= j < len(states)}
            parts.append(f"<p><i>Long trajectory: showing ±3 transitions around labeled ones "
                         f"({len(show)} of {len(states) - 1}).</i></p>")
        for i in sorted(show):
            key = (tid, i)
            mins = (ts[i] - ts[i - 1]).total_seconds() / 60
            tag = f"<span class='tag'>{labeled[key]}</span>" if key in labeled else ""
            empty = " · <b>EMPTY snapshot</b>" if not states[i] else ""
            diff = hd.make_table(states[i - 1].splitlines(), states[i].splitlines(), f"S{i - 1}", f"S{i}",
                                 context=True, numlines=3)
            parts.append(f"<details class='{'lab' if tag else ''}' {'open' if tag else ''}><summary>{tag}"
                         f"S{i - 1} → S{i} · +{mins:.1f} min{empty}</summary>{diff}</details>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="out", help="folder with snapshots.parquet + transition_features.parquet")
    ap.add_argument("--out", default="out/labeling")
    ap.add_argument("--target", type=int, default=70, help="target number of transitions to label")
    ap.add_argument("--per-pattern", type=int, default=2)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--known-ids", required=True,
                    help="text file of trajectory IDs to always include, one per line (local, never committed)")
    a = ap.parse_args(argv)
    src, out = Path(a.features), Path(a.out)
    known_ids = read_id_file(a.known_ids)
    refuse_to_overwrite([out / n for n in ("sample_trajectories.csv", "sample_transitions.csv",
                                           "label_sheet_A.xlsx", "label_sheet_B.xlsx", "review.html")])
    out.mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet(src / "transition_features.parquet")
    snaps = pd.read_parquet(src / "snapshots.parquet")
    summary = summarize(feats)
    per = a.per_pattern
    while True:  # widen per-pattern picks until the transition target is reached (or the pool runs out)
        trajs = pick_trajectories(summary, per, a.seed, known_ids)
        trans = pick_transitions(feats, trajs, a.target, a.seed)
        if len(trans) >= a.target * 0.85 or len(trajs) >= len(summary) or per > 20:
            break
        per += 1
    trajs.to_csv(out / "sample_trajectories.csv")
    trans.merge(feats, on=[ID, "to_idx"]).to_csv(out / "sample_transitions.csv", index=False)
    write_sheet(out / "label_sheet_A.xlsx", trans, feats, "A")
    write_sheet(out / "label_sheet_B.xlsx", trans, feats, "B")
    write_review_html(out / "review.html", trans, snaps, trajs)
    print(f"{len(trajs)} trajectories, {len(trans)} transitions")
    print(trajs["picked_for"].value_counts().to_string())
    print(trajs["length_bucket"].value_counts().to_string())


if __name__ == "__main__":
    main()
