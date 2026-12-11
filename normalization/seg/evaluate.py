"""Row 46 + 67: merge the two reviewers' sheets, then score detectors against the agreed labels.

    python -m seg.evaluate merge --a label_sheet_A.xlsx --b label_sheet_B.xlsx --out merged_labels.xlsx
        -> agreement (Cohen's kappa) + a sheet with final_boundary pre-filled where reviewers agree.
           Resolve the blank (disputed) rows by hand, then:
    python -m seg.evaluate score --features out/ --labels merged_labels.xlsx --out out/eval \
        --known-ids data/studied/rule_calibration.txt
        -> tunes theta/gap on half the labeled trajectories, reports the held-out half. Trajectories in
           --known-ids (local, never committed) always go to the tuning half.
    (--truth truth.csv instead of --labels for the synthetic test set: every unlisted transition = no boundary)
Both commands refuse to run if an output file already exists, so a merge is never replaced without warning.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd

from .detect import RuleParams, add_variant_context, detect_pelt, detect_rules
from .files import read_id_file, refuse_to_overwrite
from .load import ID

YES = {"y", "yes", "true", "1"}


# ---------------------------------------------------------------- agreement
def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def read_sheet(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="labels")
    df = df.rename(columns={"trajectory": ID, "boundary here? (Y/N)": "boundary",
                            "confidence (1-3)": "confidence"})
    df["boundary"] = df["boundary"].astype(str).str.strip().str.lower()
    return df


def merge(a_path: str, b_path: str, out: str) -> dict:
    refuse_to_overwrite([Path(out)])
    a, b = read_sheet(a_path), read_sheet(b_path)
    m = a[["transition_id", ID, "from_idx", "to_idx", "boundary", "confidence", "what changed (short)"]].merge(
        b[["transition_id", "boundary", "confidence", "what changed (short)"]], on="transition_id", suffixes=("_A", "_B"))
    both = m[m.boundary_A.isin(["y", "n"]) & m.boundary_B.isin(["y", "n"])]
    k = cohen_kappa(list(both.boundary_A == "y"), list(both.boundary_B == "y"))
    m["agree"] = m.boundary_A == m.boundary_B
    m["final_boundary"] = m.boundary_A.where(m.agree & m.boundary_A.isin(["y", "n"]))
    m.to_excel(out, index=False, sheet_name="labels")
    stats = {"labeled_by_both": len(both), "kappa": round(k, 3),
             "raw_agreement": round(float((both.boundary_A == both.boundary_B).mean()), 3) if len(both) else None,
             "disputed_to_resolve": int((~m.agree).sum())}
    print(json.dumps(stats, indent=2))
    return stats


# ---------------------------------------------------------------- scoring
def load_labels(features: pd.DataFrame, labels: str | None, truth: str | None) -> pd.DataFrame:
    if truth:
        t = pd.read_csv(truth)
        lab = features[[ID, "to_idx"]].copy()
        lab["label"] = lab.set_index([ID, "to_idx"]).index.isin(t.set_index([ID, "to_idx"]).index)
        return lab
    m = pd.read_excel(labels, sheet_name="labels")
    m = m[m.final_boundary.astype(str).str.lower().isin(["y", "n"])]
    return pd.DataFrame({ID: m[ID], "to_idx": m.to_idx.astype(int),
                         "label": m.final_boundary.astype(str).str.lower().isin(YES)})


def split_half(tid: str, known_ids: set[str]) -> str:
    if tid in known_ids:  # studied before labeling (rules were calibrated on one), so never held out
        return "tune"
    return "tune" if int(hashlib.md5(tid.encode()).hexdigest(), 16) % 2 == 0 else "heldout"


def prf(pred: pd.DataFrame, lab: pd.DataFrame, tol: int) -> dict:
    """Precision/recall over LABELED transitions. With tol=1, a predicted boundary at t counts as correct if
    a labeled boundary is at t±1, and a labeled boundary is found if any prediction is at t±1."""
    p = pred.set_index([ID, "to_idx"]).boundary
    lab_true = set(map(tuple, lab.loc[lab.label, [ID, "to_idx"]].values))
    lab_all = set(map(tuple, lab[[ID, "to_idx"]].values))
    pred_true = {k for k, v in p.items() if v}
    near = lambda k, S: any((k[0], k[1] + d) in S for d in range(-tol, tol + 1))
    pred_on_labeled = [k for k in pred_true if k in lab_all]
    tp_p = sum(near(k, lab_true) for k in pred_on_labeled)
    tp_r = sum(near(k, pred_true) for k in lab_true)
    prec = tp_p / len(pred_on_labeled) if pred_on_labeled else 0.0
    rec = tp_r / len(lab_true) if lab_true else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "n_labeled": len(lab_all), "n_true": len(lab_true), "n_pred_on_labeled": len(pred_on_labeled)}


def score(features_dir: str, labels: str | None, truth: str | None, out: str, known_ids: set[str]) -> pd.DataFrame:
    o = Path(out)
    refuse_to_overwrite([o / "detector_scores.csv", o / "best_params.json", o / "report.md"])
    feats = add_variant_context(pd.read_parquet(Path(features_dir) / "transition_features.parquet"))
    lab = load_labels(feats, labels, truth)
    lab["split"] = lab[ID].map(lambda t: split_half(t, known_ids))
    tune, held = lab[lab.split == "tune"], lab[lab.split == "heldout"]
    if tune.label.sum() == 0 or held.label.sum() == 0:
        print("warning: one half has no positive labels; tuning/held-out numbers will be unstable")
    rows, best = [], {}
    for mode in ("online", "offline"):
        grid = []
        for th, gh in itertools.product([0.3, 0.4, 0.5, 0.6, 0.7], [0.5, 1, 2, 4, 8]):
            pred = detect_rules(feats, RuleParams(theta=th, gap_hours=gh, mode=mode))
            grid.append(((prf(pred, tune, 0)["f1"], -abs(th - 0.5), -abs(gh - 2)), th, gh, pred))
        _, th, gh, pred = max(grid, key=lambda x: x[0])
        best[mode] = {"theta": th, "gap_hours": gh}
        for tol in (0, 1):
            rows.append({"detector": f"rules-{mode}", "theta": th, "gap_hours": gh, "tolerance": tol,
                         **{f"tune_{k}": v for k, v in prf(pred, tune, tol).items() if k in ("f1",)},
                         **prf(pred, held, tol)})
    pens = [0.05, 0.1, 0.2, 0.5, 1.0]
    pg = [(prf(detect_pelt(feats, pen), tune, 0)["f1"], pen) for pen in pens]
    pen = max(pg)[1]
    pred = detect_pelt(feats, pen)
    for tol in (0, 1):
        rows.append({"detector": "pelt", "pen": pen, "tolerance": tol,
                     "tune_f1": prf(pred, tune, tol)["f1"], **prf(pred, held, tol)})
    res = pd.DataFrame(rows)
    o.mkdir(parents=True, exist_ok=True)
    res.to_csv(o / "detector_scores.csv", index=False)
    (o / "best_params.json").write_text(json.dumps(best, indent=2))
    md = ["# Detector vs. labels (held-out half)", "",
          f"Labeled transitions: {len(lab)} ({int(lab.label.sum())} boundaries); "
          f"tune {len(tune)} / held-out {len(held)}, split by trajectory.", "",
          res.to_markdown(index=False), "",
          "rules-online uses only past information (safe for live inference). rules-offline also uses "
          "`future_return_sim`; PELT sees the whole trajectory. Treat thresholds as provisional: the labeled set is small."]
    (o / "report.md").write_text("\n".join(md))
    print("\n".join(md))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--a", required=True)
    m.add_argument("--b", required=True)
    m.add_argument("--out", default="merged_labels.xlsx")
    s = sub.add_parser("score")
    s.add_argument("--features", default="out")
    s.add_argument("--labels")
    s.add_argument("--truth")
    s.add_argument("--out", default="out/eval")
    s.add_argument("--known-ids", required=True,
                   help="text file of trajectory IDs that always go to the tuning half (local, never committed)")
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        merge(a.a, a.b, a.out)
    else:
        score(a.features, a.labels, a.truth, a.out, set(read_id_file(a.known_ids)))


if __name__ == "__main__":
    main()
