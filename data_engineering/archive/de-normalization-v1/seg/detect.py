"""Row 66: boundary detector over the row-65 features (no LLM, no all-pairs comparison).

Two detectors:
  rules  - weighted signals; `online` mode uses only past information, `offline` mode may also
           look ahead (detours that return, block-style outcome-variant switches).
  pelt   - change-point detection (ruptures PELT) on each trajectory's drift-from-S0 series. Offline only.

Calibration notes from the full DECODE run (47,772 transitions):
  - outcome-variant switches occur on 36% of transitions and mostly interleave (A B A B), with almost the
    same similarity distribution as non-switches -> a switch alone is NOT evidence of a new activity.
    Only the first appearance of a new variant counts (weakly); block-style switches count more, offline.
  - 11% of transitions follow a gap > 2 h, so a gap alone is weak evidence; it counts fully only with a
    large rewrite. Defaults were sanity-checked against the GPT reading of one rule-calibration
    trajectory (3 phases + a detour; its ID is in the local data/studied/rule_calibration.txt, never committed).

Usage:
    python -m seg.detect --features out/ --out out/ [--theta 0.5 --gap-hours 2 --mode online]

Writes transition_predictions.parquet, segments.parquet and detect_params.json (detector name, parameters,
code version and hashes of the input and outputs) to --out, refusing to overwrite any of them.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .files import file_sha256, git_version, refuse_to_overwrite
from .load import ID

ONLINE_SAFE = {"new_variant": True, "gap+change": True, "gap_only": True, "rewrite": True,
               "new_region": True, "returns_to_earlier": True, "variant_block": False, "detour_returns": False, "pelt": False}


@dataclass
class RuleParams:
    theta: float = 0.5             # line similarity below this = large rewrite
    gap_hours: float = 2.0         # Oct 22: treat 1-3 h windows as one activity
    gap_change_sim: float = 0.7    # a gap counts fully only with a large rewrite (calibrated on that trajectory)
    refactor_tokens: float = 0.85  # token Jaccard above this = mostly same tokens (rename/move), not new work
    return_sim: float = 0.8        # offline: a future state this similar to the pre-transition state...
    return_gain: float = 0.3       # ...and this much more similar than S_i was = detour that comes back
    w_new_variant: float = 0.5
    w_variant_block: float = 0.25  # offline extra when the old variant never comes back (variant evidence alone never splits)
    mode: str = "online"           # or "offline"


def add_variant_context(feats: pd.DataFrame) -> pd.DataFrame:
    """new_variant (online): S_i's outcome variant never seen earlier in the trajectory.
    variant_block (offline): ...and the previous variant never reappears afterwards."""
    f = feats.sort_values([ID, "to_idx"]).copy()
    out_new, out_block = [], []
    for _, g in f.groupby(ID, sort=False):
        vp, vc = g.outcome_variant_prev.to_numpy(), g.outcome_variant_cur.to_numpy()
        seen = {vp[0]} if len(vp) else set()
        later = [set(vc[k + 1:]) for k in range(len(vc))]
        for k in range(len(vc)):
            new = bool(vc[k] != vp[k] and vc[k] not in seen)
            out_new.append(new)
            out_block.append(bool(new and vp[k] not in later[k]))
            seen.add(vc[k])
    f["new_variant"], f["variant_block"] = out_new, out_block
    return f


def detect_rules(feats: pd.DataFrame, p: RuleParams) -> pd.DataFrame:
    f = feats if "new_variant" in feats else add_variant_context(feats)
    gap = f.dt_seconds > p.gap_hours * 3600
    sig = {
        "new_variant": f.new_variant.to_numpy() * p.w_new_variant,
        "gap+change": (gap & (f.line_sim < p.gap_change_sim)).to_numpy() * 1.0,
        "gap_only": (gap & (f.line_sim >= p.gap_change_sim)).to_numpy() * 0.5,
    }
    rewrite = (f.line_sim < p.theta) & ~f.reversion & (f.token_jaccard < p.refactor_tokens)
    sig["rewrite"] = rewrite.to_numpy() * 1.0
    sig["new_region"] = (rewrite & (f.def_overlap_prev_transition.fillna(1) == 0)).to_numpy() * 0.25
    score = sum(sig.values())
    # S_i is a return to earlier code (e.g. after a detour): continuity with earlier work, not a new activity.
    back = f.reversion.to_numpy()
    score = np.where(back, score * 0.3, score)
    detour = np.zeros(len(f), dtype=bool)
    if p.mode == "offline":
        sig["variant_block"] = f.variant_block.to_numpy() * p.w_variant_block
        score = score + sig["variant_block"]
        frs = f.future_return_sim.fillna(0)
        detour = ((frs >= p.return_sim) & (frs - f.char_sim >= p.return_gain)).to_numpy()
        score = np.where(detour, score * 0.3, score)
    empty = f.empty_cur.to_numpy()
    score = np.where(empty, 0.0, score)
    names = list(sig)
    fired_mat = np.stack([sig[n] > 0 for n in names], axis=1)
    fired = ["|".join([n for n, b in zip(names, row) if b] + (["returns_to_earlier"] if r else [])
                      + (["detour_returns"] if d else []))
             for row, r, d in zip(fired_mat, back, detour)]
    out = f[[ID, "to_idx"]].copy()
    out["score"] = np.round(score, 3)
    out["rules_fired"] = fired
    out["boundary"] = out.score >= 1.0
    out["confidence"] = (out.score / 2).clip(0, 1).round(3)
    out["online_safe"] = [all(ONLINE_SAFE.get(x, True) for x in s.split("|") if x) for s in fired]
    out["detector"] = f"rules-{p.mode}"
    return out.reset_index(drop=True)


def detect_pelt(feats: pd.DataFrame, pen: float = 0.5, min_size: int = 2) -> pd.DataFrame:
    import ruptures as rpt

    parts = []
    for tid, g in feats.groupby(ID, sort=False):
        g = g.sort_values("to_idx")
        b = np.zeros(len(g), dtype=bool)
        sig = g["sim_to_first"].fillna(0).to_numpy().reshape(-1, 1)
        if len(g) >= 2 * min_size:
            for k in rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(sig).predict(pen=pen)[:-1]:
                b[k] = True  # first transition of the new regime
        parts.append(pd.DataFrame({ID: tid, "to_idx": g.to_idx.values, "score": b.astype(float),
                                   "rules_fired": np.where(b, "pelt", ""), "boundary": b,
                                   "confidence": b * 0.5, "online_safe": False, "detector": "pelt"}))
    return pd.concat(parts, ignore_index=True)


def to_segments(pred: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    n = feats.groupby(ID)["n_snapshots"].first()
    rows = []
    for tid, g in pred.groupby(ID, sort=False):
        b = g[g.boundary]
        starts, confs, rules = [0] + list(b.to_idx), [None] + list(b.confidence), [""] + list(b.rules_fired)
        for k, s in enumerate(starts):
            end = (starts[k + 1] - 1) if k + 1 < len(starts) else int(n[tid]) - 1
            rows.append({ID: tid, "segment_id": f"{tid}:{k}", "segment_no": k, "start_idx": int(s),
                         "end_idx": int(end), "n_states": int(end - s + 1),
                         "boundary_confidence": confs[k], "rules_fired": rules[k]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="out")
    ap.add_argument("--out", default="out")
    ap.add_argument("--detector", choices=["rules", "pelt"], default="rules")
    ap.add_argument("--mode", choices=["online", "offline"], default="online")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--gap-hours", type=float, default=2.0)
    ap.add_argument("--pen", type=float, default=0.5)
    a = ap.parse_args(argv)
    out = Path(a.out)
    pred_path, seg_path, params_path = (out / "transition_predictions.parquet", out / "segments.parquet",
                                        out / "detect_params.json")
    # Checked file by file: by default the detector writes into the same folder as seg.features.
    refuse_to_overwrite([pred_path, seg_path, params_path])
    feats_path = Path(a.features) / "transition_features.parquet"
    feats = pd.read_parquet(feats_path)
    if a.detector == "rules":
        p = RuleParams(theta=a.theta, gap_hours=a.gap_hours, mode=a.mode)
        pred = detect_rules(feats, p)
        detector, params = f"rules-{p.mode}", asdict(p)
        print("params:", params)
    else:
        pred = detect_pelt(feats, a.pen)
        detector, params = "pelt", {"pen": a.pen, "min_size": 2}
    seg = to_segments(pred, feats)
    pred.to_parquet(pred_path, index=False)
    seg.to_parquet(seg_path, index=False)
    # Results conditioned on candidate boundaries depend on these settings, so they are saved next to the
    # outputs. The commit alone may not identify the code (the tree can be dirty or the code uncommitted),
    # so the detector's source file is hashed too. Output hashes let a later step check it has these files.
    provenance = {
        "detector": detector,
        "params": params,
        "git_version": git_version(),
        "detect_py_sha256": file_sha256(Path(__file__)),
        "inputs_sha256": {"transition_features.parquet": file_sha256(feats_path)},
        "outputs_sha256": {"transition_predictions.parquet": file_sha256(pred_path),
                           "segments.parquet": file_sha256(seg_path)},
    }
    params_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"{int(pred.boundary.sum())} boundaries ({pred.boundary.mean():.1%} of transitions) over "
          f"{pred[ID].nunique()} trajectories; {len(seg)} segments; median segment {seg.n_states.median():.0f} states")


if __name__ == "__main__":
    main()
