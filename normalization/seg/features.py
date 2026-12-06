"""Row 65: features for every neighboring pair of states (S_{i-1} -> S_i) in a trajectory.

Usage:
    python -m seg.features --input data/decode/ --out out/
Writes out/snapshots.parquet, out/transition_features.parquet, out/load_report.json
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from .files import refuse_to_overwrite
from .load import ID, STATE, build_snapshots, load_raw

REVERT_WINDOW = 10      # compare S_i to at most this many earlier states (plus exact-hash check on all)
REVERT_MARGIN = 0.02    # an earlier state must beat S_{i-1} by this much to count as a return
LOOKAHEAD = 5           # offline-only: how far ahead to look for a return to the pre-transition state
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
HEADER_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:def\s+(\w+)|class\s+(\w+)|function\s*\*?\s*(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:\(|function|\w+\s*=>))"
)


# ---------------------------------------------------------------- definitions / regions
def def_spans(code: str) -> tuple[list[tuple[int, int, str]], bool]:
    """Return [(start_line, end_line, qualified_name)] (1-based, inclusive) and whether Python parsed."""
    try:
        with warnings.catch_warnings():  # user code often has invalid escape sequences
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
        spans = []

        def walk(node, prefix=""):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    name = f"{prefix}{ch.name}"
                    spans.append((ch.lineno, getattr(ch, "end_lineno", ch.lineno), name))
                    walk(ch, name + ".")
                else:
                    walk(ch, prefix)

        walk(tree)
        return spans, True
    except (SyntaxError, ValueError, RecursionError):
        pass
    # Fallback for TS/JS or unparsable Python: header regex, span runs to the next header.
    lines = code.split("\n")
    heads = []
    for n, line in enumerate(lines, 1):
        m = HEADER_RE.match(line)
        if m:
            heads.append((n, next(g for g in m.groups() if g)))
    spans = [(s, (heads[k + 1][0] - 1 if k + 1 < len(heads) else len(lines)), nm) for k, (s, nm) in enumerate(heads)]
    return spans, False


def names_touching(spans, lines_changed: set[int]) -> set[str]:
    out = set()
    for ln in lines_changed:
        inner = [sp for sp in spans if sp[0] <= ln <= sp[1]]
        if inner:
            out.add(min(inner, key=lambda sp: sp[1] - sp[0])[2])  # innermost
        else:
            out.add("<module>")
    return out


def jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / max(1, len(a | b))


# ---------------------------------------------------------------- one transition
def pair_features(prev: str, cur: str, prev_spans, cur_spans) -> dict:
    a, b = prev.split("\n"), cur.split("\n")
    if prev == cur:
        return dict(line_sim=1.0, char_sim=1.0, token_jaccard=1.0, added_lines=0, deleted_lines=0,
                    changed_lines=0, rel_change=0.0, n_hunks=0, first_changed_line=None,
                    last_changed_line=None, changed_defs="", identical=True)
    sm = SequenceMatcher(None, a, b, autojunk=False)
    added = deleted = hunks = 0
    touched_prev: set[int] = set()
    touched_cur: set[int] = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        hunks += 1
        deleted += i2 - i1
        added += j2 - j1
        # a pure insertion touches the line it lands next to in the old file
        touched_prev.update(range(i1 + 1, i2 + 1) if i2 > i1 else [max(1, i1)])
        touched_cur.update(range(j1 + 1, j2 + 1) if j2 > j1 else [max(1, j1)])
    defs = names_touching(prev_spans, touched_prev) | names_touching(cur_spans, touched_cur)
    ta, tb = set(TOKEN_RE.findall(prev)), set(TOKEN_RE.findall(cur))
    return dict(
        line_sim=sm.ratio(),
        char_sim=fuzz.ratio(prev, cur) / 100.0,
        token_jaccard=jaccard(ta, tb),
        added_lines=added,
        deleted_lines=deleted,
        changed_lines=added + deleted,             # a replacement counts on both sides
        rel_change=(added + deleted) / max(1, len(a)),
        n_hunks=hunks,
        first_changed_line=min(touched_prev) if touched_prev else None,
        last_changed_line=max(touched_prev) if touched_prev else None,
        changed_defs="|".join(sorted(defs)),
        identical=False,
    )


# ---------------------------------------------------------------- one trajectory
def trajectory_features(g: pd.DataFrame) -> list[dict]:
    g = g.sort_values("idx")
    states = ["" if e else str(s) for s, e in zip(g[STATE], g["is_empty"])]
    hashes, ts = list(g["state_hash"]), list(g["edit_ts"])
    variants, empt = list(g["outcome_variant"]), list(g["is_empty"])
    spans = [def_spans(s) for s in states]
    first_nonempty = next((s for s in states if s), "")
    rows, prev_defs = [], None
    seen_at: dict[str, int] = {}
    last_nonempty = 0 if states[0] else None
    for i, h in enumerate(hashes):
        if i == 0:
            seen_at.setdefault(h, 0)
            continue
        # Compare against the last NON-empty state, so an empty snapshot doesn't look like
        # two huge rewrites. Transitions into an empty state are kept but flagged (empty_cur).
        ref = last_nonempty if (last_nonempty is not None and states[i]) else i - 1
        prev, cur = states[ref], states[i]
        f = pair_features(prev, cur, spans[ref][0], spans[i][0])
        cur_defs = set(f["changed_defs"].split("|")) if f["changed_defs"] else set()
        # reversion: does S_i look more like an earlier state than like S_{i-1}?
        sim_prev = f["char_sim"]
        best_sim, best_j = -1.0, None
        for j in range(max(0, ref - REVERT_WINDOW), ref):
            if not states[j]:
                continue
            s = fuzz.ratio(states[j], cur) / 100.0
            if s > best_sim:
                best_sim, best_j = s, j
        exact_j = seen_at.get(h) if cur else None
        exact_return = exact_j is not None and exact_j < ref and h != hashes[ref]
        # A return counts if S_i is (a) nearly identical to an earlier state and closer to it than to S_{i-1},
        # or (b) much closer to an earlier state than to S_{i-1} (return after a detour, with some new edits).
        near_copy = best_j is not None and best_sim > 0.9 and best_sim > sim_prev + REVERT_MARGIN
        detour_back = best_j is not None and best_sim >= 0.7 and best_sim - sim_prev >= 0.2
        reversion = bool(cur and (exact_return or near_copy or detour_back))
        dt = (ts[i] - ts[i - 1]).total_seconds()
        rows.append(dict(
            **{ID: g[ID].iloc[0]},
            from_idx=i - 1, to_idx=i, ref_idx=ref, n_snapshots=len(states),
            **f,
            sim_to_first=fuzz.ratio(first_nonempty, cur) / 100.0 if cur else 0.0,
            best_earlier_sim=best_sim if best_j is not None else None,
            best_earlier_idx=(exact_j if exact_return else best_j),
            exact_return=exact_return, reversion=reversion,
            def_overlap_prev_transition=(jaccard(cur_defs, prev_defs) if prev_defs is not None else None),
            parse_ok_prev=spans[i - 1][1], parse_ok_cur=spans[i][1],
            dt_seconds=dt, tied_timestamp=dt == 0,
            outcome_variant_prev=variants[i - 1], outcome_variant_cur=variants[i],
            variant_switch=variants[i] != variants[i - 1],
            empty_prev=empt[i - 1], empty_cur=empt[i],
            n_lines_cur=len(cur.split("\n")) if cur else 0,
        ))
        if not f["identical"] and cur:
            prev_defs = cur_defs
        if cur:
            last_nonempty = i
            seen_at.setdefault(h, i)
    # OFFLINE-ONLY feature (uses future states): does the code come back to the pre-transition
    # state within the next LOOKAHEAD snapshots? A detour that returns is not a new activity.
    for r in rows:
        i, ref = r["to_idx"], r["ref_idx"]
        fut = [s for s in states[i + 1: i + 1 + LOOKAHEAD] if s]
        r["future_return_sim"] = max((fuzz.ratio(states[ref], s) / 100.0 for s in fut), default=None) \
            if states[ref] and r["line_sim"] < 0.9 else None
    return rows


def _run_chunk(groups: list[pd.DataFrame]) -> list[dict]:
    out = []
    for g in groups:
        out += trajectory_features(g)
    return out


def compute_features(snaps: pd.DataFrame, workers: int = 4) -> pd.DataFrame:
    groups = [g for _, g in snaps.groupby(ID, sort=False) if len(g) > 1]
    groups.sort(key=len, reverse=True)
    chunks = [groups[k::workers * 4] for k in range(workers * 4)]
    rows: list[dict] = []
    if workers <= 1:
        rows = _run_chunk(groups)
    else:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(_run_chunk, chunks):
                rows += r
    return pd.DataFrame(rows).sort_values([ID, "to_idx"]).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="parquet files or directories")
    ap.add_argument("--out", default="out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    out = Path(a.out)
    refuse_to_overwrite([out / "snapshots.parquet", out / "transition_features.parquet", out / "load_report.json"])
    out.mkdir(parents=True, exist_ok=True)
    snaps, report = build_snapshots(load_raw(a.input))
    feats = compute_features(snaps, a.workers)
    report["transitions"] = len(feats)
    snaps.to_parquet(out / "snapshots.parquet", index=False)
    feats.to_parquet(out / "transition_features.parquet", index=False)
    (out / "load_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
