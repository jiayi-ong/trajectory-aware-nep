"""Mark repeated examples in an export, so that each distinct example can be scored once (option B).

See docs/normalization_decisions.md, section 1 ("Snapshots shared across trajectories"). DECODE lists the
same recorded snapshot under several trajectories, so one example can appear in several exported pieces.

An example is what nep_eval scores at one anchor with horizon 1: the visible context and the target. The
visible context is up to --context-cap steps ending at the anchor, anchor included (nep_eval.anchors.
visible_steps: steps max(0, a - cap + 1) through a). The target is step a + 1. Two examples are copies only if
their visible contexts have the same number of steps and every step, target included, has the same snapshot
ID and the same code text. Matching IDs alone is not enough: 83 snapshot IDs have copies whose code differs
slightly (notebooks/shared_snapshots.py, section 1d).

The first example of each copy group, in the export's file order, gets first_copy = True. Scoring each
distinct example once means keeping only those rows. Which copy is kept does not matter: every copy gives the
model the same input and is scored against the same target.

Writes copies.parquet (one row per anchor: trajectory_id, split, anchor_index, distinct_id, first_copy) and
copies_params.json (definition, context cap, code version, hashes and counts) into the export folder, refusing
to overwrite either. Prints counts only. The groups depend on the context cap, so run it with the agreed cap.

    python -m seg.copies --export DIR [--context-cap 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .files import file_sha256, git_version, refuse_to_overwrite

SNAP = "edit_completion_id"  # the step metadata field holding the DECODE snapshot ID
SPLITS = ("train", "validation", "test")
DEFINITION = ("copies: same number of visible steps, and every visible step and the target has the same "
              "snapshot ID and the same code text (visible steps: max(0, a - cap + 1) through a; target: a + 1)")


def step_identity(step: dict) -> tuple[str, str]:
    """Return a step's snapshot ID and a hash of its code. Exports hold exactly one file per step."""
    assert len(step["files"]) == 1, "expected exactly one file per step"
    code = step["files"][0]["content"]
    return step["metadata"][SNAP], hashlib.sha256(code.encode("utf-8")).hexdigest()


def mark_copies(records: Iterable[dict], context_cap: int) -> pd.DataFrame:
    """Return one row per anchor, in file order, with its copy group and whether it comes first in the group.

    Args:
        records: the export's trajectories, one dict per JSONL line, in file order.
        context_cap: nep_eval's context_cap, the most visible steps, anchor included.
    """
    assert context_cap >= 1, "the context cap counts the anchor, so it is at least 1"
    rows, group_of = [], {}
    for r in records:
        ids = [step_identity(s) for s in r["steps"]]
        for a in range(len(ids) - 1):  # nep_eval makes every step except the last an anchor (h = 1)
            key = tuple(ids[max(0, a - context_cap + 1): a + 2])  # the visible steps, then the target
            first = key not in group_of
            if first:
                group_of[key] = len(group_of)
            rows.append({"trajectory_id": r["trajectory_id"], "split": r["split"], "anchor_index": a,
                         "distinct_id": group_of[key], "first_copy": first})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="an export folder holding trajectories.jsonl")
    ap.add_argument("--context-cap", type=int, default=3, help="visible steps, anchor included (nep_eval)")
    a = ap.parse_args(argv)
    export = Path(a.export)
    jsonl = export / "trajectories.jsonl"
    table_path, params_path = export / "copies.parquet", export / "copies_params.json"
    refuse_to_overwrite([table_path, params_path])

    with jsonl.open(encoding="utf-8") as f:
        table = mark_copies((json.loads(line) for line in f), a.context_cap)
    # Copies are the same recorded events, and no event crosses developers, so a copy group that spans two
    # splits would mean the developer split leaks examples between train and test.
    assert (table.groupby("distinct_id")["split"].nunique() == 1).all(), "a copy group spans two splits"
    table.to_parquet(table_path, index=False)

    counts = {}
    for s in SPLITS:
        in_split = table["split"] == s
        counts[s] = {"anchors": int(in_split.sum()), "distinct": int((in_split & table["first_copy"]).sum())}
    params = {
        "definition": DEFINITION,
        "context_cap": a.context_cap,
        "horizon": 1,
        "git_version": git_version(),
        # The commit alone may not identify uncommitted code, so this file is hashed too.
        "copies_py_sha256": file_sha256(Path(__file__)),
        "inputs_sha256": {"trajectories.jsonl": file_sha256(jsonl)},
        "outputs_sha256": {"copies.parquet": file_sha256(table_path)},
        "counts": counts,
    }
    params_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    for s, c in counts.items():
        print(f"{s}: {c['anchors']:,} anchors, {c['distinct']:,} distinct, "
              f"{c['anchors'] - c['distinct']:,} extra copies (context cap {a.context_cap})")


if __name__ == "__main__":
    main()
