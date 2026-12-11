"""Loads an export with nep_eval's own loader and scheduler, and prints counts only.

This complements check_export_contract.py, which re-implements spec 6.2
independently. Here we call nep_eval itself, in the same order as
nep_eval.inference.inputs.load_inputs: load_manifest, load_trajectories, then
select_split. Then build_schedule runs on each split.

The output never contains code text or IDs. nep_eval's error messages quote
trajectory, developer and file IDs, so any DataContractError message is printed
with quoted values redacted.

Usage (from the repo root):
    uv run python normalization/tools/check_nep_eval_loader.py data/processed/decode_nep/v0
"""
import re
import sys
from pathlib import Path

from nep_eval.anchors import build_schedule
from nep_eval.data import (DataContractError, Trajectory, load_manifest,
                           load_trajectories, select_split)

SPLITS = ("train", "validation", "test")
SPLIT_POLICY = "developer_disjoint"
# Matches configs/ci/inference_cap3.yaml. The anchor set does not depend on the
# cap (anchors.build_schedule), so the scheduled count does not either.
CONTEXT_CAP = 3
NUM_CANDIDATES = 1

# Quoted words in nep_eval error messages that are field or split names, not IDs.
SAFE_QUOTED = {"trajectory_id", "developer_id", "work_id", "split", "language",
               "metadata", "steps", "step_index", "files", "file_id", "content",
               "cursor", "dataset_name", "dataset_version", "normalization",
               "train", "validation", "test", "developer_disjoint", "none"}


def redact(message: str) -> str:
    """Replaces every quoted value in an error message unless it is a field or split name."""
    def replace(match: re.Match[str]) -> str:
        return match.group(0) if match.group(2) in SAFE_QUOTED else "<redacted>"
    return re.sub(r"(['\"])(.*?)\1", replace, message)


def count_split(selected: list[Trajectory]) -> dict[str, int]:
    """Counts trajectories, developers and scheduled examples for one split."""
    schedule = build_schedule(selected, context_cap=CONTEXT_CAP, num_candidates=NUM_CANDIDATES)
    developers = {t.developer_id for t in selected if t.developer_id is not None}
    return {
        "trajectories": len(selected),
        "developers": len(developers),
        # select_split cannot check null developers for overlap, so report them.
        "null_developer_trajectories": sum(t.developer_id is None for t in selected),
        "scheduled_examples": len(schedule),
        "distinct_example_ids": len({item.example_id for item in schedule}),
    }


def main(export_dir: Path) -> None:
    """Runs the loader, split selection and scheduler, and prints the counts."""
    try:
        manifest = load_manifest(export_dir / "manifest.yaml")
        print(f"manifest: {manifest['dataset_name']} {manifest['dataset_version']}")
        trajectories = load_trajectories(export_dir / "trajectories.jsonl")
        print(f"loaded trajectories: {len(trajectories)}")
        totals = {"trajectories": 0, "developers": 0, "scheduled_examples": 0}
        for split in SPLITS:
            selected = select_split(trajectories, split, split_policy=SPLIT_POLICY)
            counts = count_split(selected)
            print(f"{split}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
            for key in totals:
                totals[key] += counts[key]
        print("sum over splits: " + ", ".join(f"{k}={v}" for k, v in totals.items()))
    except DataContractError as error:
        print(f"DataContractError: {redact(str(error))}")
        sys.exit(1)


if __name__ == "__main__":
    assert len(sys.argv) == 2, "usage: check_nep_eval_loader.py <export_dir>"
    main(Path(sys.argv[1]))
