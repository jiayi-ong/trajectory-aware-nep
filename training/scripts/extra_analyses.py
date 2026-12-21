"""Extra analyses on the saved scores of one model family (CPU, a few minutes).

Runs the checks of "Cheap analyses on DeepSeek's saved scores" from the same pulled results that
04_compare_arms.ipynb reads, for either family. It prints numbers only, and writes CSV tables with numbers
only (no code text) to --out, so the tables can be shared.

Run from the repository root, in the environment that runs 04_compare_arms:

    NEP_STORAGE_ROOT=/path/to/pulled NEP_FAMILY=deepseek python training/scripts/extra_analyses.py
    NEP_STORAGE_ROOT=/path/to/pulled NEP_FAMILY=qwen     python training/scripts/extra_analyses.py

The storage root must hold <family>/scoring_complete.json, <family>/scoring/ and the export folder named by
export_dir in training/configs/<family>.yaml. <family>/examples/examples.parquet is used for analysis 3 if present.

By default it runs 1, 2, 3 and 7 (no bootstrap, quick). Add --all for 0, 4, 5 and 6.

Analyses, numbered as in the plan:
  0. Sanity check: the main test as 04 computes it. It must match the findings file before reading 4 to 6.
  1. Rollback at H = 3 for each model, and for the developers' own next edits on the same anchors.
  2. Precision and recall of S and F, blocks per valid example and unchanged share, per model and per arm.
  3. Blocks per training label, B / A, against blocks per prediction, B / A.
  4. I with invalid outputs counted as misses.
  5. I without anchors whose next state is an inserted accepted completion (n_y0 > 0 in the export).
  6. Anchors per developer, I without the largest developer, and I with each developer left out in turn.
  7. A perfect next-state row (y_1 as the prediction) for Table 7, next to every model's Table 7 values.
  8. Not run. Repeat-last-edit has no fixed definition, so delete its row rather than define it after the scores.

Every check of I uses the claim rule of the decision record: the 99% interval excludes 0 and all seeds agree in
sign. All of them are robustness checks of a pre-registered test, so report them as descriptive.
"""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nep_assess.evaluate import run_metric
from nep_assess.stats.compare import boot_weights
from nep_eval.analysis.gather import load_evidence
from nep_eval.data import load_trajectories
from nep_eval.metrics.base import MetricInput
from nep_eval.metrics.registry import METRICS
from nep_train.config import load_family
from nep_train.interaction import count_predicted_blocks, interaction, pair_effect, seed_average
from nep_train.paths import FamilyPaths

REPO = Path(__file__).resolve().parents[2]
TRAJECTORY = ("stable_f1", {"k": 4})  # S
END_STATE = ("edit_f1", {})  # F
PERFECT = "next state (perfect)"
# Edit blocks per training label, arm A / arm B (decision record, section 3). Used only without examples.parquet.
LABEL_BLOCKS_FALLBACK = {"deepseek": (2.64, 1.76), "qwen": (2.83, 1.90)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storage-root", type=Path, default=os.environ.get("NEP_STORAGE_ROOT"))
    parser.add_argument("--family", default=os.environ.get("NEP_FAMILY"), choices=["deepseek", "qwen"])
    parser.add_argument("--export-dir", type=Path, default=None, help="default: storage root / the config's export_dir")
    parser.add_argument("--out", type=Path, default=None, help="default: extra_analyses/<family>")
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--rollback-h", type=int, default=3)
    parser.add_argument("--skip-saved-check", action="store_true", help="skip comparing S and F with 03's evidence")
    parser.add_argument("--all", action="store_true", help="also run 0, 4, 5 and 6 (bootstrap, a few more minutes)")
    args = parser.parse_args()
    assert args.storage_root, "set NEP_STORAGE_ROOT or --storage-root"
    assert args.family, "set NEP_FAMILY or --family"
    args.out = args.out or Path("extra_analyses") / args.family
    return args


# ---------------------------------------------------------------- loading, as in 04_compare_arms, section 2


def load_inputs(args: argparse.Namespace):
    """The metric inputs of every scored model, the trajectories and the paths, as 04 loads them."""
    family = load_family(REPO / f"training/configs/{args.family}.yaml")
    paths = FamilyPaths(args.storage_root, args.storage_root, args.family)
    complete = json.loads(paths.scoring_complete.read_text(encoding="utf-8"))
    example_ids = json.loads((paths.scoring_dir / "scored_examples.json").read_text(encoding="utf-8"))
    export = args.export_dir or args.storage_root / family.export_dir
    needed = {example_id.rsplit(":", 1)[0] for example_id in example_ids}
    trajectories = {t.trajectory_id: t for t in load_trajectories(export / "trajectories.jsonl")
                    if t.trajectory_id in needed}

    inputs = {}
    for name in complete["models"]:
        scored_dir = paths.scoring_dir / complete["scored"][name]
        predicted = pd.read_parquet(scored_dir / "texts.parquet").set_index("example_id")["predicted"]
        assert set(predicted.index) == set(example_ids), f"{scored_dir} scored other examples"
        items = []
        for example_id in example_ids:
            trajectory_id, anchor = example_id.rsplit(":", 1)
            trajectory, a = trajectories[trajectory_id], int(anchor)
            text = predicted[example_id]
            items.append(MetricInput(
                example_id=example_id, developer_id=trajectory.developer_id, trajectory_id=trajectory_id,
                anchor_index=a, current=trajectory.content(a), predicted=None if pd.isna(text) else text,
                futures=tuple(trajectory.content(i) for i in range(a + 1, len(trajectory.steps)))))
        inputs[name] = items

    if not args.skip_saved_check:  # the same guard as 04: the right folder and the right export
        metric_configs = {m["name"]: (m["key"], m["params"]) for m in yaml.safe_load(
            (REPO / "training/configs/scoring_metrics.yaml").read_text(encoding="utf-8"))["metrics"]}
        for name in complete["models"]:
            scored_dir = paths.scoring_dir / complete["scored"][name]
            for setting in ("primary_trajectory_metric", "primary_end_state_metric"):
                metric_name = complete["settings"][setting]
                key, params = metric_configs[metric_name]
                run = run_metric(key, inputs[name], params)
                evidence = load_evidence(scored_dir, metric_name).set_index("example_id").loc[example_ids]
                saved = METRICS[key].pool(evidence.reset_index(), run.params)
                assert run.primary == saved[METRICS[key].primary].value, f"{name}: {metric_name} differs from 03"

    seeds = [seed for seed in family.seeds if f"A-s{seed}" in inputs and f"B-s{seed}" in inputs]
    assert seeds, "no complete pair of runs was scored"
    return inputs, trajectories, paths, seeds


# ---------------------------------------------------------------- helpers


def developers(items: list[MetricInput]) -> list[str]:
    return sorted({i.developer_id for i in items})


def check_interaction(inputs: dict, seeds: list[int], args: argparse.Namespace, keep=None, transform=None) -> dict:
    """S_B - S_A, F_B - F_A and I, as in 04 section 4, on a filtered or transformed copy of the inputs.

    keep(item) -> bool drops examples from both arms; transform(item) -> item changes them. The bootstrap
    resamples the developers that remain, with the same seed as 04.
    """
    arms = {}
    for seed in seeds:
        for arm in "AB":
            items = inputs[f"{arm}-s{seed}"]
            items = [transform(i) for i in items] if transform else items
            arms[arm, seed] = [i for i in items if keep(i)] if keep else items
    labels = developers(arms["A", seeds[0]])
    weights = boot_weights(labels, args.replicates, args.bootstrap_seed)
    pairs = [pair_effect(arms["A", s], arms["B", s], TRAJECTORY, END_STATE, labels, weights) for s in seeds]
    effects = {
        "S, B - A": seed_average([p.trajectory for p in pairs], [p.trajectory_replicates for p in pairs],
                                 args.confidence),
        "F, B - A": seed_average([p.end_state for p in pairs], [p.end_state_replicates for p in pairs],
                                 args.confidence),
        "I": interaction(pairs, args.confidence),
    }
    return {"effects": effects, "n_examples": len(arms["A", seeds[0]]), "n_developers": len(labels)}


def effect_rows(check: str, result: dict, seeds: list[int], main_sign: float | None = None) -> list[dict]:
    rows = []
    for name, e in result["effects"].items():
        row = {"check": check, "effect": name, "estimate": e.estimate, "lo": e.lo, "hi": e.hi,
               **{f"seed {s}": v for s, v in zip(seeds, e.per_seed)}, "claim rule met": e.claimed,
               "examples": result["n_examples"], "developers": result["n_developers"]}
        if main_sign is not None and name == "I":
            row["same sign as main I"] = np.sign(e.estimate) == main_sign
        rows.append(row)
    return rows


def perfect_inputs(items: list[MetricInput]) -> list[MetricInput]:
    """The developers' own next state y_1 as the prediction."""
    return [replace(i, predicted=i.futures[0]) for i in items]


def invalid_as_miss(item: MetricInput) -> MetricInput:
    """An invalid output becomes 'no edit': it predicts no block, so every reference block counts as missed."""
    return item if item.is_valid else replace(item, predicted=item.current)


def show(title: str, table: pd.DataFrame, digits: int = 4) -> None:
    print(f"\n=== {title}")
    print(table.round(digits).to_string())


# ---------------------------------------------------------------- the analyses


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs, trajectories, paths, seeds = load_inputs(args)
    base = inputs["base"]
    print(f"{args.family}: {len(base)} examples, {len(developers(base))} developers, seeds {seeds}, "
          f"{args.confidence:.0%} intervals, {args.replicates} replicates")
    arm_models = {arm: [f"{arm}-s{s}" for s in seeds] for arm in "AB"}

    # 2 and 7. Every model's Table 7 values and the secondary metrics, plus the perfect next-state row.
    rows = []
    for name, items in [*inputs.items(), (PERFECT, perfect_inputs(base))]:
        valid = [i for i in items if i.is_valid]
        stable = run_metric(TRAJECTORY[0], items, TRAJECTORY[1])
        edit = run_metric(END_STATE[0], items, END_STATE[1])
        rows.append({
            "model": name,
            "S": stable.primary, "S precision": stable.pooled["stable_precision"].value,
            "S recall": stable.pooled["stable_recall"].value,
            "F": edit.primary, "F precision": edit.pooled["edit_precision"].value,
            "F recall": edit.pooled["edit_recall"].value,
            "exact": run_metric("exact_match", items, {"h": 1}).primary,
            "work reduction": run_metric("work_reduction", items, {}).primary,
            "coverage": len(valid) / len(items),
            "blocks per valid example": count_predicted_blocks(items) / len(valid) if valid else None,
            "unchanged": sum(i.predicted == i.current for i in valid) / len(valid) if valid else None,
        })
    models = pd.DataFrame(rows).set_index("model")
    arms = pd.DataFrame({f"arm {arm} (mean of seeds)": models.loc[names].mean() for arm, names in arm_models.items()}).T
    arms.loc["ratio B / A"] = arms.iloc[1] / arms.iloc[0]
    show("2, 7. Each model, Table 7 values and precision / recall (perfect row = y_1 as the prediction)", models, 3)
    show("2. Arm means; precision ratio near 1 with lower recall means arm B edits less without choosing better", arms, 3)
    models.to_csv(args.out / "models.csv")
    arms.to_csv(args.out / "arms.csv")

    # 1. Rollback at H: of the predicted blocks present in y_1, the share gone at y_H. 1 - rollback = they last.
    rows = []
    for name, items in [*inputs.items(), (PERFECT, perfect_inputs(base))]:
        pooled = run_metric("rollback_at_h", items, {"H": args.rollback_h}).pooled["rollback_at_h"]
        rows.append({"model": name, "rollback": pooled.value,
                     "share that lasts": None if pooled.value is None else 1 - pooled.value,
                     "correct blocks behind it": int(pooled.denominator), "of which lost": int(pooled.numerator)})
    rollback = pd.DataFrame(rows).set_index("model")
    for arm, names in arm_models.items():  # pooled over seeds: sums of blocks, not a mean of ratios
        lost, total = rollback.loc[names, "of which lost"].sum(), rollback.loc[names, "correct blocks behind it"].sum()
        rollback.loc[f"arm {arm}, seeds pooled"] = [lost / total if total else None,
                                                    1 - lost / total if total else None, total, lost]
    show(f"1. Rollback at H = {args.rollback_h}; '{PERFECT}' = the developers' own next edits on these anchors",
         rollback, 3)
    rollback.to_csv(args.out / "rollback.csv")

    # 3. Blocks per training label, B / A, against blocks per prediction, B / A.
    examples_path = paths.examples_dir / "examples.parquet"
    if examples_path.exists():
        labels_table = pd.read_parquet(examples_path, columns=["split", "arm", "n_kept"])
        per_label = labels_table[labels_table["split"] == "train"].groupby("arm")["n_kept"].mean()
        label_a, label_b, source = per_label["A"], per_label["B"], "examples.parquet, train split"
    else:
        (label_a, label_b), source = LABEL_BLOCKS_FALLBACK[args.family], "decision record, section 3"
    rows = [{"what": "training labels", "A": label_a, "B": label_b, "B / A": label_b / label_a, "source": source}]
    for s in seeds:
        a = models.loc[f"A-s{s}", "blocks per valid example"]
        b = models.loc[f"B-s{s}", "blocks per valid example"]
        rows.append({"what": f"predictions, seed {s}", "A": a, "B": b, "B / A": b / a, "source": "test anchors"})
    a, b = arms.iloc[0]["blocks per valid example"], arms.iloc[1]["blocks per valid example"]
    rows.append({"what": "predictions, mean of seeds", "A": a, "B": b, "B / A": b / a, "source": "test anchors"})
    ratios = pd.DataFrame(rows).set_index("what")
    show("3. Blocks per label vs per prediction; matching ratios = arm B edits less because its labels do", ratios, 3)
    ratios.to_csv(args.out / "block_ratios.csv")

    if not args.all:
        print("\n=== 4, 5, 6 not run (they need the bootstrap). Add --all to run them.")
        print("=== 8. Not run: delete the repeat-last-edit row from Table 7, or define the rule before reading numbers")
        print(f"\nTables written to {args.out.resolve()}")
        return

    # 0. The main test, as in 04. Compare with the findings file before reading the checks below.
    main_result = check_interaction(inputs, seeds, args)
    main_sign = np.sign(main_result["effects"]["I"].estimate)
    checks = effect_rows("0 main (as in 04)", main_result, seeds)

    # 4. Invalid outputs counted as misses (the main test uses only examples valid in both arms).
    checks += effect_rows("4 invalid outputs as misses", check_interaction(inputs, seeds, args,
                                                                           transform=invalid_as_miss), seeds, main_sign)

    # 5. Without anchors whose next state is an inserted accepted completion.
    def next_is_completion(item: MetricInput) -> bool | None:
        meta = trajectories[item.trajectory_id].steps[item.anchor_index + 1].metadata
        return None if "n_y0" not in meta else meta["n_y0"] > 0

    flags = [next_is_completion(i) for i in base]
    if any(f is None for f in flags):
        print("\n=== 5. Skipped: the export's step metadata has no n_y0 field")
    else:
        print(f"\n=== 5. {sum(flags)} of {len(base)} anchors have an accepted completion as their next state; "
              "they are left out (seen insertions only: unseen and possible ones are not in the export)")
        checks += effect_rows("5 without accepted completions as next state",
                              check_interaction(inputs, seeds, args, keep=lambda i: not next_is_completion(i)),
                              seeds, main_sign)

    # 6. Developers: how the anchors spread, the largest developer left out, and each developer left out.
    counts = pd.Series([i.developer_id for i in base]).value_counts()
    largest = counts.index[0]
    spread = pd.DataFrame([{"developers": len(counts), "max anchors": counts.max(), "median": counts.median(),
                            "min": counts.min(), "developers at the max": int((counts == counts.max()).sum()),
                            "largest developer's share": counts.max() / counts.sum()}])
    show("6. Anchors per developer (the per_developer draw takes one anchor per developer in turn, so it caps "
         "the largest developers at about the same count; equal weights would change little if the max is near "
         "the median)", spread, 3)
    spread.to_csv(args.out / "developer_spread.csv", index=False)
    checks += effect_rows(f"6 without the largest developer ({counts.max()} anchors)",
                          check_interaction(inputs, seeds, args, keep=lambda i: i.developer_id != largest),
                          seeds, main_sign)

    # Leave each developer out in turn: point estimates of I only, pooled from one evidence table per run.
    runs = {}
    for seed in seeds:
        both = [(a, b) for a, b in zip(inputs[f"A-s{seed}"], inputs[f"B-s{seed}"]) if a.is_valid and b.is_valid]
        for arm, position in (("A", 0), ("B", 1)):
            items = [pair[position] for pair in both]
            for metric, (key, params) in (("S", TRAJECTORY), ("F", END_STATE)):
                runs[arm, seed, metric] = run_metric(key, items, params)

    def pooled(run, left_out: str) -> float:
        table = run.table[run.table["developer_id"] != left_out]
        return METRICS[run.key].pool(table.reset_index(drop=True), run.params)[METRICS[run.key].primary].value

    loo = []
    for rank, developer in enumerate(counts.index, start=1):
        per_seed = [(pooled(runs["B", s, "S"], developer) - pooled(runs["A", s, "S"], developer))
                    - (pooled(runs["B", s, "F"], developer) - pooled(runs["A", s, "F"], developer)) for s in seeds]
        loo.append({"developer rank by anchors": rank, "anchors": counts[developer], "I": float(np.mean(per_seed)),
                    "all seeds same sign as main": all(np.sign(v) == main_sign for v in per_seed)})
    loo = pd.DataFrame(loo).set_index("developer rank by anchors")
    print(f"\n=== 6. I with each developer left out: min {loo['I'].min():.4f}, max {loo['I'].max():.4f}, "
          f"sign differs from the main I for {int((np.sign(loo['I']) != main_sign).sum())} of {len(loo)} developers; "
          f"seeds disagree with the main sign for {int((~loo['all seeds same sign as main']).sum())}")
    loo.to_csv(args.out / "leave_one_developer_out.csv")

    # All checks of I together.
    checks = pd.DataFrame(checks)
    show("0, 4, 5, 6. Checks of the main test (descriptive; the pre-registered result is row 0)",
         checks.set_index(["check", "effect"]))
    checks.to_csv(args.out / "interaction_checks.csv", index=False)

    print("\n=== 8. Not run: delete the repeat-last-edit row from Table 7, or define the rule before reading numbers")
    print(f"\nTables written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
