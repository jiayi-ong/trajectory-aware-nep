# Findings: the DeepSeek run

DeepSeek-Coder-1.3B in fp16 on `nep-t4` (one Tesla T4, 15.6 GB), on 2026-12-20 from 00:00 to 17:01 EST. Training and scoring ran on commit `2a59c18`, and the analysis on `874dd7b`. The design is in [`decisions/2026-12-19-twenty-hour-design.md`](../decisions/2026-12-19-twenty-hour-design.md), and the decision files of `02_train` are in [`decisions/deepseek/`](../decisions/deepseek/). Section 6 holds the result. Every other section holds raw measurements.

## 1. Timeline (EST)

| Time | Step |
|---|---|
| 00:00 | `02_train` starts: smoke test, then the search |
| 02:09 | Search and budget written; the first main run starts |
| 09:21 | The sixth main run (`deepseek-B-s2`) starts. The score job is queued at 09:34 |
| 10:55 | Training complete. The machine reboots into `03_score` |
| 16:07 | The last model's scoring starts. At 16:14 the machine is set to wait one hour after scoring (section 5) |
| 17:01 | Scoring complete. The machine reboots and waits |
| 17:21 | Results pulled, merge check done, machine stopped |

## 2. Smoke test

| Measure | Value |
|---|---:|
| Training, s per example (microbatch 1) | 1.075 |
| Validation, s per example | 0.301 |
| Examples per hour, with validation every 1,008 examples | 3,132 |
| Peak reserved memory, worst example | 5.74 of 15.6 GB |
| Stop and resume | identical state |
| LoRA parameters | 14,991,360 |

## 3. Training

**Search.** 1,008 examples (63 steps) per trial. Changed-token validation NLL at the end of each trial:

| Rate | Arm A | Arm B |
|---|---:|---:|
| 3e-5 | 0.5706 | 0.5805 |
| 1e-4 | 0.5600 | 0.5772 |
| 3e-4 (extra trial, because 1e-4 won the grid) | **0.5551** | **0.5684** |

3e-4 won in both arms. It is the highest rate of the design, and the NLL still fell from 1e-4 to 3e-4.

**Budget.** E = 4,880 examples per main run (305 steps), about 1.0 pass over the 4,891 anchors. Hours used before the main runs: 2.13 (smoke test and six trials).

**Main runs.** Changed-token validation NLL at each check, by examples seen:

| Run | 1,008 | 2,016 | 3,024 | 4,032 | 4,880 | Plateau flag | Hours |
|---|---:|---:|---:|---:|---:|---|---:|
| A-s0 | 0.5551 | 0.5473 | 0.5490 | 0.5488 | 0.5421 | yes | 1.57 |
| B-s0 | 0.5684 | 0.5527 | 0.5545 | 0.5583 | 0.5495 | yes | 1.57 |
| A-s1 | 0.5636 | 0.5514 | 0.5517 | 0.5406 | 0.5430 | no | 1.57 |
| B-s1 | 0.5664 | 0.5683 | 0.5483 | 0.5457 | 0.5566 | no | 1.56 |
| A-s2 | 0.5702 | 0.5475 | 0.5531 | 0.5488 | 0.5468 | yes | 1.57 |
| B-s2 | 0.5793 | 0.5486 | 0.5465 | 0.5562 | 0.5524 | yes | 1.56 |

- The seed-0 runs continued their winning trials, so their first check is the trial's, and their hours include the trial's 0.33.
- No step was skipped in any of the 12 runs (2,082 optimizer steps). The fp16 loss scale stayed at 65,536 throughout.
- Mean step time 16.5 to 16.7 s (16 examples). Peak reserved memory 5.45 to 5.86 GB.
- Arm A and arm B are validated on their own labels, so their NLLs are not comparable with each other.

## 4. Scoring

| Measure | Value |
|---|---:|
| Test anchors with 4 observed later steps | 865 |
| Timing run (base model, 100 examples, batch 8, longest file first) | 5.08 s per example |
| Projected for all anchors × 7 models, 15% spare | 9.8 h, over the 6 h budget |
| Subset drawn (`per_developer`, seed 0) | **528 anchors, 43 developers** |
| Failed or skipped generations | 0 |

| Model | base | A-s0 | B-s0 | A-s1 | B-s1 | A-s2 | B-s2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Minutes | 47.7 | 50.9 | 53.6 | 50.2 | 46.4 | 51.8 | 52.9 |
| s per example, wall clock | 5.42 | 5.78 | 6.10 | 5.71 | 5.27 | 5.88 | 6.01 |
| Mean output tokens | 563 | 572 | 582 | 568 | 552 | 572 | 572 |

The seven models took 5.9 hours, against 5.2 projected without the spare. By wall clock, the timing run took 5.31 s per example (5.08 from the batch durations, which the plan uses), the base model 5.42 on the 528 anchors, and five of the six trained models longer still.

## 5. Merge check and the end of the run

**Merge check** (README section 6). Validation set of each arm, changed-token NLL, on the seed-0 main runs, with the cell below. The limit, set before the check: merging may change the NLL by at most 5% of what training gained over the base model.

| Run | Base model | Recorded in training | Unmerged | Merged into fp16 | Change as share of the gain |
|---|---:|---:|---:|---:|---:|
| A-s0 | 0.5851 | 0.5421 | 0.5421 | 0.5421 | 0.04% |
| B-s0 | 0.5754 | 0.5495 | 0.5495 | 0.5495 | 0.16% |

Merging is harmless for DeepSeek. The unmerged values equal the values recorded in training.

<details><summary>The merge check cell</summary>

Run after the setup cells of `02_train`, which define `REPO`, `STORAGE_ROOT`, `LOCAL_ROOT`, `FAMILY` and `FAMILY_CONFIG`.

```python
# Merge check (training/README.md, section 6). Run as an extra cell after the setup cells of 02_train:
# it uses REPO, STORAGE_ROOT, LOCAL_ROOT and FAMILY.
# Rule, set before any value was seen: merging is harmless if it changes the changed-token NLL by at most
# 5% of what training gained over the base model, in both runs.
import gc
import json

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from nep_train.config import load_family
from nep_train.model import load_tokenizer, precision_settings
from nep_train.paths import FamilyPaths
from nep_train.train import encode_row, validate

family = load_family(FAMILY_CONFIG)
paths = FamilyPaths(STORAGE_ROOT, LOCAL_ROOT, FAMILY)
tokenizer = load_tokenizer(family)
autocast_dtype, _ = precision_settings(family.precision)
table = pd.read_parquet(paths.examples_dir / "examples.parquet", filters=[("split", "==", "validation")])

rows = []
for arm in family.arms:
    run = paths.runs_dir / f"{FAMILY}-{arm}-s0"
    assert (run / "finished.json").exists(), f"{run.name} has not finished"
    examples = [encode_row(tokenizer, row) for row in table[table["arm"] == arm].to_dict("records")]
    recorded = json.loads((run / "validation.jsonl").read_text(encoding="utf-8").splitlines()[-1])["changed"]

    base = AutoModelForCausalLM.from_pretrained(
        family.model_id, revision=family.revision, torch_dtype=autocast_dtype or torch.float32).to(family.device)
    model = PeftModel.from_pretrained(base, run / "final" / "adapter")
    pad = tokenizer.pad_token_id
    with model.disable_adapter():
        base_nll = validate(model, examples, family, pad, autocast_dtype)["changed"]
    unmerged = validate(model, examples, family, pad, autocast_dtype)["changed"]  # as training measured it
    merged = validate(model.merge_and_unload(), examples, family, pad, None)["changed"]  # as scoring runs it
    rows.append({"run": run.name, "base": base_nll, "recorded": recorded, "unmerged": unmerged, "merged": merged,
                 "share": abs(merged - unmerged) / abs(base_nll - unmerged)})
    del base, model
    gc.collect()
    torch.cuda.empty_cache()

print(pd.DataFrame(rows).to_string(index=False))
print("Merging is harmless" if all(row["share"] <= 0.05 for row in rows) else "STOP: merging changes the model; do not score yet")
```

</details>

**After scoring.** A finished job shuts the machine down, and a T4 may not be in stock to start it again for `pull`. So while the last model was scored, the metadata was set to `nep-job=` and `nep-job-id=hold-after-score`. The finished score job then rebooted the machine, and the boot script found no job and scheduled a shutdown in 60 minutes. The pull and the merge check ran in that hour.

## 6. Result (`04_compare_arms`)

**Each model.** `S` = stable F1 at k = 4, `F` = edit F1 at h = 1.

| Model | S | F | Blocks per valid example | Unchanged predictions | Valid outputs |
|---|---:|---:|---:|---:|---:|
| base | 0.013 | 0.017 | 0.32 | 76% | 95.6% |
| A-s0 | 0.139 | 0.177 | 0.73 | 40% | 94.7% |
| B-s0 | 0.122 | 0.140 | 0.48 | 56% | 93.0% |
| A-s1 | 0.145 | 0.207 | 0.88 | 30% | 95.1% |
| B-s1 | 0.117 | 0.158 | 0.53 | 52% | 97.0% |
| A-s2 | 0.138 | 0.188 | 0.82 | 37% | 94.7% |
| B-s2 | 0.120 | 0.147 | 0.49 | 54% | 94.1% |

**The main test.** 99% developer-cluster bootstrap, 10,000 replicates.

| Effect | Estimate | 99% interval | Seed 0 | Seed 1 | Seed 2 | Claim rule met |
|---|---:|---|---:|---:|---:|---|
| S, B − A | −0.0238 | −0.0500 to 0.0001 | −0.0235 | −0.0289 | −0.0190 | no |
| F, B − A | −0.0454 | −0.0672 to −0.0232 | −0.0416 | −0.0480 | −0.0467 | yes |
| **I** | **+0.0216** | **−0.0024 to +0.0477** | +0.0181 | +0.0191 | +0.0277 | **no** |
| I, equal number of edits | −0.0089 | −0.0340 to +0.0169 | −0.0053 | −0.0195 | −0.0019 | no |

Smallest detectable effect at this level (80% power): 0.033 for `I`, 0.033 for S and 0.029 for F.

**Observed.** `I` is positive in all three seeds, but its interval includes 0, so the claim rule is not met. The verdict of the notebook is "not resolved": no interaction above about 0.033 is found, which does not show that there is none. Arm B is lower than arm A on both metrics, and the end-state difference is resolved.

**Interpretation, not tested.** Arm B predicts fewer edit blocks (0.48 to 0.53 per valid example, against 0.73 to 0.88) and leaves the file unchanged more often. With both arms thinned to the same number of edits, `I` is close to 0 and negative in all seeds. Both point to arm B editing less, rather than choosing the edits that last, but neither version of `I` is resolved.
