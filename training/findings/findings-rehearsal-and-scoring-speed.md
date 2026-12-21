# Findings: rehearsal on the T4 and scoring speed

Measured on 2026-12-19, 23:00 to 23:53 EST, on `nep-t4`, before the real training started. Raw measurements only. The design they belong to is in [`decisions/2026-12-19-twenty-hour-design.md`](../decisions/2026-12-19-twenty-hour-design.md).

## 1. Rehearsal of `02_train` and `03_score`

Both notebooks ran from start to end on the T4 with the real DeepSeek config, fp16 and a microbatch of 1. Three things differed from a real run:
- the model: a random Llama with one layer of width 16;
- the data: the 520 shortest training anchors and 229 validation anchors of the table before the anchor rule, only those with a lasting edit;
- the scoring time: `hours_budget` 0.08 and 24 timing examples, so that a subset had to be drawn.

| Step | Result |
|---|---|
| `02_train` (commit `bfd931e`) | Exit 0 after 400 s |
| Search | 3 trials per arm, 63 steps each. 1e-4 won the grid in both arms, so the extra rate 3e-4 ran |
| Budget | E = 1,040, set by the cap of 2 passes |
| Main runs | 6 runs of 65 steps. The seed-0 runs continued their winning trials |
| `03_score` (commit `aa0d6ff`) | Exit 0 after 484 s. 65 of 865 test anchors drawn with `per_developer`, 7 models scored |

## 2. Faults found and corrected

| Fault | Effect without the correction |
|---|---|
| A search trial of 1,000 examples is not a whole number of optimizer steps of 16 | `02_train` stops after the smoke test. The trial has 1,008 examples, and `load_family` checks this |
| A batch can hold prompts with different closing fences, because a file that contains backticks gets a longer fence | `03_score` stops in the timing run, at any batch size above 1. Such a batch now makes one model call per fence |

## 3. Scoring speed of the DeepSeek base model

Real base model, fp16, real test anchors, the code path of `03_score`. Seconds per example are the batch duration divided by the batch size, averaged over examples.

| Batch size | Batch order | Examples | s per example | Mean output tokens | At the 1,024 limit | Failed attempts | Projected for 865 anchors × 7 models, 15% spare |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 | by trajectory | 48 | 7.55 | 510 | 2 | 0 | 14.6 h |
| 8 | longest file first | 96 | 5.58 | 557 | 3 | 0 | 10.8 h |
| 16 | by trajectory | 48, stopped early | not computed | | | 2 of 3 batches out of memory | |

- At 5.58 s per example, 6 hours with 15% spare cover about 480 test anchors for 7 models.
- The two runs at batch size 8 used different samples (both drawn with seed 0), so their difference is not only the effect of the order.
- With a batch size of 8 in trajectory order, the longest output of a batch had 613 to 1,024 tokens, and the peak reserved memory was 15.4 GB of 15.6 GB.

## 4. Tests on the machine

665 of 666 unit tests and 28 integration tests passed. The failing test, `test_existing_fingerprint_unchanged`, compares a hash that was computed from fixture files with Windows line endings. It passes on Windows.
