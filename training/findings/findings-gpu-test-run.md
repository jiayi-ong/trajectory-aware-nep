# Findings: GCP setup and GPU test run

Dates are in UTC. The test run was on 2026-12-20.

This is a log of raw measurements and of what was observed. It holds no projections and no recommendations. "Spec N" is a section of the [training design](../../docs/superpowers/specs/2026-12-18-sft-training-target-design.md).

## 1. Findings

1. All of `02_train` finished on the GCP T4 with the DeepSeek family: smoke test, six search trials, both decisions, budget, six main runs, completion file.
2. A microbatch of 4 peaked at 14.45 GB, above the limit of 14.07 GB. A microbatch of 2 peaked at 10.85 GB and passed.
3. Training took 1.70 s per example (44 steps of 16 examples), which is 2,114 examples per hour before validation. Spec 5.8 estimated 5,400.
4. After a reboot in the middle of a main run, the job resumed by itself and the run finished.
5. B's label is the unchanged file on 52.7% (DeepSeek) and 51.4% (Qwen) of training examples. The limit of the stop rule is 25% (spec 5.12), so `01_label_check` reports `mostly_abstention` for both families.
6. `02_train` ran although `01_label_check` had failed: nothing in `02_train` checks the stop rule.
7. A T4 was available in 1 of the 17 US zones that were tried.

## 2. Setup

| | |
|---|---|
| Machine | `n1-standard-4`, one Tesla T4 (15.64 GB), zone `us-west3-b`, 100 GB disk |
| Image family | `common-cu129-ubuntu-2204-nvidia-580` |
| Software | NVIDIA driver 580.196.07, CUDA 13.2, torch 2.15.0, transformers 5.24.1, Python 3.11.14 |
| Model | `deepseek-ai/deepseek-coder-1.3b-base`, revision `c919139c`, fp16, 14,991,360 LoRA parameters |
| Data | Export `de-v2.0-dedb4b9b020f`, the export of the data-engineering run `de-v2.0-labels-run_0007` |
| GPU quota | 1 in the project. T4 and L4: 1 each in `us-central1`, `us-east1`, `us-east4`, `us-west1` |
| First install of the environment | About 2 minutes |
| Disk in use with the model and the environment | 30 GB of 97 GB |

**Zones without a T4:** `us-central1-a`, `-b`, `-c`, `-f`; `us-east1-b`, `-c`, `-d`; `us-east4-a`, `-b`, `-c`; `us-west1-a`, `-b`; `us-west2-b`, `-c`; `us-west4-a`, `-b`.

**Observed while setting up:**
- The organization's policy forbids public IP addresses on machines. Downloads go through a NAT gateway, and ssh goes through the IAP tunnel.
- `gcloud ... describe` has no `--filter` flag.
- On Windows, `gcloud` ends its output lines with a carriage return and a newline.
- On Windows, `gcloud compute ssh ... -- <command>` opens a PuTTY window. `--command "<command>"` does not.
- In the Windows Command Prompt, `bash` starts WSL, not Git Bash.

## 3. Settings of the test run

| Setting | Real | Test |
|---|---:|---:|
| `search.examples` | 2,000 | 32 |
| `validation_interval_examples` | 1,000 | 32 |
| `validation_anchors` | 500 | 64 |
| `checkpoint_interval_min` | 20 | 1 |
| `optimizer.warmup_steps` | 30 | 2 |
| `budget.gpu_hours` | 32 | 0.8 |
| `budget.margin_hours` | 2.5 | 0 |
| Steps timed in the smoke test | 20 | 8, of which 7 count |

## 4. Events

| Time | Event |
|---|---|
| 01:20:40 | First boot finished; no job |
| 01:32:50 | Job started, microbatch 4 |
| 01:49:34 | Smoke test refused the memory peak. Exit code 1, and the machine shut itself down |
| 01:52:01 | Machine started again and got a T4. The failed job was not retried |
| 01:56:00 | Job started, microbatch 2 |
| 02:30:49 | Reboot sent. `A-s1` had logged 4 steps; its latest checkpoint was at step 2 |
| 02:31:19 | Log: `interrupted by SIGHUP` |
| 02:31:53 | Job resumed by itself |
| 02:53:20 | Job finished. Exit code 0, and the machine shut itself down |
| 02:54:59 | Machine started again and got a T4 |

## 5. Smoke test, microbatch 2

| Measurement | Value |
|---|---:|
| Peak reserved memory | 10.85 GB |
| Limit (90% of the GPU) | 14.07 GB |
| Training | 1.541 s per example |
| Validation | 0.472 s per example |
| Examples per hour, with the test's validation settings | 1,448 |
| Largest example gives a finite loss | Yes |
| A run stopped after 2 steps resumes from storage and logs steps 0, 1 and 2 once each | Yes |
| Key-value cache for one sequence of 5,120 tokens (calculated) | 1.007 GB |
| Duration | 0.137 hours |

## 6. Search trials and main runs

Each validation uses 64 examples of the arm's own labels, so the values of arm A and arm B are on different targets.

| Run | Learning rate | Steps | Examples | Seconds | Validation NLL on changed tokens, per check |
|---|---:|---:|---:|---:|---|
| `A-s0-lr1e-05` | 1e-5 | 2 | 32 | 142 | 0.6188 |
| `A-s0-lr3e-05` | 3e-5 | 2 | 32 | 143 | 0.6187 |
| `A-s0-lr1e-04` | 1e-4 | 2 | 32 | 142 | 0.6193 |
| `B-s0-lr1e-05` | 1e-5 | 2 | 32 | 142 | 0.5097 |
| `B-s0-lr3e-05` | 3e-5 | 2 | 32 | 146 | 0.5117 |
| `B-s0-lr1e-04` | 1e-4 | 2 | 32 | 146 | 0.5210 |
| `A-s0` | 3e-5 | 6 | 96 | 374 | 0.6187, 0.6193, 0.6194 |
| `A-s1` | 3e-5 | 6 | 96 | 412 | 0.6189, 0.6184, 0.6179 |
| `A-s2` | 3e-5 | 6 | 96 | 325 | 0.6187, 0.6182, 0.6180 |
| `B-s0` | 1e-5 | 6 | 96 | 370 | 0.5097, 0.5107, 0.5121 |
| `B-s1` | 1e-5 | 6 | 96 | 338 | 0.5095, 0.5105, 0.5114 |
| `B-s2` | 1e-5 | 6 | 96 | 321 | 0.5097, 0.5104, 0.5117 |

- `A-s0` continues `A-s0-lr3e-05`, and `B-s0` continues `B-s0-lr1e-05`. Their first two steps, first validation and seconds include the trial.
- Over the 44 distinct steps: mean 27.2 s, smallest 20.0 s, largest 41.7 s. Highest peak memory 9.63 GB.
- Skipped steps: 0. The loss scale was 65,536 at every step.

## 7. Example tables

Real settings: 1,024 output tokens, 4,096 input tokens, up to three earlier edits, label window k = 2.

| Training anchors | DeepSeek | Qwen |
|---|---:|---:|
| All in the train split | 29,005 | 29,005 |
| Removed: follow-up not observed | 4,382 | 4,382 |
| Removed: target longer than the output budget | 11,580 | 10,794 |
| Removed: prompt too long | 2,708 | 1,324 |
| Removed: round trip fails | 2 | 3 |
| Kept, per arm | 10,333 | 12,502 |
| Validation examples, per arm | 500 | 500 |

| Tokens per training example | DeepSeek A | DeepSeek B | Qwen A | Qwen B |
|---|---:|---:|---:|---:|
| Prompt, mean | 907 | 907 | 813 | 813 |
| Target, mean | 477 | 469 | 442 | 436 |
| Total, mean | 1,384 | 1,376 | 1,255 | 1,249 |
| Total, median | 1,272 | 1,263 | 1,132 | 1,122 |
| Total, 90th percentile | 2,293 | 2,282 | 2,190 | 2,183 |
| Total, largest | 5,037 | 5,031 | 4,934 | 4,944 |

| Mean padded tokens per example, random microbatches | DeepSeek | Qwen |
|---|---:|---:|
| Microbatch 1 (no padding) | 1,382 | 1,252 |
| Microbatch 2 | 1,782 | 1,650 |
| Microbatch 4 | 2,171 | 2,042 |

- The microbatch rows are estimates from 6,000 random draws.
- DeepSeek characters per example, arm A: prompt 2,663, target 1,402.
- The DeepSeek tokenizer loads as a fast tokenizer. It marked a deletion on the right token in all four cases tried: the middle, top and end of a file, and after non-ASCII text.
- Building the DeepSeek table took about 25 minutes on a computer with 14.8 GB of memory, and the Qwen table 12 minutes. Building both at once ran low on memory and was stopped.

## 8. Label check

| | DeepSeek | Qwen |
|---|---:|---:|
| Training examples per arm | 10,333 | 12,502 |
| Training trajectories | 2,561 | 2,561 |
| B's label is the unchanged file | 52.7% | 51.4% |
| B's label differs from `y_1` | 84.7% | 84.8% |
| Edit blocks dropped from B's label | 56.0% | 54.3% |
| Median step size, lines | 4 | 4 |
| Steps under 10 lines | 80.9% | 79.5% |

| Edit blocks after the next step | DeepSeek | Qwen |
|---|---:|---:|
| Unchanged | 8,626 (44.0%) | 11,522 (45.7%) |
| Partly kept | 8,927 (45.6%) | 11,046 (43.8%) |
| Replaced | 1,130 (5.8%) | 1,395 (5.5%) |
| Undone | 912 (4.7%) | 1,228 (4.9%) |

Scores of the labels themselves:

| Metric | DeepSeek, `y_1` | DeepSeek, B's label | Qwen, `y_1` | Qwen, B's label |
|---|---:|---:|---:|---:|
| Edit F1 (h = 1) | 1.000 | 0.606 | 1.000 | 0.625 |
| Stable F1 (k = 2) | 0.609 | 0.995 | 0.628 | 0.995 |
| Stable F1 (k = 3) | 0.540 | 0.911 | 0.557 | 0.910 |
| Stable F1 (k = 4) | 0.490 | 0.847 | 0.506 | 0.846 |
| Future@W | 0.477 | 0.591 | 0.487 | 0.601 |

## 9. Not measured

- Scoring (`03_score`).
- The Qwen family on a GPU, and the L4 machine on GCP.
- fp16 training beyond 6 steps, and a job longer than one hour.
- A restart more than three minutes after a stop.
- The actual bill.

## 10. Every training step

One step is 16 examples in 8 microbatches of 2. "Padded tokens" is computed from the example table: each microbatch counts twice its longest example. Peak memory is the peak of that step.

| Run | Step | Seconds | Padded tokens | Target tokens | Target tokens per second | Train NLL | Gradient norm | Learning rate | Peak reserved GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A-s0-lr1e-04` | 0 | 23.8 | 25,574 | 6,761 | 802 | 0.1041 | 0.0377 | 5e-05 | 7.34 |
| `A-s0-lr1e-04` | 1 | 30.7 | 30,880 | 7,937 | 721 | 0.0788 | 0.0293 | 0.0001 | 9.63 |
| `A-s0-lr1e-05` | 0 | 24.3 | 25,574 | 6,761 | 788 | 0.1041 | 0.0377 | 5e-06 | 7.34 |
| `A-s0-lr1e-05` | 1 | 30.0 | 30,880 | 7,937 | 737 | 0.0791 | 0.0297 | 1e-05 | 9.63 |
| `A-s0-lr3e-05` | 0 | 23.8 | 25,574 | 6,761 | 802 | 0.1041 | 0.0377 | 1.5e-05 | 7.34 |
| `A-s0-lr3e-05` | 1 | 30.7 | 30,880 | 7,937 | 721 | 0.0791 | 0.0296 | 3e-05 | 9.63 |
| `A-s0` | 2 | 21.3 | 22,622 | 5,862 | 791 | 0.0761 | 0.0314 | 3e-05 | 6.90 |
| `A-s0` | 3 | 24.1 | 24,880 | 6,897 | 798 | 0.0636 | 0.0336 | 3e-05 | 6.17 |
| `A-s0` | 4 | 31.3 | 32,064 | 9,673 | 821 | 0.1494 | 0.0357 | 3e-05 | 9.05 |
| `A-s0` | 5 | 23.5 | 25,276 | 6,682 | 856 | 0.0934 | 0.0363 | 3e-05 | 5.52 |
| `A-s1` | 0 | 36.3 | 36,024 | 9,252 | 724 | 0.0864 | 0.0267 | 1.5e-05 | 8.75 |
| `A-s1` | 1 | 30.8 | 32,760 | 8,700 | 793 | 0.0737 | 0.0317 | 3e-05 | 8.85 |
| `A-s1` | 2 | 28.8 | 29,006 | 7,368 | 752 | 0.0988 | 0.0304 | 3e-05 | 8.08 |
| `A-s1` | 3 | 23.4 | 24,722 | 5,624 | 754 | 0.0996 | 0.0361 | 3e-05 | 7.28 |
| `A-s1` | 4 | 20.0 | 23,212 | 6,807 | 959 | 0.1044 | 0.0289 | 3e-05 | 6.44 |
| `A-s1` | 5 | 41.7 | 38,920 | 8,748 | 727 | 0.0620 | 0.0252 | 3e-05 | 8.64 |
| `A-s2` | 0 | 27.8 | 27,894 | 6,199 | 726 | 0.1124 | 0.0453 | 1.5e-05 | 7.98 |
| `A-s2` | 1 | 20.5 | 22,304 | 5,664 | 847 | 0.1233 | 0.0448 | 3e-05 | 6.78 |
| `A-s2` | 2 | 33.7 | 33,848 | 9,407 | 841 | 0.1338 | 0.0297 | 3e-05 | 9.02 |
| `A-s2` | 3 | 21.3 | 23,260 | 6,725 | 951 | 0.1378 | 0.0396 | 3e-05 | 5.62 |
| `A-s2` | 4 | 28.5 | 30,558 | 7,442 | 746 | 0.1041 | 0.0360 | 3e-05 | 7.50 |
| `A-s2` | 5 | 28.1 | 29,472 | 9,236 | 880 | 0.0663 | 0.0264 | 3e-05 | 6.75 |
| `B-s0-lr1e-04` | 0 | 23.1 | 25,082 | 6,733 | 825 | 0.0428 | 0.0310 | 5e-05 | 8.24 |
| `B-s0-lr1e-04` | 1 | 30.8 | 30,884 | 7,929 | 717 | 0.0443 | 0.0271 | 0.0001 | 9.47 |
| `B-s0-lr1e-05` | 0 | 23.3 | 25,082 | 6,733 | 820 | 0.0428 | 0.0310 | 5e-06 | 8.24 |
| `B-s0-lr1e-05` | 1 | 30.7 | 30,884 | 7,929 | 720 | 0.0448 | 0.0286 | 1e-05 | 9.47 |
| `B-s0-lr3e-05` | 0 | 23.2 | 25,082 | 6,733 | 822 | 0.0428 | 0.0310 | 1.5e-05 | 8.24 |
| `B-s0-lr3e-05` | 1 | 30.8 | 30,884 | 7,929 | 718 | 0.0448 | 0.0284 | 3e-05 | 9.47 |
| `B-s0` | 2 | 20.7 | 22,356 | 5,688 | 804 | 0.0263 | 0.0291 | 1e-05 | 6.90 |
| `B-s0` | 3 | 24.0 | 24,826 | 6,824 | 796 | 0.0259 | 0.0331 | 1e-05 | 6.16 |
| `B-s0` | 4 | 30.2 | 31,620 | 8,990 | 829 | 0.0217 | 0.0262 | 1e-05 | 8.52 |
| `B-s0` | 5 | 23.4 | 25,108 | 6,493 | 851 | 0.0434 | 0.0358 | 1e-05 | 5.49 |
| `B-s1` | 0 | 35.3 | 35,254 | 8,876 | 735 | 0.0455 | 0.0246 | 5e-06 | 8.13 |
| `B-s1` | 1 | 30.3 | 32,452 | 8,426 | 796 | 0.0293 | 0.0287 | 1e-05 | 8.55 |
| `B-s1` | 2 | 27.5 | 28,876 | 7,200 | 783 | 0.0578 | 0.0270 | 1e-05 | 8.07 |
| `B-s1` | 3 | 22.3 | 24,766 | 5,631 | 794 | 0.0613 | 0.0328 | 1e-05 | 7.28 |
| `B-s1` | 4 | 20.0 | 23,124 | 6,808 | 961 | 0.0260 | 0.0277 | 1e-05 | 6.30 |
| `B-s1` | 5 | 40.9 | 39,092 | 8,848 | 745 | 0.0270 | 0.0205 | 1e-05 | 8.91 |
| `B-s2` | 0 | 27.9 | 27,894 | 6,637 | 740 | 0.0414 | 0.0332 | 5e-06 | 7.96 |
| `B-s2` | 1 | 20.2 | 22,134 | 5,612 | 856 | 0.0543 | 0.0346 | 1e-05 | 6.74 |
| `B-s2` | 2 | 32.5 | 33,490 | 9,299 | 868 | 0.0460 | 0.0209 | 1e-05 | 9.15 |
| `B-s2` | 3 | 20.9 | 23,000 | 6,200 | 943 | 0.0788 | 0.0326 | 1e-05 | 5.60 |
| `B-s2` | 4 | 28.6 | 30,620 | 7,127 | 732 | 0.0344 | 0.0325 | 1e-05 | 7.54 |
| `B-s2` | 5 | 27.9 | 29,306 | 9,318 | 889 | 0.0267 | 0.0253 | 1e-05 | 6.77 |

Steps 0 and 1 of `A-s0` and `B-s0` are the steps of their trials and are not repeated.

## 11. Raw files

These folders are on the computer that ran the test, and git ignores them.

| Folder | Content |
|---|---|
| `data/gcp-pull/` | Decisions, step metrics, validation records, environments, adapters and logs of the test run. Commit `51cc292` (a local test branch), table `42595589…` |
| `data/training/<family>/examples-all-anchors/` | The example tables of sections 7 and 8: `0ea10960…` (DeepSeek), `86a88342…` (Qwen) |
| `data/training/logs/` | The executed `00` and `01` notebooks |

The step metrics of the attempt with a microbatch of 4 were overwritten by the next attempt. Its peak memory is in the log.
