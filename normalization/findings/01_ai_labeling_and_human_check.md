# 01: AI labeling of segment boundaries, and a blind human spot check

Aggregates only. No code, no row-level labels and no trajectory IDs are in this file.

## Question

Can the rule-based boundary detector (`seg/detect.py`, rules-offline) be validated against labels? The original plan was hand labels. Instead, two AI labelers labeled a sample independently, and a blind human spot check was planned to decide whether those AI labels could stand in for hand labels.

## Data read

- DECODE (`jtliang/decode`, revision `146f016c223e44647a89d908b47a6570bba4e52b`), loaded with `seg.load` at commit `e7edadf`.
- A **replacement** stratified sample: `seg.sample`, seed 13, target 70. That gave 64 transitions from 16 trajectories. The original label sheets were lost, so this sample may not match the original one, even though the row count does.
- Labels: one Claude pass (sheet A) and one Codex pass (sheet B), each in its own folder with the same labeling guide ([`labeling_guide.md`](../labeling_guide.md)). Neither labeler saw the rules or the other's sheet.
- Human spot check: 12 of the 64 transitions, shown blind on a local page built by [`tools/human_check/build_human_check.py`](../tools/human_check/build_human_check.py). The selection rule was set in advance: up to 6 rows where the AIs disagreed, with the rest split between the AIs' yes and no answers.

## Observations

- **AI vs AI:** the labelers agreed on 64 of 64 boundary labels (Cohen's kappa 1.0). There were no disagreements, so all 12 spot-check rows were rows where the AIs agreed: 6 that both AIs labeled as boundaries and 6 that both labeled as not.
- **Human vs AI:** the reviewer matched both AIs on 6 of 12 rows. The reviewer answered "not a new workflow" on all 12. They looked at each row's surrounding snapshots and saw major refactors, and code added and later removed, but nothing that indicated a new workflow.
- **Rule set in advance:** if the human often disagrees on rows where both AIs agree, don't use the AI labels to validate the rules. 6 of 12 meets that condition, so the rules have **not** been scored against the AI labels.
- **The perfect AI agreement is unexplained.** No descriptions are identical between the sheets, and their average text similarity is 0.46, compared with 0.25 for unrelated rows. An audit of both session logs found no sign of copying (0 of the other labeler's descriptions appeared in either log), no reading of off-limits files and no scripted labels. A log audit can't prove independence.
- **Coverage:** both labelers reported seeing full context. The logs show some changed lines were never displayed, probably because output was cut off: 5 labeled rows in one trajectory for Claude, and 3 in another for Codex.

## Interpretation

- The AI labels are internally consistent but not supported by the one human check. Either the AI labelers flag boundaries a human wouldn't, or the guide's "new workflow" definition is read differently by humans and models.
- The evidence is weak in both directions. It is 12 rows from one reviewer, and that reviewer helped design the rules, so the check isn't fully independent.
- **The rule-based detector is unvalidated.** Results from it should be called a candidate segmentation, not a validated one. These are AI labels with a failed human spot check. They must never be described as hand labels.

## Implications for data engineering

- Don't cut evaluation trajectories at detector boundaries yet. v0 of the export ([`seg/export.py`](../seg/export.py)) cuts only at gaps over 2 hours, as a filter, and records the detector's segment on each step for later comparison. See the temporal segmentation entry in [normalization_decisions.md](../docs/normalization_decisions.md).
- LLM boundary labels elsewhere in the repo (`feat/llm-trajectory-analysis`, run_0001) face the same question and have no human review yet. A small blind human review would show whether its feature tests can be trusted.
- To validate any boundary method later, you'd need an independent reviewer who hasn't seen the rules or the provisional sample, plus a larger blind sample.
