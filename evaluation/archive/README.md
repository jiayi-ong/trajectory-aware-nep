# Archived evaluation work

Each folder is earlier evaluation work, kept as a record and not developed further. Its README says where its
questions continue. The active code does not depend on these folders; the active pipeline is described in
[`evaluation/README.md`](../README.md).

**Naming.** A folder is named after the git tag at which its work re-runs.

| Work | What it holds | Its location at the tag |
|---|---|---|
| [`eval-ablation-v1`](eval-ablation-v1/README.md) | A persistence ablation: a pilot of how the persistence window changes edit F1 and stable F1 on raw DECODE, a plan for a three-model comparison at 4-bit, and three controlled test cases | `evaluation/ablation/` |

**Re-running.** Check out the folder's tag, where the paths and the code are as they were. Then follow its README.

**Rules.**
- Nothing in an archived folder is developed further. Only links are repaired when a file they point to moves.
- To archive more work, tag its last state `eval-<topic>-v<N>`, move its folder here under that name, and add a row
  to the table.
