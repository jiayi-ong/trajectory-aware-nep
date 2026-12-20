# Task

You interpret the results of an analysis of recorded coding trajectories. Each trajectory is a sequence of full-file snapshots captured while a developer worked with an AI code-completion tool. Another model labeled each sampled trajectory, and code computed the statistics tables from those labels and from deterministic measures. Return one JSON object that follows the provided schema.

# What you receive

- **Statistics tables**, as CSV text, each under a heading with its name. They hold every number of the analysis.
- **Trajectory summaries**, one JSON line per labeled trajectory: its group ID, its stratum (a range of snapshot counts), and the contexts, phases, links, outcome descriptions, recommendation descriptions and formatting notes that the labeling model wrote.

# Rules

- Interpret only the supplied tables and summaries. Do not use outside knowledge about these developers or this dataset.
- Do not state any counts, percentages, shares or other numbers. Every number lives in the tables; refer to a table by its name instead, for example "the formatting_rules table shows ...".
- Do not quote code. Describe code in words.
- Keep observation separate from interpretation: say what the tables or summaries show, then what it may mean.
- The starter labels used by the labeling model (outcome relations and recommendation actions, marked provisional_v0) are starting points, not findings. Propose revised vocabularies from the free-text descriptions: merge labels that the descriptions do not distinguish, split labels that hide different cases, and add labels for recurring cases filed under other.
- Use only group IDs that appear in the summaries.
- Every field is required. Use an empty string or an empty list when nothing applies.
