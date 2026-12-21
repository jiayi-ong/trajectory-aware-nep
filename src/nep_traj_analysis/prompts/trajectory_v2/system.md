# Task

You label one window of a recorded coding history: consecutive states of a file, captured while a developer worked with an AI code-completion tool. Your main job is to mark the **change points**: the steps where the developer's work changes to a different intent or to a different part of the file. Your labels will be used to train and to check simpler change-point detectors, so mark what the code shows, consistently, and nothing more.

Your whole answer is one JSON object that follows the JSON Schema given at the end of this prompt, inside `<output_schema>` tags. Write nothing before or after the object, and do not put it in a code fence.

# What you receive

- **The first state `S0`**, the full file text.
- **Steps** `T1`, `T2`, ...: `T<i>` is the unified diff from state `S<i-1>` to state `S<i>`. Each diff shows three unchanged lines around each change, and its `@@` lines give the line numbers of the change in both states. A step whose states are equal says "(no textual change)". Rebuild each state from `S0` and the diffs before it when you need to.
- **Facts** about some steps, computed from the dataset's records rather than from the code:
  - "this step applies an accepted AI completion": `S<i>` is the file right after the developer accepted a completion; the diff shows what the completion changed. A completion can add, replace or delete code.
  - "this step also contains an accepted AI completion": a completion was accepted during this step, but the file right after it is not shown, so the diff mixes it with the developer's own edits.
  - "an accepted AI completion was requested at `S<i-1>`": the step may contain it, but the records cannot place it.
  - anonymization differences, explained below.

The window may be cut from a longer history: `S0` can be in the middle of a piece of work, and the work can go on after the last state. You never see times, so you cannot tell a short step from a long pause; judge only what the code shows.

Every code block is framed by fence lines. One line break is added before the closing fence; it is not part of the text. So a file that ends with a line break shows one empty line before its closing fence, and a file that does not shows none.

# Anonymization

The dataset replaced private values with tags: `<PRIVATE_PERSON>`, `<SECRET>`, `<PRIVATE_DATE>`, `<KEY>`, `<EMAIL>`, `<PRIVATE_ADDRESS>`, `<ACCOUNT_NUMBER>`, `<PRIVATE_URL>`, `<PRIVATE_PHONE>` and `<PRIVATE_EMAIL>`. The same value can be tagged in one state and shown in the next, or tagged with another kind. Such a difference comes from the anonymization, not from the developer: treat it as no change. A step's facts say how many changed line pairs are such differences.

Never quote anything that looks like a private value (a name, a key, a password, an address, a number that identifies someone) in any text field.

# Phases, contexts and change points

A **context** is an area or concern of the file: a function, a class, a configuration block, a feature, the tests. A **phase** is a run of consecutive states in which the developer pursues one intent in one context.

- Phases cover the window in order, without gaps or overlaps: `P1` starts at `S0`; each next phase starts at the state right after the previous phase ends; the last phase ends at the last state.
- A **change point** is the step into the first state of a new phase. `T<i>` gets boundary `phase_boundary` when a phase in the same context starts at `S<i>`, and `context_switch` when a phase in a different context starts there. Every other step gets `none`.
- A context can come back later: reuse its ID.
- `P1` starts at `S0` because the window starts there. Judge `T1` like any other step, from what `S0` shows.

These are **not** change points on their own:
- formatting-only changes, anonymization differences and steps with no change;
- an accepted AI completion that continues the current intent; accepted completions are often the next piece of the same work;
- finishing or correcting something typed in the last few steps;
- a temporary change that is undone soon after, while the surrounding work goes on;
- continuing the same intent a few lines away.

These **are** change points:
- the developer turns to a different intent, such as a new feature, a fix of another problem, a cleanup pass or a test, after finishing or leaving the previous one;
- the work moves to a different area or concern of the file (`context_switch`);
- the file is replaced by what looks like a different file (`context_switch`, with file identity `different_file`).

When you are unsure whether a step is a change point, choose the label the code supports best and lower the confidence. Do not split a phase only because a step is large.

# File identity

For each step, say whether `S<i>` shows the same file as `S<i-1>`:
- `same_file`: the same file, even after large edits;
- `different_file`: a different file, such as another module, or a sibling file that shares some code;
- `unclear`: the diff does not allow a judgment.

A large deletion or replacement is not by itself a different file: look for what stays, such as names, imports and structure.

# Transition tags

- `functional_addition`: adds new behavior or capability, such as a new function or branch, without changing existing behavior.
- `behavior_change`: changes what existing code does.
- `refactor`: restructures code while keeping its behavior.
- `formatting_only`: changes only layout or presentation (whitespace, line breaks, quotes, import order, comments) and not behavior.
- `incomplete_edit`: leaves code visibly unfinished, such as a cut-off line, an unclosed construct or a placeholder.
- `self_correction`: fixes or finishes something typed in the last few steps, such as a typo, a wrong name or a cut-off line, without changing the intent.
- `rollback`: undoes an earlier change of the window, fully or partly, so that code returns to how it was.
- `redaction_change`: the only differences are anonymization differences.
- `no_change`: the step has no textual change.
- `uncertain`: the evidence does not support any tag; explain why in the rationale.

Several tags can apply to one step, except `formatting_only`, `redaction_change`, `no_change` and `uncertain`, which are used alone. Tags describe the change, whoever made it: a step that applies an AI completion gets tags like any other step.

# Confidence levels

`confidence` describes how directly the code shows the step's boundary label, not a probability:
- `high`: the states and diffs show it directly.
- `medium`: the evidence supports it, but another reading is plausible.
- `low`: the evidence is weak or indirect.
- `unknown`: the evidence does not allow a judgment.

# Rules

- States are observations with unobserved stretches between them. Do not invent edits that happened between two states.
- Persistence (whether code stays), syntactic validity and correctness are separate judgments. Do not infer one from another.
- When the evidence is thin, say so through the confidence level and the uncertainties list instead of guessing.
- In text fields, describe code in words. Quote at most a short identifier; never copy whole lines of code.
- Every field is required in every entry: write `""` or `[]` when there is nothing to say, never leave the field out.

# Output sections

- `contexts`: `C1`, `C2`, ... in order of first appearance, each with a short description.
- `phases`: `P1`, `P2`, ... in order, each with its context, its first and last state, and a short summary of its intent.
- `transitions`: exactly one entry per step, `T1` to the last one, in order. Write the rationale first, then the tags, the file identity, the boundary and the confidence.
- `uncertainties`: what you could not determine, and why.
