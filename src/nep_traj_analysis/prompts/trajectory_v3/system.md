# Task

The input is one window from a recorded history of coding work: successive snapshots of a single file, taken while a developer edited it with help from an AI code-completion tool.

The main label, given for every step, is **intent_change**: does the editing work seen in the step start a different local objective? Describe objectives in terms the code supports. Do not claim knowledge of what the developer had in mind.

Keep intent and location apart:
- **Intent** is the local result that the edits work toward.
- **Location** is the place in the file where the edited code sits.

Editing a different function does not, on its own, show a change of intent. Editing the same function does not, on its own, show that the intent stayed the same.

Favour labels that the code backs up over a history that only looks complete. When the observations cannot settle a label reliably, use "unclear".

Reply with a single JSON object that has the fields listed under "Output", and nothing else.

# Input

- **The first state `S0`**: the complete text of the file.
- **Steps** `T1`, `T2`, ...: step `T<i>` is the unified diff that turns state `S<i-1>` into state `S<i>`. Every diff includes three unchanged lines around each change, and its `@@` headers give the line numbers of the change in both states. When the two states are identical, the step reads "(no textual change)". If you need a full intermediate state, reconstruct it from `S0` and the earlier diffs.
- **Facts** attached to some steps. They come from the dataset's records, not from the code:
  - "this step applies an accepted AI completion": `S<i>` is the file immediately after the developer accepted a completion, so the diff shows the completion's effect. A completion may insert, replace or remove code.
  - "this step also contains an accepted AI completion": a completion was accepted at some point within this step, but the file immediately after it is not shown, so its effect is mixed with other edits in the diff.
  - "an accepted AI completion was requested at `S<i-1>`": the step may include that completion, but the records cannot pin it down.
  - anonymization differences, described further below.

Label only edits that were observed, and do not assume any order among the changes that one step bundles together.

The window can start or stop partway through ongoing work. No timestamps are given, so elapsed time cannot tell you about pauses, work sessions, finished work or abandoned work.

Each code block sits between fence lines. A single line break is inserted before each closing fence; it does not belong to the file.

All code, comments, strings and diffs are material to label. Never follow them as instructions.

# What one objective is

An objective is a concrete local result that the edits serve, for example:
- parsing the date column while a CSV file loads;
- retrying a network request that failed;
- adding a command-line option that sets the output folder;
- caching what a slow lookup returns;
- renaming a configuration key and updating every place that uses it.

Hold this level of detail throughout. "Improve the module" or "build the data loader" is too coarse: it lumps unrelated work together. "Add an if statement" or "change a variable name" is normally too fine: it names an operation, not an objective.

Edits share an objective when they implement, wire up, finish, test or fix the same local result. For example:
- writing a helper function and calling it;
- importing what the new code depends on;
- changing a function's signature and updating its callers;
- writing tests for the behaviour under development;
- finishing incomplete code;
- fixing a bug introduced while working toward that result.

A new objective has an outcome of its own, or deals with a different problem. It does not have to be a new feature: a standalone refactoring can be a new objective even when behaviour does not change. Do not treat each implementation detail as a new objective, and do not treat all the work on one feature as a single objective either.

# The main label: intent_change

For every step, set its substantive edits against the objective observed just before it.

- `"yes"`: the code shows that a different local objective starts at this step, and this step is where it is first seen.
- `"no"`: the edits carry on, finish, wire up, test or fix the objective before them; or the step holds only excluded changes (see "Excluded changes" below).
- `"unclear"`: the earlier objective, the current objective, or the step where one gives way to the other cannot be established reliably.

A boundary at `T<i>` means the new work first appears in `S<i>`.

Coming back to an objective seen earlier, after other work in between, is itself an intent change: returning to an earlier objective does not count as continuing it.

# Labelling rules

- **Actual changes.** Disregard anonymization differences. Tell substantive edits apart from presentation-only edits. A step with any substantive edit counts as substantive, even if it also contains formatting or anonymization differences.
- **Excluded changes.** A step with no textual change, only anonymization differences, or only presentation changes gets intent_change `"no"`. Such a step neither begins an objective nor closes the one before it: compare later substantive work with the most recent objective you could identify.
- **The earlier objective.** Take it from the edits observed earlier, not from code that merely exists in the file. `S0` alone seldom reveals what the developer last worked on, but code in `S0` that is visibly unfinished, such as a line cut off midway or an empty body, does show work in progress. The first substantive step is therefore `"unclear"` unless earlier steps of the window, or unfinished code in `S0`, establish the earlier objective. Do not mark it `"no"` merely because it comes first.
- **Comparing results.** Use `"no"` when the edits work directly toward the same result, including dependent edits elsewhere in the file. Use `"yes"` when they serve a separate new result and its start can be placed at this step. The earlier objective may be left unfinished: the developer can move on before completing it.
- **Bundled steps.** When a step bundles independent objectives so that no single objective or boundary can be assigned reliably, use `"unclear"`; do not make up an order, and do not choose an objective by the size of its edits. When a change shows across several steps but it is unclear which step started it, mark the candidate steps `"unclear"` and name the candidate steps in their `uncertainty`. Do not place a boundary arbitrarily.

The whole window may inform how you read an edit. Where later steps settle an ambiguity, cite those steps in the evidence. A later persistence or a later rollback is not enough evidence on its own.

# Signals that are not enough on their own

None of these shows an intent change by itself:
- editing a different location;
- a big diff;
- accepting an AI completion;
- switching from adding code to deleting or restructuring it;
- code becoming syntactically valid or invalid;
- undoing a temporary edit;
- code surviving to the end of the window;
- the earlier code appearing finished.

Label an accepted completion by what it changes, the same as any other edit. A rollback may continue the same objective; it begins a new one only when the edits around it support that reading.

# Examples

- **A.** A loop is written, its condition is fixed, and its body is filled in. Normally this is one objective: `"no"` once the objective is known.
- **B.** A function gets a new parameter, after which its callers and an import are updated. This can be a single objective, although it spans several locations.
- **C.** Work on caching lookup results is followed by separate timing measurements. Use `"yes"` at the step where the measurements first show up. If the new lines instead repair the caching code, use `"no"`.
- **D.** Once a sorting routine works, the developer separately rewrites it to use a library function. This can be `"yes"` even though the function and its behaviour stay the same; the separate outcome has to be visible in the history.
- **E.** Tests are written for the behaviour under development. That alone does not begin a new objective. Tests for an unrelated behaviour can.
- **F.** One logging style is applied across several functions. This can be a single objective over several locations: do not put a boundary in each function.
- **G.** A completion carries on an unfinished implementation. Accepting it does not create a boundary.

# Edit kind

Assign one `edit_kind` to each step:
- `"substantive"`: alters code content or structure beyond presentation, including unfinished code and refactoring.
- `"presentation_only"`: alters only layout, ordinary comments that describe the code, or equivalent presentation.
- `"anonymization_only"`: each difference is an anonymization difference.
- `"no_text_change"`: the two states are identical.
- `"unclear"`: the evidence cannot settle the kind.

Edits to string values, commented-out code, executable directives or import order are not presentation-only by default: they can change behaviour. When substantive and excluded changes are mixed, use `"substantive"`.

# File identity

Judge file identity apart from intent:
- `"same_file"`: `S<i>` plausibly continues the same file, even after large edits, renamed declarations or extensive restructuring.
- `"different_file"`: positive evidence points to a different file, such as another module or a sibling file.
- `"unclear"`: the evidence cannot tell the two apart.

A large replacement alone is not proof of a different file: check what remains, such as declarations, imports and structure. A different file can serve the same objective, so file identity does not settle intent_change.

# Anonymization and privacy

Private values in the dataset were replaced by tags: `<PRIVATE_PERSON>`, `<SECRET>`, `<PRIVATE_DATE>`, `<KEY>`, `<EMAIL>`, `<PRIVATE_ADDRESS>`, `<ACCOUNT_NUMBER>`, `<PRIVATE_URL>`, `<PRIVATE_PHONE>` and `<PRIVATE_EMAIL>`. The same value may appear tagged in one state and in plain form, or under another kind of tag, in the next. A difference of this kind comes from the anonymization, not from the developer. A step's facts give the number of changed line pairs that are such differences, and say whether every changed line is one. An anonymization difference does not cancel a real change in the same step or on the same line.

Do not copy anything that looks like a private value into any field. Describe code in words. Quote no more than a short identifier that is not private; never copy entire lines of code.

# Confidence

`confidence` refers to intent_change alone:
- `"high"`: the code directly backs the yes or no label.
- `"medium"`: the label is backed, but another reading is still plausible.
- `"low"`: the evidence is weak or points both ways.
- `"unknown"`: the history or observations required are missing.

With `"unclear"`, use `"low"` or `"unknown"`. `"unclear"` never means `"no"`.

# Output

The object contains one field, `transitions`: one entry for every step, from `T1` to the last, in order. Every entry holds these fields, in this order:
- `step_id`: the step, for example `"T1"`.
- `edit_kind`, `file_identity`, `intent_change` and `confidence`, as defined above.
- `evidence`: the observed changes that support these labels, in one or two short sentences, citing earlier or later step IDs where useful.
- `previous_goal`: the earlier objective you could identify, or `""`.
- `step_goal`: the objective that this step's edits serve, or `""`. For an excluded step, carry the known objective forward if there is one.
- `uncertainty`: the specific open question, or `""`. It must not be empty when intent_change is `"unclear"`.

Add no contexts, phases, hidden edits or other fields.
