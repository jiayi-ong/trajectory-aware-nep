"""Deterministic group, snapshot and transition tables (design 6.5).

Every measure here is computed from the raw text and parsed timestamps only;
none of it is shown to the LLM (design decision 7). Each function's docstring
states the definition it implements.
"""
import re
from collections.abc import Callable
from difflib import SequenceMatcher

import pandas as pd
from rapidfuzz import fuzz

from nep_eval.diffs import line_work, split_lines
from nep_traj_analysis.decode import outcome_variant_ids
from nep_traj_analysis.run_files import file_key

FORMAT_RULES_VERSION = "fmt_candidates_v1"
OUTCOME_FIELDS = ("outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file")

_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
_LEADING_WS = re.compile(r"^[ \t]*")
_WS_RUN = re.compile(r"\s+")


def fmt_trailing(text: str) -> str:
    """Rule fmt_trailing: line endings to LF, then strip trailing spaces and tabs on every line."""
    return _TRAILING_WS.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


def _collapse_inside(line: str) -> str:
    """Keeps a line's leading indentation and collapses whitespace runs in the rest to one space."""
    indent = _LEADING_WS.match(line).group(0)
    return indent + _WS_RUN.sub(" ", line[len(indent):])


def fmt_intraline(text: str) -> str:
    """Rule fmt_intraline: fmt_trailing, plus collapse whitespace runs inside lines, keeping indentation."""
    return "\n".join(_collapse_inside(line) for line in fmt_trailing(text).split("\n"))


def fmt_all_ws(text: str) -> str:
    """Rule fmt_all_ws: fmt_intraline, plus strip leading indentation and drop blank lines.

    This rule deliberately ignores indentation, which changes behavior in
    Python; the comparison with LLM labels shows whether that matters (design 6.5).
    """
    lines = (line.lstrip(" \t") for line in fmt_intraline(text).split("\n"))
    return "\n".join(line for line in lines if line != "")


FORMAT_RULES: dict[str, Callable[[str], str]] = {
    "fmt_trailing": fmt_trailing,
    "fmt_intraline": fmt_intraline,
    "fmt_all_ws": fmt_all_ws,
}

GROUP_MEASURE_COLUMNS = (
    "group_id", "file_key",
    "n_rows", "n_unique_snapshots", "n_consecutive_duplicates", "total_chars",
    "first_ts", "last_ts", "span_s", "n_timestamp_ties",
    "n_user_ids", "n_models", "n_ai_completions",
    *(f"n_outcome_variants_{field}" for field in OUTCOME_FIELDS),
    "n_validation_errors", "n_validation_warnings",
)
SNAPSHOT_COLUMNS = (
    "group_id", "snapshot_id",
    "edit_completion_id", "source_file", "source_row",
    "edit_timestamp", "gap_s", "is_ai_completion", "chars", "lines",
    "identical_to_prev", "edit_snippet_in_file",
    "outcome_variant_id", "outcome_row_consistent",
    "sim_to_final",
)
TRANSITION_COLUMNS = (
    "group_id", "transition_id", "from_snapshot", "to_snapshot",
    "gap_s", "lines_added", "lines_removed", "line_work", "normalized_churn", "char_similarity",
    "nearest_earlier_id", "nearest_earlier_similarity", "restores_earlier",
    *(column for rule in FORMAT_RULES for column in (f"{rule}_only", f"{rule}_substantive_line_work")),
)


def _text(value: object) -> str:
    """Returns the text, or "" for a missing value (missing code is flagged by V_CODE_MISSING)."""
    return value if isinstance(value, str) else ""


def _is_null(value: object) -> bool:
    """True for None and pandas missing values."""
    return value is None or (not isinstance(value, str) and bool(pd.isna(value)))


def char_similarity(a: str, b: str) -> float:
    """char_similarity = rapidfuzz.fuzz.ratio(a, b) / 100, in [0, 1]."""
    return fuzz.ratio(a, b) / 100


def normalized_churn(a: str, b: str) -> float:
    """normalized_churn = line_work(a, b) / (lines(a) + lines(b)); NaN when both texts are empty."""
    denominator = len(split_lines(a)) + len(split_lines(b))
    return line_work(a, b) / denominator if denominator else float("nan")


def lines_removed_added(a: str, b: str) -> tuple[int, int]:
    """Returns (lines removed, lines added) over difflib opcodes.

    It uses the same matcher settings as nep_eval.diffs.line_work, so
    removed + added equals line_work(a, b).
    """
    matcher = SequenceMatcher(None, split_lines(a), split_lines(b), autojunk=False)
    removed = added = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            removed += i2 - i1
            added += j2 - j1
    return removed, added


def _gap_seconds(earlier: object, later: object) -> float:
    """Seconds between two parsed timestamps, NaN when either is missing."""
    if pd.isna(earlier) or pd.isna(later):
        return float("nan")
    return (later - earlier).total_seconds()


def _contained(part: object, whole: object) -> bool | None:
    """Whether part is in whole, or None when either is missing."""
    if _is_null(part) or _is_null(whole):
        return None
    return str(part) in str(whole)


def group_measures(rows: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Computes one row per group (`groups.csv`, design 6.5).

    Definitions:
    - n_unique_snapshots: distinct edit_full_file texts;
    - n_consecutive_duplicates: snapshots whose text equals the previous one;
    - total_chars: summed characters of edit_full_file (a missing file adds 0);
    - span_s: last minus first parsed edit time, in seconds;
    - n_timestamp_ties: consecutive snapshots with equal parsed edit times;
    - n_outcome_variants_<field>: distinct non-null values of each outcome field;
    - n_validation_errors / warnings: validation flags of that severity on the group.

    Args:
        rows: Ordered rows of every valid group (decode.order_rows).
        flags: Validation flags with `group_id` and `severity`.

    Returns:
        A table with GROUP_MEASURE_COLUMNS.
    """
    severity_counts = flags.groupby(["group_id", "severity"]).size()
    records = []
    for group_id, group in rows.groupby("outcome_completion_id", sort=True):
        texts = [_text(v) for v in group["edit_full_file"]]
        times = list(group["edit_ts_parsed"])
        known_times = [t for t in times if not pd.isna(t)]
        record = {
            "group_id": group_id,
            "file_key": file_key(str(group_id)),
            "n_rows": len(group),
            "n_unique_snapshots": len(set(texts)),
            "n_consecutive_duplicates": sum(texts[i] == texts[i - 1] for i in range(1, len(texts))),
            "total_chars": sum(len(t) for t in texts),
            "first_ts": min(known_times) if known_times else pd.NaT,
            "last_ts": max(known_times) if known_times else pd.NaT,
            "span_s": _gap_seconds(min(known_times), max(known_times)) if known_times else float("nan"),
            "n_timestamp_ties": sum(
                not pd.isna(times[i]) and times[i] == times[i - 1] for i in range(1, len(times))),
            "n_user_ids": group["user_id"].nunique(dropna=True),
            "n_models": group["model"].nunique(dropna=True),
            "n_ai_completions": sum(v is True for v in group["is_outcome_parsed"]),
        }
        for field in OUTCOME_FIELDS:
            record[f"n_outcome_variants_{field}"] = group[field].nunique(dropna=True)
        record["n_validation_errors"] = int(severity_counts.get((group_id, "error"), 0))
        record["n_validation_warnings"] = int(severity_counts.get((group_id, "warning"), 0))
        records.append(record)
    return pd.DataFrame(records, columns=list(GROUP_MEASURE_COLUMNS))


def snapshot_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Computes one row per snapshot of the given groups (`snapshots.csv`, design 6.5).

    Definitions:
    - gap_s: seconds since the previous snapshot (NaN for S0 or a missing time);
    - identical_to_prev: the text equals the previous snapshot's text;
    - edit_snippet_in_file: edit_snippet is contained in edit_full_file (None if either is missing);
    - outcome_variant_id: O<k> of this row's outcome_full_file within the group;
    - outcome_row_consistent: both outcome snippets are contained in outcome_full_file
      (None when outcome_full_file is missing);
    - sim_to_final: char_similarity to the group's last snapshot.

    Args:
        rows: Ordered rows of the sampled groups.

    Returns:
        A table with SNAPSHOT_COLUMNS.
    """
    records = []
    for group_id, group in rows.groupby("outcome_completion_id", sort=True):
        texts = [_text(v) for v in group["edit_full_file"]]
        times = list(group["edit_ts_parsed"])
        outcomes = [None if _is_null(v) else v for v in group["outcome_full_file"]]
        variants = outcome_variant_ids(outcomes)
        for i, row in enumerate(group.itertuples(index=False)):
            snippet_checks = [_contained(row.outcome_snippet, row.outcome_full_file),
                              _contained(row.outcome_full_snippet, row.outcome_full_file)]
            records.append({
                "group_id": group_id,
                "snapshot_id": f"S{i}",
                "edit_completion_id": row.edit_completion_id,
                "source_file": row.source_file,
                "source_row": row.source_row,
                "edit_timestamp": row.edit_timestamp,
                "gap_s": _gap_seconds(times[i - 1], times[i]) if i else float("nan"),
                "is_ai_completion": row.is_outcome_parsed,
                "chars": len(texts[i]),
                "lines": len(split_lines(texts[i])),
                "identical_to_prev": bool(i) and texts[i] == texts[i - 1],
                "edit_snippet_in_file": _contained(row.edit_snippet, row.edit_full_file),
                "outcome_variant_id": variants[i],
                "outcome_row_consistent": None if outcomes[i] is None else all(c is not False for c in snippet_checks),
                "sim_to_final": char_similarity(texts[i], texts[-1]),
            })
    return pd.DataFrame(records, columns=list(SNAPSHOT_COLUMNS))


def _nearest_earlier(texts: list[str], i: int) -> tuple[str, float]:
    """The most similar snapshot among S0..S<i-2> to S<i>; ties go to the earliest."""
    best_id, best_similarity = "", float("nan")
    for j in range(i - 1):
        similarity = char_similarity(texts[i], texts[j])
        if best_id == "" or similarity > best_similarity:
            best_id, best_similarity = f"S{j}", similarity
    return best_id, best_similarity


def transition_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Computes one row per consecutive pair T<i> = S<i-1> -> S<i> (`transitions.csv`, design 6.5).

    Definitions:
    - lines_added, lines_removed, line_work: difflib line opcodes (nep_eval.diffs);
    - normalized_churn = line_work / (lines(a) + lines(b)), NaN when both are empty;
    - char_similarity = rapidfuzz ratio / 100;
    - nearest_earlier_id / _similarity: the most similar of S0..S<i-2> (none for T1);
    - restores_earlier: S<i> changed from S<i-1> and exactly equals one of
      S0..S<i-2>. It marks a rollback candidate, not a confirmed rollback;
    - <rule>_only: line_work > 0 but the texts are equal after the rule's normalization;
    - <rule>_substantive_line_work: line_work on the normalized texts.

    Args:
        rows: Ordered rows of the sampled groups.

    Returns:
        A table with TRANSITION_COLUMNS.
    """
    records = []
    for group_id, group in rows.groupby("outcome_completion_id", sort=True):
        texts = [_text(v) for v in group["edit_full_file"]]
        times = list(group["edit_ts_parsed"])
        for i in range(1, len(texts)):
            a, b = texts[i - 1], texts[i]
            removed, added = lines_removed_added(a, b)
            work = line_work(a, b)
            nearest_id, nearest_similarity = _nearest_earlier(texts, i)
            record = {
                "group_id": group_id,
                "transition_id": f"T{i}",
                "from_snapshot": f"S{i - 1}",
                "to_snapshot": f"S{i}",
                "gap_s": _gap_seconds(times[i - 1], times[i]),
                "lines_added": added,
                "lines_removed": removed,
                "line_work": work,
                "normalized_churn": normalized_churn(a, b),
                "char_similarity": char_similarity(a, b),
                "nearest_earlier_id": nearest_id,
                "nearest_earlier_similarity": nearest_similarity,
                "restores_earlier": a != b and b in texts[:i - 1],
            }
            for name, rule in FORMAT_RULES.items():
                norm_a, norm_b = rule(a), rule(b)
                record[f"{name}_only"] = work > 0 and norm_a == norm_b
                record[f"{name}_substantive_line_work"] = line_work(norm_a, norm_b)
            records.append(record)
    return pd.DataFrame(records, columns=list(TRANSITION_COLUMNS))

