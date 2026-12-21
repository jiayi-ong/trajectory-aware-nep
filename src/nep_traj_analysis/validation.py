"""Data validation of raw DECODE rows (design 6.4; analysis spec "Data validation").

Validation records findings and never repairs a record. Each rule has a
stable ID, a severity and a recommended treatment:
- error: the record is unusable; its whole group becomes ineligible, because
  removing one row would invent a gap in the sequence;
- warning: a valid observation that needs an uncertainty label or a look;
- info: an observation, not a defect.

Evidence strings name fields and counts only. They never quote code.
"""
from dataclasses import dataclass

import pandas as pd

from nep_traj_analysis.decode import REQUIRED_COLUMNS, TIMESTAMP_COLUMNS

VALIDATION_VERSION = "validation_v1"

# Literal strings that stand for "no value". In code fields they are counted
# but not treated as missing, because a file can legitimately contain "None".
MISSING_PLACEHOLDERS = ("None", "none", "null", "NULL", "nan", "NaN", "N/A", "n/a")

CODE_FIELDS = (
    "edit_full_file", "edit_full_snippet", "edit_snippet",
    "outcome", "outcome_snippet", "outcome_full_snippet", "outcome_full_file",
)


@dataclass(frozen=True)
class Rule:
    """One validation rule."""

    rule_id: str
    scope: str
    severity: str
    treatment: str
    description: str


RULES = (
    Rule("V_ID_MISSING", "row", "error", "exclude group",
         "outcome_completion_id or edit_completion_id is null, empty or a placeholder"),
    Rule("V_TS_UNPARSEABLE", "row", "error", "exclude group",
         "edit_timestamp is null or does not parse in the detected representation"),
    Rule("V_TS_MIXED_REPR", "dataset", "error", "stop and ask",
         "timestamps mix representations (s and ms, or zone-aware and naive)"),
    Rule("V_CODE_MISSING", "row", "error", "exclude group",
         "edit_full_file is null (an empty string is a valid empty file)"),
    Rule("V_BOOL_UNPARSEABLE", "row", "error", "exclude group",
         'is_outcome is not in {True, False, "true", "false", "True", "False", 0, 1}'),
    Rule("V_ID_CONFLICT", "group", "error", "exclude group",
         "rows share an edit_completion_id but differ in content"),
    Rule("V_ID_DUPLICATE", "group", "warning", "label uncertain",
         "rows share an edit_completion_id and are identical"),
    # The design lists this rule at dataset scope. It is counted per affected
    # row so that its rate has a meaningful denominator.
    Rule("V_ID_CROSS_GROUP", "row", "warning", "investigate",
         "an edit_completion_id appears in more than one group"),
    Rule("V_TS_TIE", "group", "warning", "label uncertain (ordering ambiguity)",
         "snapshots share an edit_timestamp"),
    Rule("V_META_USER", "group", "warning", "investigate", "more than one distinct user_id"),
    Rule("V_META_MODEL", "group", "warning", "investigate", "more than one distinct model"),
    Rule("V_SNIPPET_EDIT", "row", "warning", "investigate",
         "edit_snippet or edit_full_snippet is not contained verbatim in edit_full_file"),
    Rule("V_OUTCOME_ROW", "row", "warning", "investigate",
         "outcome_snippet or outcome_full_snippet is not contained in the same row's outcome_full_file"),
    Rule("V_NO_AI_COMPLETION", "group", "info", "none", "no row has is_outcome = True"),
    Rule("V_EDIT_AFTER_OUTCOME", "row", "info", "none", "edit_timestamp is later than outcome_timestamp"),
    Rule("V_SYNTAX_NOT_CHECKED", "dataset", "info", "none", "syntax status is not measured in v1"),
)
_RULES_BY_ID = {rule.rule_id: rule for rule in RULES}

FLAG_COLUMNS = (
    "rule_id", "severity", "scope", "group_id", "edit_completion_id", "source_file", "source_row",
    "field", "evidence", "recommended_treatment",
)
SUMMARY_COLUMNS = (
    "population", "rule_id", "severity", "description", "denominator_kind", "denominator", "n_affected", "rate",
)
_DENOMINATOR_KIND = {"row": "rows", "group": "groups", "dataset": "dataset"}


def _is_null(value: object) -> bool:
    """True for None and pandas missing values."""
    return value is None or (not isinstance(value, str) and bool(pd.isna(value)))


def _is_missing_id_value(value: object) -> bool:
    """True if an ID is null, blank, or a placeholder string."""
    if _is_null(value):
        return True
    if isinstance(value, str):
        stripped = value.strip()
        return stripped == "" or stripped in MISSING_PLACEHOLDERS
    return False


def is_missing_id(values: pd.Series) -> pd.Series:
    """Marks IDs that are null, empty after stripping, or a placeholder."""
    return pd.Series([_is_missing_id_value(v) for v in values], index=values.index, dtype=bool)


def column_profile(df: pd.DataFrame, reprs: dict[str, str]) -> pd.DataFrame:
    """Profiles every required raw column (the dataset-level `columns.csv`).

    Args:
        df: Rows with parsed columns.
        reprs: The detected representation of each timestamp column.

    Returns:
        One row per column: dtype, nulls, blank strings, placeholder strings,
        and for timestamp columns the representation and the number of
        non-null values that failed to parse.
    """
    records = []
    for column in REQUIRED_COLUMNS:
        values = df[column]
        nulls = [_is_null(v) for v in values]
        strings = [v.strip() for v in values if isinstance(v, str)]
        parsed_column = TIMESTAMP_COLUMNS.get(column)
        failures = None
        if parsed_column is not None:
            failures = int(sum(not n and pd.isna(p) for n, p in zip(nulls, df[parsed_column])))
        records.append({
            "column": column,
            "dtype": str(values.dtype),
            "n_null": int(sum(nulls)),
            "n_empty": sum(s == "" for s in strings),
            "n_placeholder": sum(s in MISSING_PLACEHOLDERS for s in strings),
            "timestamp_repr": reprs.get(column, ""),
            "n_parse_failures": failures,
        })
    return pd.DataFrame(records)


def _flag(rule_id: str, group_id: object = None, edit_id: object = None, source_file: object = None,
          source_row: object = None, field: str = "", evidence: str = "") -> dict:
    """Builds one flag record."""
    rule = _RULES_BY_ID[rule_id]
    return {
        "rule_id": rule_id, "severity": rule.severity, "scope": rule.scope,
        "group_id": None if _is_null(group_id) else str(group_id),
        "edit_completion_id": None if _is_null(edit_id) else str(edit_id),
        "source_file": source_file, "source_row": source_row,
        "field": field, "evidence": evidence, "recommended_treatment": rule.treatment,
    }


def _row_flag(rule_id: str, row: pd.Series, field: str, evidence: str) -> dict:
    """Builds a flag that points at one source row."""
    return _flag(rule_id, row["outcome_completion_id"], row["edit_completion_id"],
                 row["source_file"], row["source_row"], field, evidence)


def _contained(part: object, whole: object) -> bool | None:
    """Returns whether part is in whole, or None when either is null (nothing to check)."""
    if _is_null(part) or _is_null(whole):
        return None
    return str(part) in str(whole)


def _row_rules(df: pd.DataFrame, reprs: dict[str, str]) -> list[dict]:
    """Applies the rules that look at one row at a time."""
    flags = []
    missing = {field: is_missing_id(df[field]) for field in ("outcome_completion_id", "edit_completion_id")}
    for index, row in df.iterrows():
        for field, mask in missing.items():
            if mask[index]:
                flags.append(_row_flag("V_ID_MISSING", row, field, f"{field} is null, empty or a placeholder"))
        if pd.isna(row["edit_ts_parsed"]):
            reason = "is null" if _is_null(row["edit_timestamp"]) else f"does not parse as {reprs.get('edit_timestamp')}"
            flags.append(_row_flag("V_TS_UNPARSEABLE", row, "edit_timestamp", f"edit_timestamp {reason}"))
        if _is_null(row["edit_full_file"]):
            flags.append(_row_flag("V_CODE_MISSING", row, "edit_full_file", "edit_full_file is null"))
        if row["is_outcome_parsed"] is None:
            flags.append(_row_flag("V_BOOL_UNPARSEABLE", row, "is_outcome", "is_outcome is null or not a known spelling"))
        for field in ("edit_snippet", "edit_full_snippet"):
            if _contained(row[field], row["edit_full_file"]) is False:
                flags.append(_row_flag("V_SNIPPET_EDIT", row, field, f"{field} not found in edit_full_file"))
        for field in ("outcome_snippet", "outcome_full_snippet"):
            if _contained(row[field], row["outcome_full_file"]) is False:
                flags.append(_row_flag("V_OUTCOME_ROW", row, field, f"{field} not found in outcome_full_file"))
        edit_ts, outcome_ts = row["edit_ts_parsed"], row["outcome_ts_parsed"]
        if not pd.isna(edit_ts) and not pd.isna(outcome_ts) and edit_ts > outcome_ts:
            flags.append(_row_flag("V_EDIT_AFTER_OUTCOME", row, "edit_timestamp",
                                   "edit_timestamp is later than outcome_timestamp"))
    return flags


def _content_key(row: pd.Series) -> tuple:
    """The values of every required field, with missing values made comparable."""
    return tuple(None if _is_null(row[c]) else row[c] for c in REQUIRED_COLUMNS)


def _group_rules(df: pd.DataFrame) -> list[dict]:
    """Applies the rules that look at one group at a time, plus V_ID_CROSS_GROUP."""
    flags = []
    valid = df[~is_missing_id(df["outcome_completion_id"]) & ~is_missing_id(df["edit_completion_id"])]
    # V_ID_CROSS_GROUP: an edit ID shared by several groups; every such row is flagged.
    groups_per_edit = valid.groupby("edit_completion_id")["outcome_completion_id"].nunique()
    shared = set(groups_per_edit[groups_per_edit > 1].index)
    for _, row in valid[valid["edit_completion_id"].isin(shared)].iterrows():
        count = groups_per_edit[row["edit_completion_id"]]
        flags.append(_row_flag("V_ID_CROSS_GROUP", row, "edit_completion_id",
                               f"edit_completion_id appears in {count} groups"))

    rows_with_group = df[~is_missing_id(df["outcome_completion_id"])]
    has_edit_id = ~is_missing_id(rows_with_group["edit_completion_id"])
    for group_id, rows in rows_with_group.groupby("outcome_completion_id", sort=True):
        # Rows that share an edit ID: identical content is a duplicate, anything else a conflict.
        n_conflicts, n_duplicates, differing = 0, 0, set()
        for _, same_id in rows[has_edit_id[rows.index]].groupby("edit_completion_id"):
            if len(same_id) < 2:
                continue
            keys = [_content_key(r) for _, r in same_id.iterrows()]
            if len(set(keys)) == 1:
                n_duplicates += 1
            else:
                n_conflicts += 1
                differing.update(c for i, c in enumerate(REQUIRED_COLUMNS) if len({k[i] for k in keys}) > 1)
        if n_conflicts:
            flags.append(_flag("V_ID_CONFLICT", group_id, field="edit_completion_id",
                               evidence=f"{n_conflicts} shared edit_completion_id values with differing "
                                        f"fields: {', '.join(sorted(differing))}"))
        if n_duplicates:
            flags.append(_flag("V_ID_DUPLICATE", group_id, field="edit_completion_id",
                               evidence=f"{n_duplicates} edit_completion_id values shared by identical rows"))
        times = rows["edit_ts_parsed"].dropna()
        n_tied = int(times.duplicated(keep=False).sum())
        if n_tied:
            flags.append(_flag("V_TS_TIE", group_id, field="edit_timestamp",
                               evidence=f"{n_tied} rows share an edit_timestamp with another row"))
        for field, rule_id in (("user_id", "V_META_USER"), ("model", "V_META_MODEL")):
            n_distinct = rows[field].nunique(dropna=True)
            if n_distinct > 1:
                flags.append(_flag(rule_id, group_id, field=field, evidence=f"{n_distinct} distinct {field} values"))
        if not any(v is True for v in rows["is_outcome_parsed"]):
            flags.append(_flag("V_NO_AI_COMPLETION", group_id, field="is_outcome",
                               evidence="no row has is_outcome = True"))
    return flags


def validate(df: pd.DataFrame, reprs: dict[str, str] | None = None) -> pd.DataFrame:
    """Applies every validation rule.

    V_TS_MIXED_REPR is not flagged here: decode.add_parsed_columns stops the
    run before validation when it applies.

    Args:
        df: Rows from decode.add_parsed_columns, with source locators.
        reprs: The timestamp representations, used in evidence text only.

    Returns:
        One flag per affected row (row rules), per affected group (group rules)
        and one dataset flag (V_SYNTAX_NOT_CHECKED), with FLAG_COLUMNS.
    """
    reprs = reprs or {}
    flags = _row_rules(df, reprs) + _group_rules(df)
    flags.append(_flag("V_SYNTAX_NOT_CHECKED", field="", evidence="syntax status is not measured in v1"))
    return pd.DataFrame(flags, columns=list(FLAG_COLUMNS))


def summarize(flags: pd.DataFrame, n_rows: int, n_groups: int, population: str) -> pd.DataFrame:
    """Turns flags into one failure-rate row per rule, including rules that never fired.

    n_affected counts distinct rows (row rules), distinct groups (group rules)
    or flags (dataset rules). Errors and warnings stay separate through the
    severity column.

    Args:
        flags: Flags from validate, possibly filtered to a population.
        n_rows: Rows in the population.
        n_groups: Groups in the population.
        population: A label, for example "all" or "sampled".

    Returns:
        A table with SUMMARY_COLUMNS; rate is NaN when the denominator is 0.
    """
    records = []
    for rule in RULES:
        mine = flags[flags["rule_id"] == rule.rule_id]
        kind = _DENOMINATOR_KIND[rule.scope]
        if kind == "rows":
            denominator = n_rows
            n_affected = len(mine[["source_file", "source_row"]].drop_duplicates())
        elif kind == "groups":
            denominator = n_groups
            n_affected = mine["group_id"].nunique()
        else:
            denominator = 1
            n_affected = len(mine)
        records.append({
            "population": population, "rule_id": rule.rule_id, "severity": rule.severity,
            "description": rule.description, "denominator_kind": kind, "denominator": denominator,
            "n_affected": n_affected, "rate": n_affected / denominator if denominator else float("nan"),
        })
    return pd.DataFrame(records, columns=list(SUMMARY_COLUMNS))
