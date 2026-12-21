"""Load DECODE and build an ordered snapshot table (one row per code state).

Decisions (documented so they can be revisited once rows 8-10 settle field definitions):
- Code state = edit_full_file.
- Trajectory key = outcome_completion_id.
- Order = edit_timestamp, tie-break edit_completion_id, then original row id.
- Exact duplicate (outcome_completion_id, edit_completion_id) events are dropped (keep first);
  a later state that happens to equal an earlier one is KEPT (it's a legitimate return).
- Outcome variants are NOT used to split; each row gets an outcome_variant index
  (order of first appearance of distinct outcome_full_file values) so the detector can use switches.
- Empty / literal "None" states are kept and flagged, never silently dropped.
"""
from __future__ import annotations

import glob
import hashlib
from pathlib import Path

import pandas as pd

ID = "outcome_completion_id"
STATE = "edit_full_file"
REQUIRED = [ID, "edit_completion_id", "edit_timestamp", STATE]


def _expand(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            out += sorted(str(x) for x in pp.glob("*.parquet"))
        else:
            out += sorted(glob.glob(p)) or [p]
    return out


def _to_utc(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")
    return pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="s", utc=True)


def is_empty_state(x) -> bool:
    return x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() in ("", "None")


def state_hash(x) -> str:
    return hashlib.sha1(("" if is_empty_state(x) else str(x)).encode("utf-8", "replace")).hexdigest()[:16]


def load_raw(paths: list[str]) -> pd.DataFrame:
    files = _expand(paths)
    if not files:
        raise FileNotFoundError(f"no parquet files in {paths}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns {missing}; have {list(df.columns)}")
    df["source_row"] = range(len(df))  # traceability back to the raw release
    return df


def build_snapshots(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report: dict = {"raw_rows": len(df)}
    d = df.copy()
    d["edit_ts"] = _to_utc(d["edit_timestamp"])
    if "outcome_timestamp" in d:
        d["outcome_ts"] = _to_utc(d["outcome_timestamp"])
    bad = d[ID].isna() | d["edit_completion_id"].isna() | d["edit_ts"].isna()
    report["dropped_missing_key_or_time"] = int(bad.sum())
    d = d[~bad]
    dup = d.duplicated([ID, "edit_completion_id"], keep="first")
    report["dropped_duplicate_events"] = int(dup.sum())
    d = d[~dup]
    d = d.sort_values([ID, "edit_ts", "edit_completion_id", "source_row"], kind="mergesort")
    d["idx"] = d.groupby(ID).cumcount()
    d["n_snapshots"] = d.groupby(ID)["idx"].transform("size")
    d["is_empty"] = d[STATE].map(is_empty_state)
    d["state_hash"] = d[STATE].map(state_hash)
    if "outcome_full_file" in d:
        h = d["outcome_full_file"].map(state_hash)
        d["outcome_variant"] = (
            pd.Series(h.values, index=d.index).groupby(d[ID]).transform(lambda s: pd.factorize(s)[0])
        )
    else:
        d["outcome_variant"] = 0
    report["snapshots"] = len(d)
    report["trajectories"] = int(d[ID].nunique())
    report["empty_states"] = int(d["is_empty"].sum())
    report["tied_timestamps"] = int(d.duplicated([ID, "edit_ts"]).sum())
    keep = [ID, "idx", "n_snapshots", "edit_completion_id", "edit_ts", "source_row", STATE,
            "is_empty", "state_hash", "outcome_variant"]
    for c in ("outcome_ts", "user_id", "model", "is_outcome"):
        if c in d:
            keep.append(c)
    return d[keep].reset_index(drop=True), report
