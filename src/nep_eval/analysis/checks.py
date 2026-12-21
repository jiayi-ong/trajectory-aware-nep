"""Comparability checks for paired analysis (design 6.7.4)."""

import pandas as pd

from nep_eval.analysis.gather import metric_info

# Index columns that must be equal across conditions for a paired comparison.
REQUIRED_EQUAL = ("dataset_sha", "schedule_hash", "parser_version", "diff_version", "match_version")


def differing_fields(selected: pd.DataFrame) -> pd.DataFrame:
    """Returns the columns whose values differ across rows, one row per condition.

    The path column is left out because it differs for every folder.
    """
    columns = [c for c in selected.columns if c != "path" and selected[c].nunique(dropna=False) > 1]
    return selected[columns].reset_index(drop=True)


def check_paired_comparable(
    selected: pd.DataFrame, metadata: dict[str, dict], metric_names: list[str]
) -> None:
    """Raises if the selected conditions cannot be compared example by example.

    Args:
        selected: The selected index rows.
        metadata: scored_key -> scoring_metadata dict.
        metric_names: The metric names the analysis will use.

    Raises:
        ValueError: Naming the first field among REQUIRED_EQUAL that differs,
            or the first metric name whose key, version or params differ, or
            that is absent in a condition.
    """
    for field in REQUIRED_EQUAL:
        if selected[field].nunique(dropna=False) > 1:
            raise ValueError(f"conditions are not comparable: {field} differs: "
                             f"{dict(zip(selected['scored_key'], selected[field]))}")
    infos = {key: metric_info(metadata[key]) for key in selected["scored_key"]}
    for name in metric_names:
        for key, info in infos.items():
            if name not in info:
                raise ValueError(f"metric {name!r} is absent in condition {key}")
        reference_key = selected["scored_key"].iloc[0]
        reference = infos[reference_key][name]
        for key, info in infos.items():
            for part in ("key", "version", "params"):
                if info[name][part] != reference[part]:
                    raise ValueError(
                        f"metric {name!r}: {part} differs between {reference_key} "
                        f"({reference[part]}) and {key} ({info[name][part]})")
