"""A1 location-only and A2 content-only edit F1 (docs/metric-definitions.md, section 4).

Both pool exactly like M3 (ratios of summed credit and block counts). Only the
pair credit changes: A1 keeps the location factor L of match_v1, and A2 keeps
the content factor C. Reading them next to M3 tells a wrong-place miss from a
wrong-text miss.
"""

import pandas as pd

from nep_eval.matching import content_only_credit, location_credit
from nep_eval.metrics.base import MetricInput, Params
from nep_eval.metrics.common import PooledValue
from nep_eval.metrics.edit_f1 import edit_match_evidence, renamed_edit_pool


def location_f1_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for A1: credit 1 for an identical span, whatever the text."""
    return edit_match_evidence(item, item.futures[0], location_credit)


def pool_location_f1(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A1 into location_precision, location_recall and location_f1."""
    return renamed_edit_pool(table, "location")


def content_f1_evidence(item: MetricInput, params: Params) -> list[dict]:
    """Evidence for A2: LCS content credit for any pair, whatever the site or operation."""
    return edit_match_evidence(item, item.futures[0], content_only_credit)


def pool_content_f1(table: pd.DataFrame, params: Params) -> dict[str, PooledValue]:
    """Pools A2 into content_precision, content_recall and content_f1."""
    return renamed_edit_pool(table, "content")
