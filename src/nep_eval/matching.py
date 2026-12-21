"""Match credit between predicted and reference edit blocks (match_v1).

Definitions follow docs/project-context.md, section "Shared notation":
the match credit is q = L * C * O (location, content, operation), the content
credit is C = 2 * LCS / (|a| + |b|), and the block score is the maximum-total
one-to-one assignment M(P, R) = max over one-to-one A of sum of q(p, r).
"""

from collections.abc import Callable

import numpy as np
from rapidfuzz.distance import LCSseq
from scipy.optimize import linear_sum_assignment

from nep_eval.diffs import Block

MATCH_VERSION = "match_v1"
LOCATION_MATCH_VERSION = "match_location_v1"
CONTENT_MATCH_VERSION = "match_content_v1"


def lcs_length(a: str, b: str) -> int:
    """Returns the exact longest-common-subsequence length of two strings."""
    return int(LCSseq.similarity(a, b))


def content_credit(a: str, b: str) -> float:
    """Returns C = 2 * LCS / (|a| + |b|) on exact characters.

    Two empty payloads give 1.0 and exactly one empty payload gives 0.0.
    """
    if a == "" and b == "":
        return 1.0
    if a == "" or b == "":
        return 0.0
    return 2 * lcs_length(a, b) / (len(a) + len(b))


def match_credit(p: Block, r: Block) -> float:
    """Returns q = L * C * O for a predicted block p and a reference block r.

    L is 1 only if the full span [start, end) is identical (strict location).
    O is 1 only if the operations are equal. C is the content credit of the
    payloads. A deletion payload is the removed text, so with the same span
    its C is 1 and deletions are judged by location and operation.
    """
    location = 1.0 if (p.start == r.start and p.end == r.end) else 0.0
    operation = 1.0 if p.op == r.op else 0.0
    if location == 0.0 or operation == 0.0:
        return 0.0
    return location * content_credit(p.payload, r.payload) * operation


def location_credit(p: Block, r: Block) -> float:
    """Returns q = L alone (match_location_v1): 1 for an identical span, else 0.

    Used by location-only edit F1 (A1 in docs/metric-definitions.md).
    """
    return 1.0 if (p.start == r.start and p.end == r.end) else 0.0


def content_only_credit(p: Block, r: Block) -> float:
    """Returns q = C alone (match_content_v1), whatever the site or operation.

    Used by content-only edit F1 (A2 in docs/metric-definitions.md).
    """
    return content_credit(p.payload, r.payload)


def max_one_to_one(q: np.ndarray) -> tuple[float, list[tuple[int, int, float]]]:
    """Returns M(P, R) and the matched pairs for a credit matrix q.

    Args:
        q: Array of shape (num_pred, num_ref) holding match credits.

    Returns:
        The maximum total credit, and the assigned (pred_index, ref_index, q)
        pairs sorted by pred_index. Pairs with q = 0 are not recorded.
    """
    if q.shape[0] == 0 or q.shape[1] == 0:
        return 0.0, []
    rows, cols = linear_sum_assignment(q, maximize=True)
    pairs = [(int(i), int(j), float(q[i, j])) for i, j in zip(rows, cols) if q[i, j] > 0]
    pairs.sort(key=lambda pair: pair[0])
    return float(sum(credit for _, _, credit in pairs)), pairs


def match_blocks(
    pred: list[Block],
    ref: list[Block],
    credit: Callable[[Block, Block], float] = match_credit,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Builds the credit matrix for two block lists and assigns them one-to-one.

    Under strict location each span holds at most one block per side, so the
    assignment is unique. The solver is kept because it is the definition of
    M, and it is what makes content-only credit, where any pair can earn
    credit, a true maximum.

    Args:
        pred: Predicted blocks.
        ref: Reference blocks.
        credit: The pair credit q; match_v1's L * C * O by default.
    """
    q = np.zeros((len(pred), len(ref)), dtype=float)
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            q[i, j] = credit(p, r)
    return max_one_to_one(q)
