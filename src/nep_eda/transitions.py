"""Stream transitions: the step from one snapshot of a stream to the next.

Notebook 08 defined these measures inline. They move here because notebooks 10 and 12 use them too.
"""
from rapidfuzz import fuzz


def similarity(a: str, b: str) -> float:
    """Data engineering's character similarity of two texts: rapidfuzz `fuzz.ratio` / 100, in [0, 1].

    Args:
        a: One text.
        b: The other text.

    Returns:
        1.0 for equal texts (including two empty texts), 0.0 for texts with nothing in common.
    """
    return fuzz.ratio(a, b) / 100
