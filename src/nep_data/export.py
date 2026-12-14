"""Export of distinct-state streams as `nep_eval` trajectories (protocol DR-12).

One trajectory per stream: its steps are the stream's distinct states, in order, so `nep_eval`'s anchors (every
step except the last) are exactly the evaluation manifest's anchors (notebook 10). The single file of every step is
the stream itself. The data contract is `nep_eval.data` (one JSON object per line).
"""
import numpy as np
import pandas as pd

__all__ = ["stream_language", "trajectory_record"]


def stream_language(grammars: pd.Series) -> str:
    """The language of a stream: its most frequent tree-sitter grammar among its states.

    `nep_eval` puts the language after a code fence, so it must be a real language name, and the "js_ts" family is
    not one. Streams of that family can switch grammar from state to state (notebook 05), so the most frequent one
    is taken, with ties broken alphabetically. A stream without any grammar (the "unknown" family) is "text".
    """
    counts = grammars.dropna().value_counts()
    if counts.empty:
        return "text"
    top = counts[counts == counts.max()].index
    return str(sorted(top)[0])


def _plain(value: object) -> object:
    """Converts numpy scalars and arrays (and lists or dicts of them) to plain Python values for JSON."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def trajectory_record(trajectory_id: str, developer_id: str, work_id: str | None, split: str, language: str,
                      metadata: dict, texts: list[str], step_metadata: list[dict]) -> dict:
    """One trajectory in the `nep_eval` data contract.

    Args:
        trajectory_id: The trajectory's identifier; also the file identifier of every step.
        developer_id: The developer, for `nep_eval`'s developer-disjoint split check.
        work_id: The piece of work, or None when there is none.
        split: "train", "validation" or "test".
        language: The code-fence language.
        metadata: Trajectory-level metadata.
        texts: The full text of each step, in order; at least two.
        step_metadata: One metadata dict per step.

    Returns:
        A JSON-ready dict with plain Python values.
    """
    assert len(texts) >= 2, "a trajectory needs at least two states"
    assert len(texts) == len(step_metadata), "one metadata dict per step"
    steps = [{"step_index": i, "files": [{"file_id": trajectory_id, "content": text, "cursor": None}],
              "metadata": _plain(meta)} for i, (text, meta) in enumerate(zip(texts, step_metadata))]
    return {"trajectory_id": trajectory_id, "developer_id": developer_id, "work_id": work_id, "split": split,
            "language": language, "metadata": _plain(metadata), "steps": steps}
