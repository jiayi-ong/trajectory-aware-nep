"""Tests for nep_data.clean_streams: the steps of the EDA's cleaning (D1-D10), in the order of
data_engineering/notebooks/01_clean_streams.ipynb, on a small synthetic dataset."""
import pandas as pd
import pytest

from nep_data.clean_streams import (CleaningSettings, build_items, chain_steps, developer_clusters,
                                    mark_capture_defects, one_text_per_snapshot, place_y0, states_table,
                                    step_flags, steps_table, stitch, stream_table)

SETTINGS = CleaningSettings(
    raw_dir="unused", output_dir="unused", expected_dataset_version="unused", trunc_min_lines=5,
    trunc_restore_share=0.9, trunc_max_k=7, window_stream_share=0.5, family_per_stream=5, large_file_chars=10_000,
    placeholders=["<SECRET>", "<PRIVATE_PERSON>"], min_fixed_chars=3, low_sim=0.5, return_sim=0.9,
    shape_containment=0.8, near_sim=0.9, gap_valley_s=25_740, distinct_line_min_chars=40,
    distinct_line_max_streams=10, dev_link_min_lines=5)

A = "import os\nvalue = compute(1)\nprint(value)\n"
COMPLETION = "result = value * 2\n"
WINDOW = "ute(1)\nprint(value)\nresult = value * 2\n"        # starts inside "value = compute(1)": a capture window
B = A + COMPLETION + "print(result)\n"
TAGGED = B + "token = '<SECRET>'\n"
LITERAL = B + "token = 'abc123'\n"                            # the same line with the hidden value: a redaction flip
D = "def f(x):\n    return x\n"
D2 = D + "\nprint(f(1))\n"
D3 = D2 + "print(f(2))\n"
E = "const x = 1;\nconsole.log(x);\n"


def make_rows() -> pd.DataFrame:
    """Raw rows of three streams.

    Stream 0 (developer u1): group g1 with request snapshot "g1"; its y0 carries a byte-order mark and lies between
    "g1" and the window e2. e3 is marked as a request whose acceptance is in no stream. e4 -> e5 only reveals a
    hidden value.
    Stream 1 (u1): group g2, whose developer edits while waiting (e7), so its y0 is stale.
    Stream 2 (u2): groups g3 and g4 share their only snapshot and disagree, so neither y0 is known.
    """
    y0_g1 = "﻿" + A + COMPLETION
    specs = [  # (group, snapshot, time, text, is_outcome, user, outcome time, completion, y0)
        ("g1", "g1", 100, A, True, "u1", 150, COMPLETION, y0_g1),
        ("g1", "e2", 200, WINDOW, False, "u1", 150, COMPLETION, y0_g1),
        ("g1", "e3", 300, B, True, "u1", 150, COMPLETION, y0_g1),
        ("g1", "e4", 400, TAGGED, False, "u1", 150, COMPLETION, y0_g1),
        ("g1", "e5", 500, LITERAL, False, "u1", 150, COMPLETION, y0_g1),
        ("g2", "g2", 1000, D, True, "u1", 1020, "x = 1\n", D + "x = 1\n"),
        ("g2", "e7", 1010, D2, False, "u1", 1020, "x = 1\n", D + "x = 1\n"),
        ("g2", "e8", 1100, D3, False, "u1", 1020, "x = 1\n", D + "x = 1\n"),
        ("g3", "s9", 2000, E, False, "u2", 2050, "a", "Y3"),
        ("g4", "s9", 2000, E, False, "u2", 2060, "b", "Y4"),
    ]
    return pd.DataFrame([
        {"outcome_completion_id": g, "outcome_timestamp": ot, "edit_completion_id": e, "edit_timestamp": t,
         "is_outcome": flag, "user_id": u, "model": "m", "outcome": c, "outcome_snippet": c,
         "outcome_full_snippet": c, "outcome_full_file": y0, "edit_snippet": "", "edit_full_file": text,
         "edit_full_snippet": "", "source_file": "f.parquet", "source_row": i}
        for i, (g, e, t, text, flag, u, ot, c, y0) in enumerate(specs)])


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    """The steps in the notebook's order, and the tables they give."""
    rows = make_rows()
    snapshots, pieces = one_text_per_snapshot(rows, SETTINGS.placeholders)
    snapshots, window_pieces = mark_capture_defects(snapshots, SETTINGS)
    snapshots = stitch(snapshots, pieces, rows)
    streams = stream_table(snapshots, window_pieces, SETTINGS)
    events = place_y0(rows, snapshots, SETTINGS)
    items = build_items(snapshots, events, rows)
    steps = step_flags(chain_steps(items), items, rows, SETTINGS)
    states = states_table(items, streams)
    streams["n_states"] = states.groupby("stream_id").size().reindex(streams.index, fill_value=0)
    return {"snapshots": snapshots, "events": events, "streams": streams.reset_index(), "states": states,
            "steps": steps_table(steps, states)}


def test_window_snapshot_is_dropped_and_no_state(tables: dict[str, pd.DataFrame]) -> None:
    snapshots = tables["snapshots"].set_index("edit_completion_id")
    assert snapshots["dropped"].to_dict() == {"e2": True, **{k: False for k in snapshots.index if k != "e2"}}
    assert snapshots.loc["e2", "start_mid_line"]
    assert "e2" not in set(tables["states"]["state_key"])


def test_states_in_order_with_inserted_y0(tables: dict[str, pd.DataFrame]) -> None:
    states = tables["states"]
    by_stream = states.groupby("stream_id")["state_key"].agg(list).to_dict()
    assert by_stream == {0: ["g1", "y0:g1", "e3", "e4", "e5"], 1: ["g2", "e7", "e8"], 2: ["s9"]}
    y0 = states.set_index("state_key").loc["y0:g1"]
    assert y0["kind"] == "y0" and y0["time"] == 150 and y0["developer"] == "u1"
    assert y0["text"] == A + COMPLETION  # the byte-order mark is removed
    assert states.groupby("stream_id")["pos"].agg(list).to_dict() == {0: [0, 1, 2, 3, 4], 1: [0, 1, 2], 2: [0]}


def test_event_statuses(tables: dict[str, pd.DataFrame]) -> None:
    status = tables["events"].set_index("outcome_completion_id")["status"].to_dict()
    assert status == {"g1": "inserted", "g2": "stale", "g3": "unresolved", "g4": "unresolved"}


def test_step_labels_keys_and_flags(tables: dict[str, pd.DataFrame]) -> None:
    steps = tables["steps"].set_index(["source_key", "target_key"])
    assert steps["step_label"].to_dict() == {
        ("g1", "y0:g1"): "AI insertion seen",
        ("y0:g1", "e3"): "developer step",
        ("e3", "e4"): "possible AI insertion",     # e3 is marked as a request whose acceptance is not placed
        ("e4", "e5"): "developer step",
        ("g2", "e7"): "developer step",
        ("e7", "e8"): "AI insertion unseen",       # spans g2's stale acceptance
    }
    assert steps.loc[("y0:g1", "e3"), "bridges_dropped"] and steps.loc[("y0:g1", "e3"), "from_y0"]
    assert not steps.loc[("e3", "e4"), "bridges_dropped"]
    assert steps.loc[("e4", "e5"), "redaction_class"] == "flip only"
    assert steps.loc[("e4", "e5"), "flips_tag_to_literal"] == 1
    assert steps.loc[("g1", "y0:g1"), "redaction_class"] == "no tag in changed lines"
    assert (tables["steps"]["pos"] >= 1).all()


def test_streams_table(tables: dict[str, pd.DataFrame]) -> None:
    streams = tables["streams"].set_index("stream_id")
    assert streams["developer"].to_dict() == {0: "u1", 1: "u1", 2: "u2"}
    assert streams["n_states"].to_dict() == {0: 5, 1: 3, 2: 1}
    assert streams["n_snapshots"].to_dict() == {0: 4, 1: 3, 2: 1}  # kept snapshots: e2 is dropped
    assert set(streams["size_band"]) == {"< 10k chars"}
    assert set(streams["family"]) <= {"python", "js_ts", "unknown"}


def test_developer_clusters_link_developers_sharing_distinctive_lines() -> None:
    shared = "".join(f"shared_value_{i} = compute_something_long_enough({i})\n" for i in range(5))
    snapshots = pd.DataFrame({
        "piece_id": [0, 1, 2, 3],
        "user_id": ["u1", "u2", "u3", "u3"],
        "edit_full_file": [shared, shared + "x = 1\n", shared[:-1].split("\n", 1)[1], "y = 2\n"],
    })
    clusters = developer_clusters(snapshots, SETTINGS)
    # u1 and u2 share 5 distinctive lines; u3 shares only 4 of them.
    assert clusters.to_dict("records") == [{"developer": "u1", "cluster_id": 0}, {"developer": "u2", "cluster_id": 0}]
