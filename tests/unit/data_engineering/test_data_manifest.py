"""Tests for nep_data.manifest: window status, window exposure and anchor weights (protocol rules A, W, DR-10)."""
import pandas as pd
import pytest

from nep_data.manifest import anchor_weights, anchor_windows, window_status


def test_a_window_with_no_event_and_enough_steps_is_observed():
    assert window_status(["continues", "continues"], 2, uncertain_unresolves=True) == "observed"


def test_the_first_event_on_the_path_decides_the_status():
    path = ["continues", "uncertain", "ends"]
    assert window_status(path, 3, uncertain_unresolves=True) == "unresolved_continuity"
    assert window_status(path, 3, uncertain_unresolves=False) == "unresolved_artifact_switch"
    assert window_status(["ends", "uncertain"], 2, uncertain_unresolves=True) == "unresolved_artifact_switch"


def test_events_beyond_the_horizon_do_not_matter():
    assert window_status(["continues", "ends"], 1, uncertain_unresolves=True) == "observed"


def test_a_stream_that_ends_first_censors_the_window():
    assert window_status(["continues"], 2, uncertain_unresolves=True) == "censored_end_of_stream"
    assert window_status(["ends"], 2, uncertain_unresolves=True) == "unresolved_artifact_switch"


def _stream(multiplicities: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A stream of distinct texts a, b, c, d with the given capture multiplicities, one second per capture."""
    texts = ["a\n", "a\nb\n", "a\nb\nc\n", "x\n"]
    first_pos, pos = [], 0
    for m in multiplicities:
        first_pos.append(pos)
        pos += m
    states = pd.DataFrame({"dpos": range(4), "first_pos": first_pos,
                           "last_pos": [p + m - 1 for p, m in zip(first_pos, multiplicities)], "text": texts})
    states["first_time"], states["last_time"] = states["first_pos"], states["last_pos"]
    steps = pd.DataFrame({"dpos": [1, 2, 3], "line_work": [1, 1, 4], "bridges_dropped": [False, True, False],
                          "order_unknown_tie": [False, False, False], "continuity": ["continues", "continues", "uncertain"],
                          "cut": [False, True, False]})
    return states, steps


def test_window_exposure_counts_the_distinct_clock_and_the_raw_clock():
    states, steps = _stream([1, 1, 1, 1])
    windows = anchor_windows(states, steps, [1, 2], ["cut"]).set_index("dpos")
    assert list(windows.index) == [0, 1, 2]
    assert windows.loc[0, "states_h2"] == 2 and windows.loc[0, "raw_steps_h2"] == 2
    assert windows.loc[0, "u_h2"] == 2 and windows.loc[0, "d_h2"] == 2  # a -> a,b,c adds two lines
    assert windows.loc[0, "drops_h2"] == 1 and windows.loc[0, "cut_h2"] == 1
    assert windows.loc[2, "status_h1"] == "unresolved_continuity" and windows.loc[2, "status_alt_h1"] == "observed"
    assert windows.loc[2, "status_h2"] == "unresolved_continuity" and windows.loc[2, "status_alt_h2"] == "censored_end_of_stream"
    assert windows.loc[2, "states_h2"] == 1  # censored: the exposure covers only what was observed


def test_a_duplicate_capture_changes_the_raw_clock_only():
    single = anchor_windows(*_stream([1, 1, 1, 1]), [1, 2], ["cut"])
    repeated = anchor_windows(*_stream([1, 2, 1, 1]), [1, 2], ["cut"])
    distinct_clock = [c for c in single.columns if not c.startswith(("raw_steps", "elapsed_s"))]
    pd.testing.assert_frame_equal(single[distinct_clock], repeated[distinct_clock])
    assert repeated.loc[0, "raw_steps_h2"] == single.loc[0, "raw_steps_h2"] + 1
    assert repeated.loc[0, "elapsed_s_h2"] == single.loc[0, "elapsed_s_h2"] + 1


def test_intent_cuts_never_shorten_follow_up():
    states, steps = _stream([1, 1, 1, 1])
    with_cuts = anchor_windows(states, steps.assign(cut=True), [1, 2], ["cut"])
    without = anchor_windows(states, steps.assign(cut=False), [1, 2], ["cut"])
    status = [c for c in with_cuts.columns if c.startswith("status")]
    pd.testing.assert_frame_equal(with_cuts[status], without[status])


def test_weights_sum_to_one_per_developer():
    developer = pd.Series(["d1", "d1", "d1", "d2"])
    work = pd.Series([1, 1, 2, 5])
    weights = anchor_weights(developer, work)
    assert weights.groupby(developer)["w_developer"].sum().tolist() == pytest.approx([1.0, 1.0])
    assert weights["w_developer"].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 1.0])
    assert weights["w_developer_work"].tolist() == pytest.approx([0.25, 0.25, 0.5, 1.0])
    assert weights["w_anchor"].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_work_weights_refuse_a_developer_with_no_work():
    with pytest.raises(AssertionError):
        anchor_weights(pd.Series(["d1"]), pd.Series([0]))
