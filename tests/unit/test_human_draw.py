"""Tests for nep_traj_analysis.human.config and human.draw: the sheet config, the strata and the draw of items."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nep_eval.config import ConfigError
from nep_traj_analysis.human.config import load_sheet_config, sheet_paths
from nep_traj_analysis.human.draw import check_quotas, draw_items, possible_strata, step_frame, stratum

CONFIG = {
    "sheet_name": "run_x_h1", "description": "test", "runs": ["run_x", "run_y"], "output_root": "out",
    "results_root": "results", "clean_streams_dir": "clean", "assign": None,
    "draw": {"stratify_by": "intent_change", "quotas": {"both yes": 2, "runs differ": 1}, "max_per_window": 1,
             "seed": 7},
}


def write_config(tmp_path: Path, **changes: object) -> Path:
    raw = {**CONFIG, "draw": dict(CONFIG["draw"])}
    for key, value in changes.items():
        if key in raw["draw"]:
            raw["draw"][key] = value
        else:
            raw[key] = value
    path = tmp_path / "sheet.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_config_loads_and_places_the_folders(tmp_path: Path) -> None:
    config = load_sheet_config(write_config(tmp_path))
    assert config.draw.quotas == {"both yes": 2, "runs differ": 1}
    paths = sheet_paths(config)
    assert paths.sheet_dir.parts[-4:] == ("run_x", "human", "run_x_h1", "sheet")
    assert paths.results_dir.parts[-4:] == ("results", "run_x", "human", "run_x_h1")


@pytest.mark.parametrize("changes", [
    {"runs": ["a", "b", "c"]}, {"runs": ["a", "a"]}, {"runs": []},
    {"quotas": {"both yes": "all"}},             # "all" with a window limit
    {"quotas": {"both yes": 0}}, {"quotas": {"both yes": True}}, {"quotas": {"both yes": "some"}}, {"quotas": {}},
    {"max_per_window": 0}, {"sheet_name": "run x"},
])
def test_config_refuses_bad_values(tmp_path: Path, changes: dict) -> None:
    with pytest.raises(ConfigError):
        load_sheet_config(write_config(tmp_path, **changes))


def test_config_allows_all_without_a_window_limit(tmp_path: Path) -> None:
    config = load_sheet_config(write_config(tmp_path, quotas={"both yes": "all"}, max_per_window=None))
    assert config.draw.quotas == {"both yes": "all"} and config.draw.max_per_window is None


def test_stratum_and_possible_strata() -> None:
    assert stratum(["yes"]) == "yes"
    assert stratum(["yes", "yes"]) == "both yes"
    assert stratum(["unclear", "no"]) == "runs differ"
    assert possible_strata(["yes", "no"], 1) == ["yes", "no"]
    assert possible_strata(["yes", "no"], 2) == ["both yes", "both no", "runs differ"]
    check_quotas({"both no": 3, "runs differ": "all"}, ["yes", "no"], 2)
    with pytest.raises(ValueError, match="both maybe"):
        check_quotas({"both maybe": 1}, ["yes", "no"], 2)


def run_labels(intents: list[str], sha: str = "p1") -> pd.DataFrame:
    """A labels.csv of one window w0: a context step, then one labelled step per intent."""
    rows = [{"window_id": "w0", "t": 1, "source_key": "k0", "target_key": "k1", "is_context": True,
             "intent_change": "unclear", "prompt_sha": sha}]
    for i, intent in enumerate(intents, start=2):
        rows.append({"window_id": "w0", "t": i, "source_key": f"k{i - 1}", "target_key": f"k{i}", "is_context": False,
                     "intent_change": intent, "prompt_sha": sha})
    return pd.DataFrame(rows)


def test_step_frame_joins_the_runs_and_drops_context_steps() -> None:
    frame = step_frame({"run_x": run_labels(["yes", "no"]), "run_y": run_labels(["yes", "unclear"])}, "intent_change")
    assert frame[["t", "run_x", "run_y", "stratum"]].values.tolist() == [[2, "yes", "yes", "both yes"],
                                                                          [3, "no", "unclear", "runs differ"]]


def test_step_frame_refuses_runs_that_differ() -> None:
    with pytest.raises(ValueError, match="same steps"):
        step_frame({"run_x": run_labels(["yes", "no"]), "run_y": run_labels(["yes"])}, "intent_change")
    with pytest.raises(ValueError, match="one prompt"):
        step_frame({"run_x": run_labels(["yes"]), "run_y": run_labels(["yes"], sha="p2")}, "intent_change")


def candidate_steps() -> pd.DataFrame:
    # Ten windows of four steps. "runs differ" only occurs in w0 and w1, so it must draw before the large strata.
    rows = []
    for w in range(10):
        for t in range(1, 5):
            name = "runs differ" if (w < 2 and t == 1) else ("both yes" if t == 2 else "both no")
            rows.append({"window_id": f"w{w}", "t": t, "stratum": name})
    return pd.DataFrame(rows)


def test_draw_fills_quotas_with_one_step_per_window() -> None:
    quotas = {"both yes": 4, "both no": 4, "runs differ": 2}
    drawn = draw_items(candidate_steps(), quotas, max_per_window=1, seed=1)
    assert drawn["stratum"].value_counts().to_dict() == quotas
    assert drawn["window_id"].is_unique
    assert drawn["item_id"].tolist() == [f"H{i:02d}" for i in range(1, 11)]
    first = drawn.groupby("stratum")[["stratum_steps", "stratum_items"]].first()
    assert first.to_dict("index") == {"both yes": {"stratum_steps": 10, "stratum_items": 4},
                                      "both no": {"stratum_steps": 28, "stratum_items": 4},
                                      "runs differ": {"stratum_steps": 2, "stratum_items": 2}}


def test_draw_is_seeded() -> None:
    quotas = {"both yes": 4, "both no": 4, "runs differ": 2}
    a = draw_items(candidate_steps(), quotas, 1, seed=1)
    assert a.equals(draw_items(candidate_steps(), quotas, 1, seed=1))
    assert not a.equals(draw_items(candidate_steps(), quotas, 1, seed=2))


@pytest.mark.parametrize("seed", range(20))
def test_scarce_stratum_draws_first(seed: int) -> None:
    # Ten items in ten windows: this only works if "runs differ" takes w0 and w1 before the others can.
    quotas = {"both no": 4, "both yes": 4, "runs differ": 2}
    drawn = draw_items(candidate_steps(), quotas, 1, seed=seed)
    assert set(drawn.loc[drawn["stratum"] == "runs differ", "window_id"]) == {"w0", "w1"}


def test_draw_refuses_an_impossible_quota() -> None:
    with pytest.raises(ValueError, match="runs differ"):
        draw_items(candidate_steps(), {"runs differ": 3}, 1, seed=1)
    with pytest.raises(ValueError, match="both maybe"):
        draw_items(candidate_steps(), {"both maybe": 1}, None, seed=1)


def test_draw_all_takes_every_step_and_groups_items_by_window() -> None:
    drawn = draw_items(candidate_steps(), {"both no": "all", "runs differ": "all"}, None, seed=3)
    assert len(drawn) == 28 + 2
    # Items of one window follow each other, in step order.
    runs = (drawn["window_id"] != drawn["window_id"].shift()).sum()
    assert runs == drawn["window_id"].nunique()
    assert drawn.groupby("window_id")["t"].apply(lambda t: t.is_monotonic_increasing).all()


def test_draw_respects_a_larger_window_limit() -> None:
    drawn = draw_items(candidate_steps(), {"both no": 12}, max_per_window=2, seed=4)
    assert len(drawn) == 12 and drawn["window_id"].value_counts().max() <= 2


def test_item_ids_widen_past_99_items() -> None:
    steps = pd.DataFrame({"window_id": [f"w{i}" for i in range(120)], "t": 1, "stratum": "both no"})
    drawn = draw_items(steps, {"both no": "all"}, None, seed=1)
    assert drawn["item_id"].iloc[0] == "H001" and drawn["item_id"].iloc[-1] == "H120"


ASSIGN = {"labellers": ["L1", "L2", "L3", "L4", "L5"], "per_item": 3, "seed": 11}


def test_config_without_assignment_needs_the_key(tmp_path: Path) -> None:
    assert load_sheet_config(write_config(tmp_path)).assign is None
    raw = {key: value for key, value in CONFIG.items() if key != "assign"}
    path = tmp_path / "no_assign.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="assign"):
        load_sheet_config(path)


def test_config_builds_the_assignment(tmp_path: Path) -> None:
    config = load_sheet_config(write_config(tmp_path, assign=ASSIGN))
    assert config.assign.labellers == ASSIGN["labellers"] and config.assign.per_item == 3 and config.assign.seed == 11


@pytest.mark.parametrize("changes", [
    {"per_item": 0}, {"per_item": 6}, {"per_item": True}, {"labellers": []}, {"labellers": ["L1", "L1"]},
    {"labellers": ["Jane Doe"]}, {"seed": "x"}, {"extra": 1},
])
def test_config_refuses_bad_assignments(tmp_path: Path, changes: dict) -> None:
    with pytest.raises(ConfigError, match="assign"):
        load_sheet_config(write_config(tmp_path, assign={**ASSIGN, **changes}))
