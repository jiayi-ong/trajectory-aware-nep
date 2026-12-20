"""Tests for nep_traj_analysis.human.config and human.draw: the batch config and the draw of whole windows."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nep_eval.config import ConfigError
from nep_eval.provenance import REPO_DIR
from nep_traj_analysis.human.config import batch_paths, load_batch_config
from nep_traj_analysis.human.draw import draw_items, step_frame

CONFIG = REPO_DIR / "llm-trajectory-analysis/configs/batches/v3_b1.yaml"


def write_config(tmp_path: Path, section: str | None = None, **changes: object) -> Path:
    """The first batch's config with some keys changed, at the top level or in one section."""
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    (data if section is None else data[section]).update(changes)
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_the_first_batch_config_loads_and_places_the_folders(tmp_path: Path) -> None:
    config = load_batch_config(write_config(tmp_path, output_root=str(tmp_path / "out"),
                                            results_root=str(tmp_path / "results")))
    paths = batch_paths(config)
    assert paths.sheets_dir == tmp_path / "out" / "v3_b1" / "sheets"
    assert paths.results_dir == tmp_path / "results" / "v3_b1"
    # What is sent belongs to the batch; what comes back belongs to a round of it.
    assert paths.responses_dir == tmp_path / "out" / "v3_b1" / "responses"
    assert paths.all_labels == tmp_path / "out" / "v3_b1_r1" / "all_labels.csv"
    assert paths.round_dir == tmp_path / "out" / "v3_b1_r1"
    assert paths.round_results_dir == tmp_path / "results" / "v3_b1_r1"
    assert config.labellers.codes == ["run_0007", "L1", "L2", "L3", "L4", "L5"]
    assert config.shares(141) == {"run_0007": 1.0, "L1": 0.6, "L2": 0.6, "L3": 0.6, "L4": 0.6, "L5": 0.6}


def with_assign(tmp_path: Path, assign: dict, min_steps: int) -> Path:
    """The first batch's config with another assignment and another size."""
    data = yaml.safe_load(write_config(tmp_path, "assign", **assign).read_text(encoding="utf-8"))
    data["sample"]["min_steps"] = min_steps
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("section, changes, match", [
    (None, {"batch": "v3 b1"}, "batch"),
    ("sample", {"min_steps": 0}, "min_steps"),
    ("labellers", {"llm": []}, "labellers.llm"),
    ("labellers", {"human": ["L1", "L1"]}, "twice"),
    ("labellers", {"human": ["Jane Doe"]}, "labellers.human"),
    ("assign", {"human_share": 1.2}, "human_share"),
    ("assign", {"min_labels": 7}, "min_labels"),
    ("assign", {"rule": "by_magic"}, "by_magic"),
    ("assign", {"human_share": None}, "human_share or human_steps"),          # neither, then both
    ("assign", {"human_steps": 30}, "human_share or human_steps"),
    ("assign", {"human_share": None, "human_steps": 0}, "human_steps"),
    ("assign", {"min_labels": 2}, "min_human_votes"),                         # the LLM and one person per step
    ("collect", {"round": 0}, "collect.round"),
    ("collect", {"skipped": ["L9"]}, "collect.skipped"),                      # not one of the batch's people
    ("collect", {"skipped": ["run_0007"]}, "collect.skipped"),
    ("collect", {"skipped": ["L1", "L1"]}, "collect.skipped"),
    ("reconcile", {"rule": "by_magic"}, "by_magic"),
    ("reconcile", {"min_agreement": 0.5}, "min_agreement"),
    ("reconcile", {"min_human_votes": 0}, "min_human_votes"),
])
def test_the_config_refuses_bad_values(tmp_path: Path, section: str | None, changes: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        load_batch_config(write_config(tmp_path, section, **changes))


def test_the_config_refuses_shares_too_small_for_min_labels_and_names_one_that_works(tmp_path: Path) -> None:
    # 1 x 1.0 + 5 x 0.5 = 3.5 labels per step on average, so 4 per step cannot be met; (4 - 1) / 5 = 0.6 can.
    with pytest.raises(ConfigError, match=r"human_share of at least 0\.6\b"):
        load_batch_config(write_config(tmp_path, "assign", human_share=0.5))


def test_a_number_of_steps_per_person_limits_the_batch(tmp_path: Path) -> None:
    # 5 people x 30 steps = 150 labels. With the LLM on every step, 3 labels per step need 2 people: 75 steps at most.
    per_person = {"human_share": None, "human_steps": 30, "min_labels": 3}
    config = load_batch_config(with_assign(tmp_path, per_person, min_steps=75))
    assert config.most_steps == 75
    assert config.shares(60)["L1"] == 0.5 and config.shares(20)["L1"] == 1.0   # nobody labels a step twice
    with pytest.raises(ConfigError, match="at most 75 steps"):
        load_batch_config(with_assign(tmp_path, per_person, min_steps=76))
    with pytest.raises(ConfigError, match="at most 50 steps"):                  # the LLM and three people per step
        load_batch_config(with_assign(tmp_path, {**per_person, "min_labels": 4}, min_steps=60))


def test_shares_set_no_limit_on_the_batch(tmp_path: Path) -> None:
    assert load_batch_config(write_config(tmp_path)).most_steps is None


def run_labels(n_windows: int = 8, sha: str = "p1") -> pd.DataFrame:
    """Labels of windows w0, w1, ...: window i has i + 1 labelled steps after one context step."""
    rows = [{"window_id": f"w{i}", "t": t, "stream_id": i, "pos": t, "source_key": f"w{i}s{t}",
             "target_key": f"w{i}s{t + 1}", "is_context": t == 1, "prompt_sha": sha}
            for i in range(n_windows) for t in range(1, i + 3)]
    return pd.DataFrame(rows)


WINDOWS = pd.DataFrame({"window_id": [f"w{i}" for i in range(8)], "stratum": ["a"] * 4 + ["b"] * 4,
                        "inclusion_prob": [0.5] * 4 + [0.1] * 4})


def test_step_frame_drops_context_steps() -> None:
    frame = step_frame({"r1": run_labels(), "r2": run_labels()})
    assert len(frame) == sum(range(1, 9)) and frame["t"].min() == 2


def test_step_frame_refuses_runs_that_differ() -> None:
    with pytest.raises(ValueError, match="prompt"):
        step_frame({"r1": run_labels(), "r2": run_labels(sha="p2")})
    with pytest.raises(ValueError, match="same steps"):
        step_frame({"r1": run_labels(), "r2": run_labels(7)})


def test_draw_takes_whole_windows_and_the_same_number_per_stratum() -> None:
    frame = step_frame({"r1": run_labels()})
    items = draw_items(frame, WINDOWS, min_steps=15, seed=1)
    sizes = frame.groupby("window_id").size()
    drawn = items.groupby("window_id").size()
    assert drawn.to_dict() == sizes[drawn.index].to_dict()                          # every step of a drawn window
    per_stratum = items.drop_duplicates("window_id")["stratum"].value_counts()
    assert per_stratum["a"] == per_stratum["b"] and len(items) >= 15
    k = per_stratum["a"]
    assert k == 1 or len(draw_items(frame, WINDOWS, min_steps=1, seed=1)) < len(items)
    # A window's chance to be drawn is its run's inclusion probability times the share of the stratum drawn here.
    assert items.groupby("stratum")["inclusion_prob"].unique().str[0].round(9).to_dict() == \
        {"a": round(0.5 * k / 4, 9), "b": round(0.1 * k / 4, 9)}


def test_draw_stops_at_the_smallest_number_of_windows_that_is_enough() -> None:
    frame = step_frame({"r1": run_labels()})
    one_round = draw_items(frame, WINDOWS, min_steps=1, seed=1)
    assert one_round["window_id"].nunique() == 2
    assert draw_items(frame, WINDOWS, min_steps=len(one_round) + 1, seed=1)["window_id"].nunique() == 4
    assert len(draw_items(frame, WINDOWS, min_steps=36, seed=1)) == 36                # every step there is


def test_draw_takes_all_of_a_short_stratum() -> None:
    frame = step_frame({"r1": run_labels()})
    windows = WINDOWS.assign(stratum=["a"] + ["b"] * 7)
    items = draw_items(frame, windows, min_steps=30, seed=2)
    assert items.loc[items["stratum"] == "a", "inclusion_prob"].unique().tolist() == [0.5]   # 1 of 1 drawn


def test_draw_refuses_more_steps_than_there_are() -> None:
    with pytest.raises(ValueError, match="only 36"):
        draw_items(step_frame({"r1": run_labels()}), WINDOWS, min_steps=37, seed=1)


def test_draw_is_seeded_and_numbers_the_items_window_by_window() -> None:
    frame = step_frame({"r1": run_labels()})
    items = draw_items(frame, WINDOWS, min_steps=20, seed=3)
    assert items.equals(draw_items(frame, WINDOWS, min_steps=20, seed=3))
    assert items["item_id"].tolist() == [f"H{i:03d}" for i in range(1, len(items) + 1)]
    for _, part in items.groupby("window_id"):
        assert part.index.tolist() == list(range(part.index[0], part.index[0] + len(part)))
        assert part["t"].is_monotonic_increasing
