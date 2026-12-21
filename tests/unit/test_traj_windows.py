"""Tests for nep_traj_analysis.windows: reserved developers, cutting and drawing windows, rendering and answers."""
import copy

import pandas as pd
import pytest

from nep_traj_analysis.prompts import load_prompt
from nep_traj_analysis.windows.answers import LABEL_COLUMNS, check_answer, flatten_answer
from nep_traj_analysis.windows.build import cut_windows, draw_windows, is_reserved, reserved_developers
from nep_traj_analysis.windows.render import StepView, render_window, step_facts
from traj_helpers import fake_window_response

DEV = StepView("developer step", 0, "no tag in changed lines")


def test_is_reserved_is_stable_and_near_its_share() -> None:
    developers = [f"dev{i}" for i in range(4000)]
    chosen = [d for d in developers if is_reserved(d, 7, 0.1)]
    assert 0.08 < len(chosen) / len(developers) < 0.12
    assert chosen == [d for d in developers if is_reserved(d, 7, 0.1)]
    assert chosen != [d for d in developers if is_reserved(d, 8, 0.1)]  # another seed, another set


def test_reserved_developers_add_whole_clusters() -> None:
    developers = [f"dev{i}" for i in range(200)]
    hashed = [d for d in developers if is_reserved(d, 7, 0.1)]
    outside = [d for d in developers if d not in hashed]
    clusters = pd.DataFrame({"developer": [hashed[0], outside[0], outside[1], outside[2]],
                             "cluster_id": [0, 0, 1, 1]})
    table = reserved_developers(developers, clusters, 7, 0.1)
    assert set(table["developer"]) == set(hashed) | {outside[0]}
    assert table.set_index("developer").loc[outside[0], "reason"] == "cluster"
    assert table["developer"].is_monotonic_increasing


def test_cut_windows_blocks_context_and_minimum() -> None:
    streams = pd.DataFrame({"stream_id": [1, 2, 3], "n_states": [8, 2, 1]})  # 7 steps, 1 step, no step
    windows = cut_windows(streams, window_steps=3, context_steps=2, min_steps=2)
    assert windows[["window_id", "first_pos", "last_pos", "n_context", "n_labelled"]].values.tolist() == [
        ["w00001_000", 0, 3, 0, 3],     # steps 1-3, no context in a stream's first window
        ["w00001_001", 1, 6, 2, 3],     # steps 4-6, with steps 2-3 as context
    ]                                   # step 7 alone and stream 2's single step are below min_steps


def test_draw_windows_is_seeded_and_capped_per_stratum() -> None:
    windows = pd.DataFrame({"window_id": [f"w{i:02d}" for i in range(12)],
                            "stratum": ["a"] * 8 + ["b"] * 4, "eligible": [True] * 11 + [False]})
    first = draw_windows(windows, seed=3, per_stratum=5, per_developer=None)
    again = draw_windows(windows.sample(frac=1, random_state=0), seed=3, per_stratum=5,
                         per_developer=None).sort_values("window_id")
    assert first["sampled"].tolist() == again["sampled"].tolist()  # the row order does not matter
    assert first.groupby("stratum")["sampled"].sum().to_dict() == {"a": 5, "b": 3}
    assert first.loc[first["stratum"] == "a", "inclusion_prob"].eq(5 / 8).all()
    assert pd.isna(first.loc[11, "inclusion_prob"]) and not first.loc[11, "sampled"]


def busy_pool() -> pd.DataFrame:
    """Two strata of 30 windows each: developer d0 has 40 of the 60 windows, and d1 to d10 have 2 each."""
    developers = ["d0"] * 40 + [f"d{i}" for i in range(1, 11) for _ in range(2)]
    return pd.DataFrame({"window_id": [f"w{i:02d}" for i in range(60)], "developer": developers,
                         "stratum": ["a", "b"] * 30, "eligible": True})


def test_draw_windows_limits_the_windows_of_one_developer() -> None:
    drawn = draw_windows(busy_pool(), seed=3, per_stratum=8, per_developer=3)
    sampled = drawn[drawn["sampled"]]
    assert len(sampled) == 16 and sampled["developer"].value_counts().max() <= 3
    again = draw_windows(busy_pool().sample(frac=1, random_state=0), seed=3, per_stratum=8, per_developer=3)
    assert set(again.loc[again["sampled"], "window_id"]) == set(sampled["window_id"])


def test_the_limit_per_developer_keeps_the_weights_unbiased() -> None:
    # With weights 1 / inclusion_prob, the drawn windows must stand for the whole pool: 60 windows, 40 of them d0's.
    totals, busy = [], []
    for seed in range(600):
        drawn = draw_windows(busy_pool(), seed=seed, per_stratum=8, per_developer=3)
        weight = 1 / drawn.loc[drawn["sampled"], "inclusion_prob"]
        totals.append(weight.sum())
        busy.append(weight[drawn.loc[drawn["sampled"], "developer"] == "d0"].sum())
    assert sum(totals) / 600 == pytest.approx(60, rel=0.05)
    assert sum(busy) / 600 == pytest.approx(40, rel=0.08)


def test_step_facts() -> None:
    assert step_facts(2, DEV) == []
    assert "applies an accepted AI completion; S2" in step_facts(2, StepView("AI insertion seen", 0, ""))[0]
    assert "not shown" in step_facts(2, StepView("AI insertion unseen", 0, ""))[0]
    assert "requested at S1" in step_facts(2, StepView("possible AI insertion", 0, ""))[0]
    flips = step_facts(2, StepView("developer step", 2, "flip only"))
    assert len(flips) == 1 and flips[0].startswith("Fact: 2 changed line pair(s)") and "Every changed line" in flips[0]
    assert "Every changed line" not in step_facts(2, StepView("developer step", 1, "flip and real change"))[0]


def test_render_window_shows_first_state_and_diffs_only() -> None:
    spec = load_prompt("trajectory_v2")
    texts = ["a = 1\n", "a = 1\nb = 2\n", "a = 1\nb = 2\n", "a = 1\nb = 3\n"]
    steps = [StepView("AI insertion seen", 0, ""), DEV, StepView("developer step", 1, "flip only")]
    text = render_window(spec, texts, steps)
    assert text.startswith("Number of states: 4 (S0 to S3). Number of steps: 3 (T1 to T3).")
    assert "## First state (S0)\n\n```\na = 1\n\n```" in text
    assert text.count("### T") == 3 and "### T2 (S1 -> S2)\n(no textual change)" in text
    assert "### T1 (S0 -> S1)\nFact: this step applies" in text
    assert "+b = 3" in text and "a = 1\nb = 3\n\n```" not in text  # later states appear only as diffs


def test_check_answer_accepts_consistent_answers() -> None:
    assert check_answer(fake_window_response(4), 4) == []
    assert check_answer(fake_window_response(4, boundary_at=2), 4) == []
    assert check_answer(fake_window_response(4, boundary_at=3, switch=True), 4) == []
    assert check_answer(fake_window_response(1, boundary_at=1), 1) == []  # a change point at T1 is allowed


def test_check_answer_rejects_inconsistent_answers() -> None:
    assert "expected T1 to T4" in check_answer(fake_window_response(3), 4)[0]
    gap = fake_window_response(4, boundary_at=2)
    gap["phases"][1]["start_snapshot"] = "S3"
    assert any("do not cover" in r for r in check_answer(gap, 4))
    missing_boundary = fake_window_response(4, boundary_at=2)
    missing_boundary["transitions"][1]["boundary"] = "none"
    assert check_answer(missing_boundary, 4) == ["boundaries disagree with the phases at T2"]
    wrong_kind = fake_window_response(4, boundary_at=2)
    wrong_kind["transitions"][1]["boundary"] = "context_switch"   # the context does not change
    assert check_answer(wrong_kind, 4) == ["boundaries disagree with the phases at T2"]
    stray = fake_window_response(4)
    stray["transitions"][2]["boundary"] = "phase_boundary"         # no phase starts at S3
    assert check_answer(stray, 4) == ["boundaries disagree with the phases at T3"]
    undefined = fake_window_response(4, boundary_at=2, switch=True)
    undefined["contexts"] = undefined["contexts"][:1]
    assert any("not defined" in r for r in check_answer(undefined, 4))


def test_flatten_answer_keys_each_step_and_marks_context_returns() -> None:
    answer = fake_window_response(4, boundary_at=2, switch=True)
    # A third phase returns to C1 at S4.
    answer["phases"][1]["end_snapshot"] = "S3"
    answer["phases"].append({"phase_id": "P3", "context_id": "C1", "start_snapshot": "S4", "end_snapshot": "S4",
                             "intent_summary": "back"})
    answer["transitions"][3]["boundary"] = "context_switch"
    assert check_answer(answer, 4) == []
    steps = pd.DataFrame({"window_id": "w1", "t": [1, 2, 3, 4], "stream_id": 5, "pos": [3, 4, 5, 6],
                          "source_key": ["a", "b", "c", "d"], "target_key": ["b", "c", "d", "e"],
                          "is_context": [True, False, False, False]})
    tables = flatten_answer(copy.deepcopy(answer), steps, {"run_id": "r", "window_id": "w1", "prompt_sha": "x"})
    labels = tables["labels"]
    assert list(labels.columns) == LABEL_COLUMNS
    assert labels["boundary"].tolist() == ["none", "context_switch", "none", "context_switch"]
    assert labels["phase_id"].tolist() == ["P1", "P2", "P2", "P3"]
    assert labels["context_return"].tolist() == [False, False, False, True]
    assert labels[["source_key", "target_key"]].values.tolist() == [["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"]]
    assert len(tables["phases"]) == 3 and len(tables["contexts"]) == 2


@pytest.mark.parametrize("name", ["trajectory_v2"])
def test_v2_schema_tags_match_the_system_prompt(name: str) -> None:
    spec = load_prompt(name)
    tags = spec.schema["properties"]["transitions"]["items"]["properties"]["tags"]["items"]["enum"]
    for tag in tags:
        assert f"- `{tag}`:" in spec.system
    assert "context_switch" not in tags and "context_return" not in tags  # boundaries and phases carry these
