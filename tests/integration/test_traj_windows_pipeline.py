"""End-to-end test of the window-labelling stages (prepare, annotate) with a fake Claude client.

The fixture is a small set of clean-stream tables, as nep_data.clean_streams writes them:
- stream 0 (developer d0, python): 5 states, so 4 steps, one of them an AI insertion;
- stream 1 (d1, js_ts): 4 states, 3 steps; the fake model answers it with inconsistent boundaries;
- stream 2 (d2, python): 20 states, 19 steps: a first window of 16 and a second of 3 with 2 context steps.
Every developer is reserved (reserved_share 1.0), and every window is drawn.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nep_eval.provenance import REPO_DIR
from nep_traj_analysis.run_files import read_csv, read_metadata
from nep_traj_analysis.windows import answers_v3
from nep_traj_analysis.windows.config import WindowLabelConfig, load_window_config
from nep_traj_analysis.windows.stages import run_annotate, run_prepare, window_paths
from traj_helpers import FakeClient, fake_window_response, fake_window_response_v3, final

CONFIG = REPO_DIR / "llm-trajectory-analysis" / "configs" / "run_0003.yaml"
CONFIG_V3 = REPO_DIR / "llm-trajectory-analysis" / "configs" / "run_0005.yaml"
STREAMS = [(0, "d0", "python", 5), (1, "d1", "js_ts", 4), (2, "d2", "python", 20)]


def write_clean_streams(folder: Path) -> None:
    """Writes states, steps, streams, developer_clusters and provenance.json for the three streams."""
    folder.mkdir(parents=True)
    states, steps = [], []
    for stream_id, developer, family, n_states in STREAMS:
        for k in range(n_states):
            states.append({"stream_id": stream_id, "pos": k, "kind": "snapshot", "state_key": f"s{stream_id}_{k}",
                           "text": "".join(f"line_{j} = {j}\n" for j in range(k + 1)), "time": 100 * k,
                           "developer": developer, "is_accepted_request_state": False})
            if k:
                steps.append({"stream_id": stream_id, "pos": k, "source_key": f"s{stream_id}_{k - 1}",
                              "target_key": f"s{stream_id}_{k}",
                              "step_label": "AI insertion seen" if (stream_id, k) == (0, 2) else "developer step",
                              "redaction_class": "no tag in changed lines", "flips_tag_to_literal": 0,
                              "flips_literal_to_tag": 0, "flips_tag_kind_change": 0, "changed": True})
    streams = pd.DataFrame([{"stream_id": s, "developer": d, "family": f, "size_band": "< 10k chars",
                             "n_states": n} for s, d, f, n in STREAMS])
    pd.DataFrame(states).to_parquet(folder / "states.parquet")
    pd.DataFrame(steps).to_parquet(folder / "steps.parquet")
    streams.to_parquet(folder / "streams.parquet")
    pd.DataFrame({"developer": pd.Series([], dtype=str), "cluster_id": pd.Series([], dtype=int)}).to_parquet(
        folder / "developer_clusters.parquet")
    (folder / "provenance.json").write_text(json.dumps(
        {"dataset": {"version": "test"}, "git_commit": "test", "timestamp_utc": "test"}), encoding="utf-8")


def make_config(tmp_path: Path, source: Path = CONFIG, run_id: str = "test_windows",
                **sampling: object) -> WindowLabelConfig:
    """A run config (run_0003's by default) with every folder under tmp_path and every developer reserved.

    The clean streams are written once per tmp_path; `sampling` overrides fields of the sampling section.
    """
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw.update(run_id=run_id, clean_streams_dir=str(tmp_path / "clean"), output_root=str(tmp_path / "out"),
               results_root=str(tmp_path / "results"))
    raw["sampling"].update(reserved_share=1.0, **sampling)
    path = tmp_path / f"{run_id}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    if not (tmp_path / "clean").exists():
        write_clean_streams(tmp_path / "clean")
    return load_window_config(path)


def answer(params: dict) -> object:
    """A valid answer with a boundary at T2, except for the 3-step window, whose boundary disagrees with its phases."""
    text = params["messages"][0]["content"]
    n = int(re.match(r"Number of states: \d+ \(S0 to S(\d+)\)", text).group(1))
    response = fake_window_response(n, boundary_at=2)
    if n == 3:
        response["transitions"][1]["boundary"] = "none"
    return final("end_turn", json.dumps(response))


@pytest.fixture()
def prepared(tmp_path: Path) -> WindowLabelConfig:
    config = make_config(tmp_path)
    run_prepare(config)
    return config


def test_prepare_cuts_draws_and_renders(prepared: WindowLabelConfig) -> None:
    paths = window_paths(prepared)
    windows = read_csv(paths.raw_dir / "windows.csv")
    assert windows["window_id"].tolist() == ["w00000_000", "w00001_000", "w00002_000", "w00002_001"]
    assert windows["sampled"].all()
    steps = read_csv(paths.raw_dir / "steps.csv")
    assert steps.groupby("window_id").size().to_dict() == {"w00000_000": 4, "w00001_000": 3, "w00002_000": 16,
                                                         "w00002_001": 5}
    second = steps[steps["window_id"] == "w00002_001"]
    assert second["pos"].tolist() == [15, 16, 17, 18, 19] and second["is_context"].tolist() == [True, True] + [False] * 3
    prompt = (paths.raw_dir / "prompts" / "w00000_000.txt").read_text(encoding="utf-8")
    assert prompt.startswith("Number of states: 5 (S0 to S4).") and "### T2 (S1 -> S2)\nFact: this step applies" in prompt
    assert "100" not in prompt  # no times
    by_stratum = read_csv(paths.results_dir / "windows_by_stratum.csv")
    assert by_stratum.set_index("stratum")["sampled"].to_dict() == {"js_ts | < 10k chars": 1, "python | < 10k chars": 3}
    assert read_csv(paths.raw_dir / "reserved_developers.csv")["developer"].tolist() == ["d0", "d1", "d2"]
    metadata = read_metadata(paths)
    assert metadata["stages"]["prepare"]["n_sampled"] == 4 and metadata["dataset"]["version"] == "test"
    with pytest.raises(FileExistsError):
        run_prepare(prepared)


def test_annotate_writes_labels_keyed_by_step(prepared: WindowLabelConfig) -> None:
    client = FakeClient(answer)
    run_annotate(prepared, client=client)
    assert client.calls == 4
    assert all("<output_schema>" in p["system"] and "format" not in p["output_config"] for p in client.params)
    paths = window_paths(prepared)
    metadata = read_metadata(paths)
    assert metadata["stages"]["annotate"]["status_counts"] == {"ok": 3, "invalid_output": 1}
    labels = read_csv(paths.raw_dir / "labels.csv")
    steps = read_csv(paths.raw_dir / "steps.csv")
    ok_steps = steps[steps["window_id"] != "w00001_000"]
    assert labels[["window_id", "source_key", "target_key"]].values.tolist() == \
        ok_steps[["window_id", "source_key", "target_key"]].values.tolist()
    assert (labels.groupby("window_id")["boundary"].agg(list).map(lambda b: b[1]) == "phase_boundary").all()
    assert labels["is_context"].sum() == 2
    run_annotate(prepared, client=client)  # resume: every window already has a final answer
    assert client.calls == 4


def answer_v3(params: dict) -> object:
    """A valid trajectory_v3 answer: "unclear" at T1 and an intent change at T2."""
    text = params["messages"][0]["content"]
    n = int(re.match(r"This window has \d+ states \(S0 to S(\d+)\)", text).group(1))
    return final("end_turn", json.dumps(fake_window_response_v3(n, change_at=2)))


def test_v3_run_skips_earlier_windows_and_lets_the_api_enforce_the_schema(tmp_path: Path) -> None:
    first = make_config(tmp_path, windows_per_stratum=1)  # draws 1 js_ts window and 1 of the 3 python windows
    run_prepare(first)
    first_windows = read_csv(window_paths(first).raw_dir / "windows.csv")
    drawn_first = set(first_windows.loc[first_windows["sampled"], "window_id"])
    assert len(drawn_first) == 2

    second = make_config(tmp_path, CONFIG_V3, run_id="test_v3", exclude_runs=["test_windows"])
    run_prepare(second)
    paths = window_paths(second)
    windows = read_csv(paths.raw_dir / "windows.csv")
    assert set(windows.loc[windows["excluded"], "window_id"]) == drawn_first
    assert set(windows.loc[windows["sampled"], "window_id"]) == set(windows["window_id"]) - drawn_first
    assert read_metadata(paths)["stages"]["prepare"]["n_excluded"] == 2

    client = FakeClient(answer_v3)
    run_annotate(second, client=client)
    assert client.calls == 2
    assert all(p["output_config"]["format"]["type"] == "json_schema" and "<output_schema>" not in p["system"]
               for p in client.params)
    labels = read_csv(paths.raw_dir / "labels.csv")
    assert list(labels.columns) == answers_v3.LABEL_COLUMNS
    assert labels.groupby("window_id")["cut"].agg(list).map(lambda c: c[:2] == ["unclear", "yes"]).all()
    assert not (paths.raw_dir / "phases.csv").exists()


def test_excluding_a_run_that_does_not_exist_fails(tmp_path: Path) -> None:
    config = make_config(tmp_path, CONFIG_V3, run_id="test_v3", exclude_runs=["no_such_run"])
    with pytest.raises(FileNotFoundError):
        run_prepare(config)
