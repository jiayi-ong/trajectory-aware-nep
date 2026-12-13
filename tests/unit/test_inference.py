"""Tests for inference orchestration, retries, resume and the progress heartbeat.

Fixture facts used below, derived by hand from tests/unit/data:
- Trajectory t1 has 3 states (anchors t1:0, t1:1) and t2 has 2 states (anchor t2:0).
  With num_candidates=2 the schedule has 6 keys.
- The prompts for t1:0 and t1:1 are 331 and 381 characters. The prompt for t2:0 is
  1249 characters, so with max_input_tokens=600 both t2:0 candidates are skipped.
- The dummy raises for (t1:0, 1). With batch_size=3 the first batch is
  (t1:0,0), (t1:0,1), (t1:1,0): all three fail on attempt 0. The retry pass at batch
  size 1 completes (t1:0,0) and (t1:1,0) on attempt 1, and (t1:0,1) fails again.
  The second batch completes (t1:1,1) on attempt 0.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from nep_eval.config import DecodingConfig, InferenceConfig, ModelConfig
from nep_eval.generators.dummy import DummyExpectedError
from nep_eval.inference.main import run_inference
from nep_eval.inference.run_dir import prepare_run
from nep_eval.inference.work import remaining_work, shard
from nep_eval.inference.worker import run_worker
from nep_eval.store import IntegrityError, read_jsonl, read_observations

DATA = Path(__file__).parent / "data"
ALL_KEYS = {("t1:0", 0), ("t1:0", 1), ("t1:1", 0), ("t1:1", 1), ("t2:0", 0), ("t2:0", 1)}
EXPECTED_OUTPUTS = {
    ("t1:0", 0): "a = 1\nb = 2\n\n```",
    ("t1:1", 0): "a = 1\nb = 3\n\n```",
    ("t1:1", 1): "a = 1\nb = 4\n\n```",
}


def make_config(tmp_path: Path, **overrides: object) -> InferenceConfig:
    """Builds a dummy-backend config that writes under tmp_path."""
    model = ModelConfig(
        backend="dummy", model_id="dummy", revision="test", tokenizer_id="dummy",
        tokenizer_revision="test", precision="float32", quantization="none",
        dummy_outputs_path=str(DATA / "infer_dummy.jsonl"),
    )
    config = InferenceConfig(
        run_id="r1", condition_id="c1",
        dataset_path=str(DATA / "infer_trajs.jsonl"),
        manifest_path=str(DATA / "infer_manifest.yaml"),
        split="test", split_policy="developer_disjoint",
        output_root=str(tmp_path / "out"), prompt="basic_diffs_v1",
        context_cap=2, max_input_tokens=600, max_new_tokens=64, num_candidates=2,
        batch_size=3, devices=["cpu"], max_attempts=2,
        expected_exceptions=["nep_eval.generators.dummy.DummyExpectedError"],
        generation_seed=0, model=model, decoding=DecodingConfig(strategy="greedy"),
    )
    return dataclasses.replace(config, **overrides)  # type: ignore[arg-type]


def records_of(run_dir: Path) -> list[dict]:
    """Reads every observation record of a run."""
    records, _ = read_observations(run_dir / "observations")
    return records


def completed_outputs(run_dir: Path) -> dict[tuple[str, int], str]:
    """Maps each completed key to its raw output, checking there is one per key."""
    outputs: dict[tuple[str, int], str] = {}
    for r in records_of(run_dir):
        if r["status"] == "completed":
            key = (r["example_id"], r["candidate_index"])
            assert key not in outputs
            outputs[key] = r["raw_output"]
    return outputs


def test_serial_run_completes_all(tmp_path: Path) -> None:
    """Every key ends in exactly one terminal state; the raise row has 2 failed records."""
    run_dir = run_inference(make_config(tmp_path))
    records = records_of(run_dir)
    by_key: dict[tuple[str, int], list[dict]] = {}
    for r in records:
        by_key.setdefault((r["example_id"], r["candidate_index"]), []).append(r)
    assert set(by_key) == ALL_KEYS

    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS
    raise_records = by_key[("t1:0", 1)]
    assert [r["status"] for r in raise_records] == ["failed", "failed"]
    assert [r["attempt_index"] for r in raise_records] == [0, 1]
    assert raise_records[0]["error"]["type"] == "DummyExpectedError"
    assert raise_records[0]["error"]["stage"] == "generate"
    # A batch-mate of the raise row fails once, then completes alone on attempt 1.
    assert [(r["status"], r["attempt_index"], r["batch_size"]) for r in by_key[("t1:0", 0)]] == [
        ("failed", 0, 3), ("completed", 1, 1)]
    for key in [("t2:0", 0), ("t2:0", 1)]:
        [skip] = by_key[key]
        assert skip["status"] == "skipped"
        assert skip["skip_reason"] == "context_overflow"
        assert skip["raw_output"] is None

    assert (run_dir / "run_config.yaml").exists()
    assert set(json.loads((run_dir / "fingerprint.json").read_text(encoding="utf-8"))) == {
        "fingerprint", "inputs"}
    schedule, _ = read_jsonl(run_dir / "schedule.jsonl")
    assert len(schedule) == 6
    worker = json.loads((run_dir / "workers" / "seg000-w00.json").read_text(encoding="utf-8"))
    assert {"device", "load_s", "warm_up_s"} <= set(worker)
    assert (run_dir / "logs" / "seg000-w00.log").exists()


def test_fingerprint_mismatch_raises(tmp_path: Path) -> None:
    """Changing context_cap on rerun is refused."""
    run_inference(make_config(tmp_path))
    with pytest.raises(IntegrityError, match="fingerprint mismatch"):
        run_inference(make_config(tmp_path, context_cap=3))


def test_resume_with_changed_batch_size(tmp_path: Path) -> None:
    """Deleted completed records are regenerated once, with a new batch size."""
    run_dir = run_inference(make_config(tmp_path))
    obs_path = run_dir / "observations" / "seg000-w00.jsonl"
    lines = obs_path.read_text(encoding="utf-8").splitlines(keepends=True)
    completed_lines = [line for line in lines if json.loads(line)["status"] == "completed"]
    to_delete = completed_lines[::2]  # 2 of the 3 completed lines
    obs_path.write_text("".join(line for line in lines if line not in to_delete), encoding="utf-8")

    run_inference(make_config(tmp_path, batch_size=2))
    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS
    segments, _ = read_jsonl(run_dir / "segments.jsonl")
    assert len(segments) == 2
    assert segments[1]["batch_size"] == 2
    assert segments[1]["n_items"] == 2


def test_rerun_finished_run_is_noop(tmp_path: Path) -> None:
    """A finished run gains a segment with no work and no new observations."""
    run_dir = run_inference(make_config(tmp_path))
    before = len(records_of(run_dir))
    run_inference(make_config(tmp_path))
    assert len(records_of(run_dir)) == before
    segments, _ = read_jsonl(run_dir / "segments.jsonl")
    assert len(segments) == 2
    assert segments[1]["n_items"] == 0


def test_truncated_tail_then_resume(tmp_path: Path) -> None:
    """A truncated tail is reported and ignored; finished work is not regenerated."""
    config = make_config(tmp_path)
    run_dir, schedule, segment_id = prepare_run(config)
    first = remaining_work(schedule, [], config.max_attempts)[0]
    assert first == ("t1:0", 0, 0)
    run_worker(config, run_dir, [first], segment_id, 0, "cpu")
    with (run_dir / "observations" / "seg000-w00.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"exa')

    run_inference(config)
    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS
    segments, _ = read_jsonl(run_dir / "segments.jsonl")
    assert segments[1]["truncated_files"] == ["seg000-w00.jsonl"]
    first_records = [r for r in records_of(run_dir) if (r["example_id"], r["candidate_index"]) == ("t1:0", 0)]
    assert [(r["status"], r["segment_id"]) for r in first_records] == [("completed", 0)]


def test_out_of_order_workers_match_serial(tmp_path: Path) -> None:
    """Running shard 1 before shard 0 gives the same outputs as a serial run."""
    serial_dir = run_inference(make_config(tmp_path / "serial"))

    config = make_config(tmp_path / "sharded")
    run_dir, schedule, segment_id = prepare_run(config)
    shards = shard(remaining_work(schedule, [], config.max_attempts), 2)
    run_worker(config, run_dir, shards[1], segment_id, 1, "cpu")
    run_worker(config, run_dir, shards[0], segment_id, 0, "cpu")
    assert completed_outputs(run_dir) == completed_outputs(serial_dir) == EXPECTED_OUTPUTS


def test_shard_is_round_robin() -> None:
    """Item i goes to shard i mod n."""
    assert shard([0, 1, 2, 3, 4], 2) == [[0, 2, 4], [1, 3]]


def test_two_spawn_workers(tmp_path: Path) -> None:
    """Two spawned cpu workers write two files and match the serial outputs."""
    serial_dir = run_inference(make_config(tmp_path / "serial"))
    run_dir = run_inference(make_config(tmp_path / "spawn", devices=["cpu", "cpu"]))
    names = sorted(p.name for p in (run_dir / "observations").glob("*.jsonl"))
    assert names == ["seg000-w00.jsonl", "seg000-w01.jsonl"]
    assert completed_outputs(run_dir) == completed_outputs(serial_dir) == EXPECTED_OUTPUTS


def test_sample_requires_batch_size_one(tmp_path: Path) -> None:
    """Sampling with batch_size 3 is refused before any work."""
    config = make_config(tmp_path, decoding=DecodingConfig(strategy="sample", temperature=1.0))
    with pytest.raises(ValueError, match="batch_size"):
        run_inference(config)


def test_progress_heartbeat_prints(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Heartbeat lines are printed during the run and copied to progress.log."""
    rows = [json.loads(line) for line in (DATA / "infer_dummy.jsonl").read_text(encoding="utf-8").splitlines()]
    slow_path = tmp_path / "slow_dummy.jsonl"
    slow_path.write_text("".join(json.dumps({**row, "delay_s": 0.3}) + "\n" for row in rows), encoding="utf-8")
    base = make_config(tmp_path)
    config = make_config(tmp_path, progress_interval_s=0.05,
                         model=dataclasses.replace(base.model, dummy_outputs_path=str(slow_path)))
    run_dir = run_inference(config)

    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[progress]")]
    assert len(printed) >= 2
    assert " remaining=0 " in printed[-1]
    assert printed[-1].startswith("[progress] run=r1 seg=0 ")
    assert " scheduled=6 completed=3 failed=1 skipped=2 " in printed[-1]
    logged = (run_dir / "logs" / "progress.log").read_text(encoding="utf-8").splitlines()
    assert [line for line in logged if line.startswith("[progress]")] == printed


def test_unexpected_exception_stops_run(tmp_path: Path) -> None:
    """With no expected exceptions configured, the dummy error ends the run."""
    with pytest.raises(DummyExpectedError):
        run_inference(make_config(tmp_path, expected_exceptions=[]))


def test_unresolvable_expected_exception_raises(tmp_path: Path) -> None:
    """A dotted path that does not resolve is refused before any work."""
    with pytest.raises(ValueError, match="no.such.Error"):
        run_inference(make_config(tmp_path, expected_exceptions=["no.such.Error"]))
    assert not (tmp_path / "out").exists()


def test_future_states_not_in_prompt(tmp_path: Path) -> None:
    """The content of step 2 never appears in prompts for anchors 0 and 1."""
    lines = (DATA / "infer_trajs.jsonl").read_text(encoding="utf-8").splitlines()
    t1 = json.loads(lines[0])
    t1["steps"][2]["files"][0]["content"] = "SENTINEL_FUTURE"
    dataset = tmp_path / "trajs.jsonl"
    dataset.write_text(json.dumps(t1) + "\n" + lines[1] + "\n", encoding="utf-8")
    run_dir = run_inference(make_config(tmp_path, dataset_path=str(dataset)))

    prompts = [r["prompt_text"] for r in records_of(run_dir)
               if r["example_id"] in ("t1:0", "t1:1") and r["prompt_text"] is not None]
    assert len(prompts) > 0
    assert not any("SENTINEL_FUTURE" in p for p in prompts)


def test_manifest_copied_and_fingerprinted(tmp_path: Path) -> None:
    """The run dir keeps a byte copy of the manifest, and a changed manifest is refused on resume."""
    run_dir = run_inference(make_config(tmp_path))
    assert (run_dir / "manifest.yaml").read_bytes() == (DATA / "infer_manifest.yaml").read_bytes()
    fingerprint = json.loads((run_dir / "fingerprint.json").read_text(encoding="utf-8"))
    assert "manifest_sha" in fingerprint["inputs"]

    changed = tmp_path / "manifest.yaml"
    changed.write_bytes((DATA / "infer_manifest.yaml").read_bytes() + b"# edited\n")
    with pytest.raises(IntegrityError, match="manifest_sha"):
        run_inference(make_config(tmp_path, manifest_path=str(changed)))


def test_worker_json_records_tokenizer_identity(tmp_path: Path) -> None:
    """The worker JSON names the tokenizer that counted prompt tokens."""
    run_dir = run_inference(make_config(tmp_path))
    worker = json.loads((run_dir / "workers" / "seg000-w00.json").read_text(encoding="utf-8"))
    assert worker["tokenizer_identity"] == "dummy-char"


def test_resume_retries_failed_keys_at_batch_size_one(tmp_path: Path) -> None:
    """Keys that failed in segment 0 are retried alone in segment 1, not in a batch of 3.

    With max_attempts=1, the first batch (t1:0,0), (t1:0,1), (t1:1,0) fails once and
    stops. Resumed with max_attempts=2, those three keys are retried at batch size 1:
    (t1:0,0) and (t1:1,0) complete and (t1:0,1) fails again.
    """
    run_dir = run_inference(make_config(tmp_path, max_attempts=1))
    run_inference(make_config(tmp_path, max_attempts=2))
    resumed = [r for r in records_of(run_dir) if r["segment_id"] == 1]
    assert sorted((r["example_id"], r["candidate_index"], r["attempt_index"], r["status"]) for r in resumed) == [
        ("t1:0", 0, 1, "completed"), ("t1:0", 1, 1, "failed"), ("t1:1", 0, 1, "completed")]
    assert [r["batch_size"] for r in resumed] == [1, 1, 1]
    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS
