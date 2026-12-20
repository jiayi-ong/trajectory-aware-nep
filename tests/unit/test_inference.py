"""Tests for the run folder steps, the worker loop, sessions, chunked files and progress.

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
import io
import json
import multiprocessing
from datetime import datetime, timezone
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from tqdm import tqdm

from nep_eval.anchors import ScheduledItem, build_schedule
from nep_eval.config import DecodingConfig, InferenceConfig, ModelConfig
from nep_eval.generators.dummy import DummyExpectedError
from nep_eval.inference.environment import describe_environment
from nep_eval.inference.inputs import check_config, load_selected
from nep_eval.inference.progress import progress_counts, progress_line, wait_for_workers
from nep_eval.inference.run_dir import create_run_dir, fingerprint_for, load_run, start_session, verify_run_dir
from nep_eval.inference.session import RunLockedError, write_lock
from nep_eval.inference.work import WorkItem, remaining_work, shard
from nep_eval.inference.worker import (
    RECORD_KEYS, longest_first, make_context, next_attempt, process_batch, run_worker, split_attempts, start_generator,
)
from nep_eval.store import IntegrityError, read_jsonl, read_observations

DATA = Path(__file__).parent / "data"
ALL_KEYS = {("t1:0", 0), ("t1:0", 1), ("t1:1", 0), ("t1:1", 1), ("t2:0", 0), ("t2:0", 1)}
EXPECTED_OUTPUTS = {
    ("t1:0", 0): "a = 1\nb = 2\n\n```",
    ("t1:1", 0): "a = 1\nb = 3\n\n```",
    ("t1:1", 1): "a = 1\nb = 4\n\n```",
}


def make_config(tmp_path: Path, **overrides: object) -> InferenceConfig:
    """Builds a dummy-backend config. The run folder is now passed separately, so tmp_path is unused."""
    model = ModelConfig(
        backend="dummy", model_id="dummy", revision="test", tokenizer_id="dummy",
        tokenizer_revision="test", precision="float32", quantization="none",
        dummy_outputs_path=str(DATA / "infer_dummy.jsonl"),
    )
    config = InferenceConfig(
        condition_id="c1",
        dataset_path=str(DATA / "infer_trajs.jsonl"),
        manifest_path=str(DATA / "infer_manifest.yaml"),
        split="test", split_policy="developer_disjoint",
        prompt="basic_diffs_v1",
        context_cap=2, max_input_tokens=600, max_new_tokens=64, num_candidates=2,
        batch_size=3, devices=["cpu"], max_attempts=2,
        expected_exceptions=["nep_eval.generators.dummy.DummyExpectedError"],
        generation_seed=0, model=model, decoding=DecodingConfig(strategy="greedy"),
        chunk_records=200, lock_timeout_min=30.0,
    )
    return dataclasses.replace(config, **overrides)  # type: ignore[arg-type]


def schedule_of(cfg: InferenceConfig) -> list[ScheduledItem]:
    """Builds the schedule of a config, as the notebook's schedule step does."""
    return build_schedule(load_selected(cfg), cfg.context_cap, cfg.num_candidates)


def open_session(
    cfg: InferenceConfig, run_dir: Path, run_id: str, session_id: str
) -> tuple[list[ScheduledItem], list[WorkItem]]:
    """Runs the run folder steps and starts a session. Returns the schedule and the remaining work."""
    check_config(cfg)  # refuses an invalid config before the run folder is created
    schedule = schedule_of(cfg)
    fingerprint, inputs = fingerprint_for(cfg, schedule)
    if run_dir.exists():
        verify_run_dir(run_dir, fingerprint, inputs, schedule)
    else:
        create_run_dir(run_dir, run_id, cfg, fingerprint, inputs, schedule, {"operator": "test"})
    records, truncated_files = read_observations(run_dir / "observations")
    work = remaining_work(schedule, records, cfg.max_attempts)
    start_session(run_dir, session_id, cfg, len(work), truncated_files, describe_environment())
    return schedule, work


def run_serial(cfg: InferenceConfig, run_dir: Path, run_id: str, session_id: str) -> None:
    """Creates or resumes a run and generates its remaining work with one in-process worker."""
    _, work = open_session(cfg, run_dir, run_id, session_id)
    if work:  # as before: do not load a model when nothing is left
        run_worker(cfg, run_id, run_dir, work, session_id, worker_id=0, device="cpu")


def start_workers(
    cfg: InferenceConfig, run_dir: Path, run_id: str, session_id: str, work: list[WorkItem]
) -> list[BaseProcess]:
    """Starts one spawned run_worker process per device, each with a round-robin shard."""
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=run_worker, args=(cfg, run_id, run_dir, items, session_id, w, device))
        for w, (device, items) in enumerate(zip(cfg.devices, shard(work, len(cfg.devices))))
    ]
    for process in processes:
        process.start()
    return processes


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
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path), run_dir, "r1", "S1")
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
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert set(metadata) == {"run_id", "fingerprint", "inputs", "operator"}
    assert metadata["run_id"] == "r1"
    schedule, _ = read_jsonl(run_dir / "schedule.jsonl")
    assert len(schedule) == 6
    [session], _ = read_jsonl(run_dir / "sessions.jsonl")
    assert {"session_id", "started_utc", "host", "n_items", "truncated_files", "environment",
            "git_commit"} <= set(session)
    runtime_fields = ["batch_size", "devices", "max_attempts", "expected_exceptions", "progress_interval_s",
                      "chunk_records", "lock_timeout_min"]
    assert {k: session[k] for k in runtime_fields} == {k: getattr(make_config(tmp_path), k) for k in runtime_fields}
    assert (session["session_id"], session["n_items"]) == ("S1", 6)
    assert sorted(p.name for p in (run_dir / "observations").iterdir()) == ["S1-w00-c0000.jsonl"]
    worker = json.loads((run_dir / "workers" / "S1-w00.json").read_text(encoding="utf-8"))
    assert {"device", "load_s", "warm_up_s"} <= set(worker)
    assert (run_dir / "logs" / "S1-w00.log").exists()


def test_fingerprint_mismatch_raises(tmp_path: Path) -> None:
    """Changing context_cap on rerun is refused."""
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path), run_dir, "r1", "S1")
    with pytest.raises(IntegrityError, match="fingerprint mismatch"):
        run_serial(make_config(tmp_path, context_cap=3), run_dir, "r1", "S2")


def test_resume_rules(tmp_path: Path) -> None:
    """Runtime fields may change on resume; a changed quantization or condition_id is refused and named."""
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "r1"
    run_serial(cfg, run_dir, "r1", "S1")
    changed_runtime = dataclasses.replace(cfg, batch_size=1, devices=["cpu", "cpu"], max_attempts=3,
                                          expected_exceptions=[], progress_interval_s=1.0,
                                          chunk_records=5, lock_timeout_min=1.0)
    fp, inputs = fingerprint_for(changed_runtime, schedule_of(changed_runtime))
    verify_run_dir(run_dir, fp, inputs, schedule_of(changed_runtime))  # no error
    q = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, quantization="8bit"))
    with pytest.raises(IntegrityError, match="model"):
        verify_run_dir(run_dir, *fingerprint_for(q, schedule_of(q)), schedule_of(q))
    c = dataclasses.replace(cfg, condition_id="c2")
    with pytest.raises(IntegrityError, match="condition_id"):
        verify_run_dir(run_dir, *fingerprint_for(c, schedule_of(c)), schedule_of(c))


def test_create_refuses_existing_dir(tmp_path: Path) -> None:
    """create_run_dir never overwrites: an existing run folder raises and is left as it was."""
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "r1"
    run_serial(cfg, run_dir, "r1", "S1")
    before = (run_dir / "run_metadata.json").read_bytes()
    schedule = schedule_of(cfg)
    fp, inputs = fingerprint_for(cfg, schedule)
    with pytest.raises(FileExistsError, match="r1"):
        create_run_dir(run_dir, "r1", cfg, fp, inputs, schedule, {"operator": "other"})
    assert (run_dir / "run_metadata.json").read_bytes() == before


def test_load_run_returns_saved_run(tmp_path: Path) -> None:
    """load_run gives back the saved config, the run metadata and the schedule."""
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "r1"
    run_serial(cfg, run_dir, "r1", "S1")
    loaded, metadata, schedule = load_run(run_dir)
    assert loaded == cfg
    assert schedule == schedule_of(cfg)
    assert (metadata["run_id"], metadata["operator"]) == ("r1", "test")
    assert metadata["fingerprint"] == fingerprint_for(cfg, schedule)[0]


def test_resume_with_changed_batch_size(tmp_path: Path) -> None:
    """Deleted completed records are regenerated once, with a new batch size, in a new session."""
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path), run_dir, "r1", "S1")
    obs_path = run_dir / "observations" / "S1-w00-c0000.jsonl"
    lines = obs_path.read_text(encoding="utf-8").splitlines(keepends=True)
    completed_lines = [line for line in lines if json.loads(line)["status"] == "completed"]
    to_delete = completed_lines[::2]  # 2 of the 3 completed lines
    obs_path.write_text("".join(line for line in lines if line not in to_delete), encoding="utf-8")

    run_serial(make_config(tmp_path, batch_size=2), run_dir, "r1", "S2")
    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS
    sessions, _ = read_jsonl(run_dir / "sessions.jsonl")
    assert [s["session_id"] for s in sessions] == ["S1", "S2"]
    assert sessions[1]["batch_size"] == 2
    assert sessions[1]["n_items"] == 2


def test_rerun_finished_run_is_noop(tmp_path: Path) -> None:
    """A finished run gains a session with no work and no new observations."""
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path), run_dir, "r1", "S1")
    before = len(records_of(run_dir))
    run_serial(make_config(tmp_path), run_dir, "r1", "S2")
    assert len(records_of(run_dir)) == before
    sessions, _ = read_jsonl(run_dir / "sessions.jsonl")
    assert len(sessions) == 2
    assert sessions[1]["n_items"] == 0


def test_truncated_tail_then_resume(tmp_path: Path) -> None:
    """A truncated tail is reported and ignored; finished work is not regenerated."""
    config = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "r1"
    _, work = open_session(config, run_dir, "r1", "S1")
    first = work[0]
    assert first == ("t1:0", 0, 0)
    run_worker(config, "r1", run_dir, [first], "S1", 0, "cpu")
    with (run_dir / "observations" / "S1-w00-c0000.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"exa')

    run_serial(config, run_dir, "r1", "S2")
    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS
    sessions, _ = read_jsonl(run_dir / "sessions.jsonl")
    assert sessions[1]["truncated_files"] == ["S1-w00-c0000.jsonl"]
    first_records = [r for r in records_of(run_dir) if (r["example_id"], r["candidate_index"]) == ("t1:0", 0)]
    assert [(r["status"], r["session_id"]) for r in first_records] == [("completed", "S1")]


def test_records_carry_session_id(tmp_path: Path) -> None:
    """Every record has exactly RECORD_KEYS, with the run ID and session ID of the session that wrote it."""
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path), run_dir, "r1", "S1")
    records = records_of(run_dir)
    assert records
    for r in records:
        assert set(r) == set(RECORD_KEYS)
        assert (r["run_id"], r["session_id"], r["worker_id"]) == ("r1", "S1", 0)


def test_chunk_rotation(tmp_path: Path) -> None:
    """With chunk_records=2 and batch_size=1, six records go to three files of two records each."""
    run_dir = tmp_path / "runs" / "r1"
    # max_attempts=1 means no retry pass, so the run writes exactly 6 records.
    run_serial(make_config(tmp_path, chunk_records=2, batch_size=1, max_attempts=1), run_dir, "r1", "S1")
    files = sorted((run_dir / "observations").glob("*.jsonl"))
    assert [p.name for p in files] == ["S1-w00-c0000.jsonl", "S1-w00-c0001.jsonl", "S1-w00-c0002.jsonl"]
    assert [len(read_jsonl(p)[0]) for p in files] == [2, 2, 2]


def test_two_sessions_never_share_files(tmp_path: Path) -> None:
    """A resumed session writes only new files named after itself and leaves the first session's files as they were."""
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "r1"
    _, work = open_session(cfg, run_dir, "r1", "S1")
    run_worker(cfg, "r1", run_dir, work[:1], "S1", 0, "cpu")  # S1 is interrupted after one item

    def session_files() -> dict[str, bytes]:
        """Maps "<folder>/<file>" to the file's bytes, for every per-session file."""
        return {f"{sub}/{p.name}": p.read_bytes()
                for sub in ("observations", "workers", "logs") for p in (run_dir / sub).iterdir()}

    after_s1 = session_files()
    run_serial(cfg, run_dir, "r1", "S2")
    after_s2 = session_files()

    assert after_s1 and all(name.split("/")[1].startswith("S1-") for name in after_s1)
    new = set(after_s2) - set(after_s1)
    assert new and all(name.split("/")[1].startswith("S2-") for name in new)
    assert {name: after_s2[name] for name in after_s1} == after_s1
    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS


def test_out_of_order_workers_match_serial(tmp_path: Path) -> None:
    """Running shard 1 before shard 0 gives the same outputs as a serial run."""
    serial_dir = tmp_path / "serial" / "r1"
    run_serial(make_config(tmp_path), serial_dir, "r1", "S1")

    config = make_config(tmp_path)
    run_dir = tmp_path / "sharded" / "r1"
    _, work = open_session(config, run_dir, "r1", "S1")
    shards = shard(work, 2)
    run_worker(config, "r1", run_dir, shards[1], "S1", 1, "cpu")
    run_worker(config, "r1", run_dir, shards[0], "S1", 0, "cpu")
    assert completed_outputs(run_dir) == completed_outputs(serial_dir) == EXPECTED_OUTPUTS


def test_shard_is_round_robin() -> None:
    """Item i goes to shard i mod n."""
    assert shard([0, 1, 2, 3, 4], 2) == [[0, 2, 4], [1, 3]]


def test_split_attempts_and_next_attempt() -> None:
    """First attempts and retries are split by attempt_index; next_attempt raises it by one."""
    items = [("a", 0, 0), ("b", 1, 1), ("c", 0, 0)]
    assert split_attempts(items) == ([("a", 0, 0), ("c", 0, 0)], [("b", 1, 1)])
    assert next_attempt(("b", 1, 1)) == ("b", 1, 2)


def test_longest_first_orders_by_the_current_file(tmp_path: Path) -> None:
    """Work items are sorted by the length of their anchor's file, and none is lost."""
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "r1"
    _, work = open_session(cfg, run_dir, "r1", "S1")
    ctx = make_context(cfg, "r1", run_dir, "S1", 0, start_generator(cfg, run_dir, "S1", 0, "cpu", len(work)))
    ordered = longest_first(ctx, work)
    lengths = []
    for example_id, candidate_index, _ in ordered:
        item = ctx.scheduled[(example_id, candidate_index)]
        lengths.append(len(ctx.trajectories[item.trajectory_id].content(item.anchor_index)))
    assert lengths == sorted(lengths, reverse=True) and len(set(lengths)) > 1
    assert sorted(ordered) == sorted(work)


def test_process_batch_returns_records_and_saves_nothing(tmp_path: Path) -> None:
    """process_batch returns the records and failed items, logs one line, and writes no observations."""
    cfg = make_config(tmp_path)
    run_dir = tmp_path / "runs" / "r1"
    _, work = open_session(cfg, run_dir, "r1", "S1")
    generator = start_generator(cfg, run_dir, "S1", 0, "cpu", len(work))
    ctx = make_context(cfg, "r1", run_dir, "S1", 0, generator)
    assert ctx.log_path == run_dir / "logs" / "S1-w00.log"
    log_before = ctx.log_path.read_text(encoding="utf-8").splitlines()

    records, failed = process_batch(ctx, work[:3], 0)
    assert failed == work[:3]  # the raise row fails its whole batch
    assert [r["status"] for r in records] == ["failed"] * 3
    assert all(set(r) == set(RECORD_KEYS) and r["batch_duration_s"] is not None for r in records)
    assert list((run_dir / "observations").iterdir()) == []
    assert len(ctx.log_path.read_text(encoding="utf-8").splitlines()) == len(log_before) + 1


def test_two_spawn_workers(tmp_path: Path) -> None:
    """Two spawned cpu workers match the serial outputs; the parent updates the bar, LOCK and progress.log."""
    serial_dir = tmp_path / "serial" / "r1"
    run_serial(make_config(tmp_path), serial_dir, "r1", "S1")

    cfg = make_config(tmp_path, devices=["cpu", "cpu"])
    run_dir = tmp_path / "spawn" / "r1"
    schedule, work = open_session(cfg, run_dir, "r1", "S1")
    processes = start_workers(cfg, run_dir, "r1", "S1", work)
    bar = tqdm(total=len(schedule), file=io.StringIO())
    wait_for_workers(processes, run_dir, "r1", "S1", schedule, cfg.max_attempts, 0.05, bar)

    names = sorted(p.name for p in (run_dir / "observations").glob("*.jsonl"))
    assert names == ["S1-w00-c0000.jsonl", "S1-w01-c0000.jsonl"]
    assert completed_outputs(run_dir) == completed_outputs(serial_dir) == EXPECTED_OUTPUTS
    assert bar.n == 6  # 3 completed + 1 failed + 2 skipped
    assert json.loads((run_dir / "LOCK").read_text(encoding="utf-8"))["session_id"] == "S1"
    logged = (run_dir / "logs" / "progress.log").read_text(encoding="utf-8").splitlines()
    assert logged[-1].startswith("[progress] run=r1 session=S1 ")
    assert logged[-1].endswith(" remaining=0")


def test_wait_for_workers_reports_failed_worker(tmp_path: Path) -> None:
    """A worker that raises is named in a RuntimeError after every worker has exited."""
    # Worker 1's shard holds the raise row, and no exception is expected, so worker 1 crashes.
    cfg = make_config(tmp_path, devices=["cpu", "cpu"], expected_exceptions=[])
    run_dir = tmp_path / "runs" / "r1"
    schedule, work = open_session(cfg, run_dir, "r1", "S1")
    processes = start_workers(cfg, run_dir, "r1", "S1", work)
    bar = tqdm(total=len(schedule), file=io.StringIO())
    with pytest.raises(RuntimeError, match="worker 1") as error:
        wait_for_workers(processes, run_dir, "r1", "S1", schedule, cfg.max_attempts, 0.05, bar)
    assert "worker 0" not in str(error.value)
    assert not any(p.is_alive() for p in processes)


def test_wait_for_workers_stops_when_another_session_took_over(tmp_path: Path) -> None:
    """If LOCK names another session, the parent stops its workers, leaves that LOCK alone and raises."""
    cfg = make_config(tmp_path, devices=["cpu", "cpu"])
    run_dir = tmp_path / "runs" / "r1"
    schedule, work = open_session(cfg, run_dir, "r1", "S1")
    write_lock(run_dir, "S2", datetime.now(timezone.utc))  # S2 found S1's heartbeat stale and took the lock
    processes = start_workers(cfg, run_dir, "r1", "S1", work)
    bar = tqdm(total=len(schedule), file=io.StringIO())
    with pytest.raises(RunLockedError, match="S2"):
        wait_for_workers(processes, run_dir, "r1", "S1", schedule, cfg.max_attempts, 0.05, bar)
    assert not any(p.is_alive() for p in processes)  # stopped, so the two sessions do not generate the same keys
    assert json.loads((run_dir / "LOCK").read_text(encoding="utf-8"))["session_id"] == "S2"


def test_progress_counts(tmp_path: Path) -> None:
    """Counts are per key over the whole run, and remaining depends on max_attempts."""
    cfg = make_config(tmp_path, max_attempts=1)
    run_dir = tmp_path / "runs" / "r1"
    schedule, work = open_session(cfg, run_dir, "r1", "S1")
    assert progress_counts(run_dir, schedule, 1) == {
        "scheduled": 6, "completed": 0, "failed": 0, "skipped": 0, "remaining": 6}

    # With max_attempts=1 the first batch fails once and is not retried.
    run_worker(cfg, "r1", run_dir, work, "S1", 0, "cpu")
    counts = progress_counts(run_dir, schedule, 1)
    assert counts == {"scheduled": 6, "completed": 1, "failed": 3, "skipped": 2, "remaining": 0}
    assert progress_counts(run_dir, schedule, 2)["remaining"] == 3
    assert progress_line("r1", "S1", counts, 12.34) == (
        "[progress] run=r1 session=S1 elapsed=12.3s "
        "scheduled=6 completed=1 failed=3 skipped=2 remaining=0")


def test_sample_requires_batch_size_one(tmp_path: Path) -> None:
    """Sampling with batch_size 3 is refused before anything is written."""
    config = make_config(tmp_path, decoding=DecodingConfig(strategy="sample", temperature=1.0))
    run_dir = tmp_path / "runs" / "r1"
    with pytest.raises(ValueError, match="batch_size"):
        run_serial(config, run_dir, "r1", "S1")
    assert not run_dir.exists()


def test_unexpected_exception_stops_run(tmp_path: Path) -> None:
    """With no expected exceptions configured, the dummy error ends the run."""
    with pytest.raises(DummyExpectedError):
        run_serial(make_config(tmp_path, expected_exceptions=[]), tmp_path / "runs" / "r1", "r1", "S1")


def test_unresolvable_expected_exception_raises(tmp_path: Path) -> None:
    """A dotted path that does not resolve is refused before anything is written."""
    run_dir = tmp_path / "runs" / "r1"
    with pytest.raises(ValueError, match="no.such.Error"):
        run_serial(make_config(tmp_path, expected_exceptions=["no.such.Error"]), run_dir, "r1", "S1")
    assert not run_dir.exists()


def test_future_states_not_in_prompt(tmp_path: Path) -> None:
    """The content of step 2 never appears in prompts for anchors 0 and 1."""
    lines = (DATA / "infer_trajs.jsonl").read_text(encoding="utf-8").splitlines()
    t1 = json.loads(lines[0])
    t1["steps"][2]["files"][0]["content"] = "SENTINEL_FUTURE"
    dataset = tmp_path / "trajs.jsonl"
    dataset.write_text(json.dumps(t1) + "\n" + lines[1] + "\n", encoding="utf-8")
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path, dataset_path=str(dataset)), run_dir, "r1", "S1")

    prompts = [r["prompt_text"] for r in records_of(run_dir)
               if r["example_id"] in ("t1:0", "t1:1") and r["prompt_text"] is not None]
    assert len(prompts) > 0
    assert not any("SENTINEL_FUTURE" in p for p in prompts)


def test_manifest_copied_and_fingerprinted(tmp_path: Path) -> None:
    """The run dir keeps a byte copy of the manifest, and a changed manifest is refused on resume."""
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path), run_dir, "r1", "S1")
    assert (run_dir / "manifest.yaml").read_bytes() == (DATA / "infer_manifest.yaml").read_bytes()
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert "manifest_sha" in metadata["inputs"]

    changed = tmp_path / "manifest.yaml"
    changed.write_bytes((DATA / "infer_manifest.yaml").read_bytes() + b"# edited\n")
    with pytest.raises(IntegrityError, match="manifest_sha"):
        run_serial(make_config(tmp_path, manifest_path=str(changed)), run_dir, "r1", "S2")


def test_worker_json_records_tokenizer_identity(tmp_path: Path) -> None:
    """The worker JSON names the tokenizer that counted prompt tokens."""
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path), run_dir, "r1", "S1")
    worker = json.loads((run_dir / "workers" / "S1-w00.json").read_text(encoding="utf-8"))
    assert worker["tokenizer_identity"] == "dummy-char"


def test_resume_retries_failed_keys_at_batch_size_one(tmp_path: Path) -> None:
    """Keys that failed in session S1 are retried alone in session S2, not in a batch of 3.

    Batches take the longest files first, so (t1:1,1), (t1:0,0), (t1:0,1) share one. With
    max_attempts=1 it fails once and stops. Resumed with max_attempts=2, those three keys
    are retried at batch size 1: (t1:1,1) and (t1:0,0) complete and (t1:0,1) fails again.
    """
    run_dir = tmp_path / "runs" / "r1"
    run_serial(make_config(tmp_path, max_attempts=1), run_dir, "r1", "S1")
    run_serial(make_config(tmp_path, max_attempts=2), run_dir, "r1", "S2")
    resumed = [r for r in records_of(run_dir) if r["session_id"] == "S2"]
    assert sorted((r["example_id"], r["candidate_index"], r["attempt_index"], r["status"]) for r in resumed) == [
        ("t1:0", 0, 1, "completed"), ("t1:0", 1, 1, "failed"), ("t1:1", 1, 1, "completed")]
    assert [r["batch_size"] for r in resumed] == [1, 1, 1]
    assert completed_outputs(run_dir) == EXPECTED_OUTPUTS
    # run_config.yaml keeps max_attempts=1; only the session lines show the change.
    sessions, _ = read_jsonl(run_dir / "sessions.jsonl")
    assert [s["max_attempts"] for s in sessions] == [1, 2]
