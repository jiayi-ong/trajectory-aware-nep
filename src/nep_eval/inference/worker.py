"""One inference worker: per-batch processing, retries at batch size 1, and the worker loop (spec 7.2, 7.5, design 4.4).

The single-device loop is written out in the inference notebook. run_worker
runs the same loop in a spawned process, one per device. Both call
process_batch, which renders, generates and builds the records of one batch
but saves nothing: the caller appends the records to the current chunk file.
"""

import dataclasses
import hashlib
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from nep_eval.anchors import ScheduledItem, build_schedule, visible_steps
from nep_eval.config import InferenceConfig
from nep_eval.data import Trajectory
from nep_eval.generators import build_generator
from nep_eval.generators.base import GenerationRequest, Generator
from nep_eval.inference.inputs import check_config, load_selected
from nep_eval.inference.progress import append_line
from nep_eval.inference.session import chunk_index, observation_path
from nep_eval.inference.work import Key, WorkItem
from nep_eval.prompts import ContextOverflow, PromptTemplate, get_prompt
from nep_eval.provenance import cpu_rss_bytes
from nep_eval.store import append_records

# Every observation record has exactly these keys, so records of all statuses
# can be loaded into one table. Fields that do not apply are None.
RECORD_KEYS = (
    "run_id", "condition_id", "session_id", "worker_id", "batch_id",
    "example_id", "candidate_index", "attempt_index", "status",
    "prompt_name", "prompt_version", "prompt_text", "fence", "context_length_used", "dropped_diffs",
    "raw_output", "prompt_token_count", "generated_token_ids", "generated_token_count",
    "stop_reason", "hit_max_new_tokens",
    "batch_size", "batch_latency_s", "batch_duration_s", "peak_memory", "cpu_rss_bytes",
    "error", "skip_reason",
)


@dataclass(frozen=True)
class WorkerContext:
    """Everything process_batch needs, built once per worker by make_context."""

    config: InferenceConfig
    run_id: str
    run_dir: Path
    session_id: str
    worker_id: int
    scheduled: dict[Key, ScheduledItem]  # the schedule, keyed by (example_id, candidate_index)
    trajectories: dict[str, Trajectory]  # the selected trajectories, keyed by trajectory_id
    prompt: PromptTemplate
    generator: Generator
    expected: tuple[type[BaseException], ...]  # exceptions that fail a batch's items instead of the run
    log_path: Path  # logs/<session_id>-w<worker:02d>.log


def _sample_seed(generation_seed: int, example_id: str, candidate_index: int, attempt_index: int) -> int:
    """Derives a per-request seed, so sampled output does not depend on order or resume (spec 7.4)."""
    text = f"{generation_seed}:{example_id}:{candidate_index}:{attempt_index}"
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 2**31


def _file_stem(session_id: str, worker_id: int) -> str:
    """Returns the per session and worker file stem, e.g. 20261214T093000-a1b2-w00."""
    return f"{session_id}-w{worker_id:02d}"


def start_generator(
    config: InferenceConfig, run_dir: Path, session_id: str, worker_id: int, device: str, n_items: int,
) -> Generator:
    """Loads and warms up the generator, then writes the worker file and the first log line.

    The worker file is workers/<session_id>-w<worker:02d>.json. It holds the
    device details, the tokenizer identity and the load and warm-up times.

    Args:
        config: The inference config.
        run_dir: The run folder.
        session_id: This session's ID.
        worker_id: This worker's index.
        device: "cpu" or "cuda:<i>".
        n_items: The number of work items this worker was given.

    Returns:
        The ready generator.
    """
    name = _file_stem(session_id, worker_id)
    t = time.perf_counter()
    generator = build_generator(config.model, device)
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    generator.warm_up()
    warm_up_s = time.perf_counter() - t
    worker_info = {**generator.device_info(), "tokenizer_identity": generator.tokenizer_identity,
                   "load_s": load_s, "warm_up_s": warm_up_s}
    (run_dir / "workers" / f"{name}.json").write_text(
        json.dumps(worker_info, ensure_ascii=False, indent=2), encoding="utf-8")
    append_line(run_dir / "logs" / f"{name}.log",
                f"worker {worker_id} on {device}: {n_items} items, load_s={load_s:.3f}")
    return generator


def make_context(
    config: InferenceConfig, run_id: str, run_dir: Path, session_id: str, worker_id: int, generator: Generator,
) -> WorkerContext:
    """Builds the WorkerContext: loads the data, rebuilds the schedule and resolves the expected exceptions.

    Everything is rebuilt from the config, so that a spawned process can build
    its own context. The run folder steps already checked that the config
    gives the saved schedule.

    Args:
        config: The inference config.
        run_id: The run ID, written into every record.
        run_dir: The run folder.
        session_id: This session's ID, written into every record.
        worker_id: This worker's index, written into every record.
        generator: The generator from start_generator.

    Returns:
        The worker context.

    Raises:
        ValueError: On an invalid config.
    """
    expected = check_config(config)
    trajectories = {t.trajectory_id: t for t in load_selected(config)}
    scheduled = {(s.example_id, s.candidate_index): s
                 for s in build_schedule(list(trajectories.values()), config.context_cap, config.num_candidates)}
    return WorkerContext(
        config=config, run_id=run_id, run_dir=run_dir, session_id=session_id, worker_id=worker_id,
        scheduled=scheduled, trajectories=trajectories, prompt=get_prompt(config.prompt),
        generator=generator, expected=expected,
        log_path=run_dir / "logs" / f"{_file_stem(session_id, worker_id)}.log",
    )


def _render_batch(
    batch: list[WorkItem],
    scheduled: dict[tuple[str, int], ScheduledItem],
    trajectories: dict[str, Trajectory],
    prompt: PromptTemplate,
    generator: Generator,
    config: InferenceConfig,
    base: dict,
) -> tuple[list[GenerationRequest], list[dict], list[dict]]:
    """Renders the prompt of every item in one batch.

    Args:
        batch: The work items of the batch.
        scheduled: The schedule, keyed by (example_id, candidate_index).
        trajectories: The selected trajectories, keyed by trajectory_id.
        prompt: The prompt to render.
        generator: The generator, used to count tokens.
        config: The inference config.
        base: The record fields shared by every record of the batch.

    Returns:
        (requests, prompt_fields, skipped). requests and prompt_fields hold one
        entry per rendered item, in the same order. skipped holds a finished
        "skipped" record for each item whose prompt did not fit.
    """
    skipped: list[dict] = []
    requests: list[GenerationRequest] = []
    prompt_fields: list[dict] = []
    for example_id, candidate_index, attempt_index in batch:
        item = scheduled[(example_id, candidate_index)]
        # Only steps up to the anchor are passed to rendering, so the target cannot leak (spec 7.1).
        visible = visible_steps(trajectories[item.trajectory_id], item.anchor_index, config.context_cap)
        identity = {"example_id": example_id, "candidate_index": candidate_index,
                    "attempt_index": attempt_index}
        try:
            rendered = prompt.render(visible, item.language, config.max_input_tokens,
                                     generator.count_tokens)
        except ContextOverflow:
            skipped.append({**base, **identity, "status": "skipped", "skip_reason": "context_overflow"})
            continue
        seed = (_sample_seed(config.generation_seed, example_id, candidate_index, attempt_index)
                if config.decoding.strategy == "sample" else None)
        requests.append(GenerationRequest(
            example_id=example_id, candidate_index=candidate_index, attempt_index=attempt_index,
            prompt_text=rendered.text, stop_string="\n" + rendered.fence,
            max_new_tokens=config.max_new_tokens, seed=seed, decoding=config.decoding))
        prompt_fields.append({**identity, "prompt_text": rendered.text, "fence": rendered.fence,
                              "context_length_used": rendered.context_length_used,
                              "dropped_diffs": rendered.dropped_diffs})
    return requests, prompt_fields, skipped


def _generate_batch(
    generator: Generator,
    requests: list[GenerationRequest],
    prompt_fields: list[dict],
    base: dict,
    expected: tuple[type[BaseException], ...],
    log_path: Path,
    batch_id: int,
) -> tuple[list[dict], list[WorkItem]]:
    """Runs one generate call and builds a completed or failed record per request.

    Args:
        generator: The generator.
        requests: The rendered requests (not empty).
        prompt_fields: The prompt fields of each request, in the same order.
        base: The record fields shared by every record of the batch.
        expected: Exception classes that fail the batch's items instead of the run.
        log_path: This worker's log file.
        batch_id: The batch index, for the log.

    Returns:
        (records, failed): one record per request, and the work items that failed.

    Raises:
        Exception: Any exception not in expected is logged and re-raised.
    """
    records: list[dict] = []
    failed: list[WorkItem] = []
    batch_fields = {"batch_size": len(requests)}
    try:
        generator.reset_peak_memory()
        generator.synchronize()
        t0 = time.perf_counter()
        results = generator.generate(requests)
        generator.synchronize()
        t1 = time.perf_counter()
    except expected as error:
        error_info = {"type": type(error).__name__, "message": str(error),
                      "stage": "generate", "traceback": traceback.format_exc()}
        batch_fields.update(peak_memory=generator.peak_memory(), cpu_rss_bytes=cpu_rss_bytes())
        for fields in prompt_fields:
            records.append({**base, **fields, **batch_fields, "status": "failed", "error": error_info})
            failed.append((fields["example_id"], fields["candidate_index"], fields["attempt_index"]))
    except Exception:
        append_line(log_path, f"batch {batch_id}: unexpected exception\n{traceback.format_exc()}")
        raise
    else:
        returned = [(r.example_id, r.candidate_index) for r in results]
        requested = [(r.example_id, r.candidate_index) for r in requests]
        assert returned == requested, f"generator returned keys {returned}, expected {requested}"
        batch_fields.update(batch_latency_s=t1 - t0, peak_memory=generator.peak_memory(),
                            cpu_rss_bytes=cpu_rss_bytes())
        for fields, result in zip(prompt_fields, results):
            records.append({**base, **fields, **dataclasses.asdict(result), **batch_fields,
                            "status": "completed"})
    return records, failed


def process_batch(ctx: WorkerContext, batch: list[WorkItem], batch_id: int) -> tuple[list[dict], list[WorkItem]]:
    """Renders, generates and builds the records of one batch. Saves nothing.

    Appends one line to the worker log. The caller appends the returned
    records to the current chunk file.

    Args:
        ctx: The worker context.
        batch: The work items of the batch.
        batch_id: The batch index within this worker and session.

    Returns:
        (records, failed): one record per item, each with every RECORD_KEYS
        key and batch_duration_s set; and the work items that failed.

    Raises:
        Exception: Any exception not in ctx.expected is logged and re-raised.
    """
    t_start = time.perf_counter()
    base = {key: None for key in RECORD_KEYS}
    base.update(run_id=ctx.run_id, condition_id=ctx.config.condition_id, session_id=ctx.session_id,
                worker_id=ctx.worker_id, batch_id=batch_id,
                prompt_name=ctx.prompt.name, prompt_version=ctx.prompt.version)

    requests, prompt_fields, skipped = _render_batch(
        batch, ctx.scheduled, ctx.trajectories, ctx.prompt, ctx.generator, ctx.config, base)
    records: list[dict] = []
    failed: list[WorkItem] = []
    if requests:
        records, failed = _generate_batch(ctx.generator, requests, prompt_fields, base, ctx.expected,
                                          ctx.log_path, batch_id)
    records.extend(skipped)

    # The duration covers rendering through generation. Saving happens later, in the caller.
    duration = time.perf_counter() - t_start
    for record in records:
        record["batch_duration_s"] = duration
        assert set(record) == set(RECORD_KEYS), f"record keys differ: {sorted(set(record) ^ set(RECORD_KEYS))}"
    append_line(ctx.log_path, f"batch {batch_id}: {len(requests) - len(failed)} completed, "
                              f"{len(failed)} failed, {len(skipped)} skipped, duration={duration:.3f}s")
    return records, failed


def split_attempts(items: list[WorkItem]) -> tuple[list[WorkItem], list[WorkItem]]:
    """Splits work items into first attempts (attempt_index 0) and retries (attempt_index above 0).

    An item with attempt_index above 0 already failed in an earlier session,
    so it is a retry and runs at batch size 1 (spec 7.5), not in a normal batch.
    """
    first_attempts = [item for item in items if item[2] == 0]
    retries = [item for item in items if item[2] > 0]
    return first_attempts, retries


def longest_first(ctx: WorkerContext, items: list[WorkItem]) -> list[WorkItem]:
    """Orders work items by the length of their current file, longest first.

    A batch runs until its longest output ends, and an output is about as long as the
    current file. Batches of files with similar lengths therefore waste less time. The
    order changes which prompts share a batch, not what is generated for which example.
    """
    def current_length(item: WorkItem) -> int:
        scheduled = ctx.scheduled[(item[0], item[1])]
        return len(ctx.trajectories[scheduled.trajectory_id].content(scheduled.anchor_index))

    return sorted(items, key=current_length, reverse=True)


def next_attempt(item: WorkItem) -> WorkItem:
    """Returns the same key with attempt_index raised by one."""
    example_id, candidate_index, attempt_index = item
    return (example_id, candidate_index, attempt_index + 1)


def run_worker(
    config: InferenceConfig,
    run_id: str,
    run_dir: Path,
    items: list[WorkItem],
    session_id: str,
    worker_id: int,
    device: str,
) -> None:
    """Generates the given work items in this process and appends one record per attempt.

    This is the entry point for one worker process per device. It lives at
    module level so that the spawn start method can import it. Its loop is
    the single-device loop of the inference notebook: first attempts, longest
    file first, in batches of config.batch_size, then a retry pass at batch size 1. Each
    batch's records go to the chunk file chosen by the number of records this
    worker wrote before the batch. The worker never reads or writes LOCK; the
    parent process refreshes it.

    Args:
        config: The inference config.
        run_id: The run ID, written into every record.
        run_dir: The run folder.
        items: (example_id, candidate_index, attempt_index) to generate, in order.
        session_id: This session's ID, used in file names and records.
        worker_id: This worker's index, used in file names and records.
        device: "cpu" or "cuda:<i>".

    Raises:
        ValueError: On an invalid config.
        Exception: Any exception not in config.expected_exceptions is re-raised.
    """
    generator = start_generator(config, run_dir, session_id, worker_id, device, len(items))
    ctx = make_context(config, run_id, run_dir, session_id, worker_id, generator)
    first_attempts, retries = split_attempts(items)
    first_attempts = longest_first(ctx, first_attempts)
    n_written = 0  # records this worker wrote in this session, which picks the chunk file
    batch_id = 0

    for start in range(0, len(first_attempts), config.batch_size):
        records, failed = process_batch(ctx, first_attempts[start:start + config.batch_size], batch_id)
        append_records(observation_path(run_dir, session_id, worker_id,
                                        chunk_index(n_written, config.chunk_records)), records)
        n_written += len(records)
        retries.extend(next_attempt(item) for item in failed)
        batch_id += 1

    # Retry pass at batch size 1 (spec 7.5), so one bad request cannot fail its batch-mates again.
    for item in retries:
        while item[2] < config.max_attempts:
            records, failed = process_batch(ctx, [item], batch_id)
            append_records(observation_path(run_dir, session_id, worker_id,
                                            chunk_index(n_written, config.chunk_records)), records)
            n_written += len(records)
            batch_id += 1
            if not failed:
                break
            item = next_attempt(item)
    append_line(ctx.log_path, f"worker {worker_id} finished")
