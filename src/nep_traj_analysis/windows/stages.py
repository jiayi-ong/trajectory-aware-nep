"""The two stages of a window-labelling run: prepare (no API calls) and annotate (one call per window).

prepare reads the clean streams of nep_data, reserves developers, cuts and draws windows, and saves each drawn
window's prompt. annotate sends the saved prompts byte for byte, checks each answer, and writes one label row per
step. The call loop, the request and the run files are those of the v1 group pipeline; the runner's `group_id`
field holds the window ID.

Each prompt version has its own answer format: a module with TABLES, LABEL_COLUMNS, check_answer and
flatten_answer (ANSWER_FORMATS).
"""
import json
import logging
from collections import Counter
from datetime import datetime, timezone
from types import ModuleType

import pandas as pd

from nep_traj_analysis import prompts
from nep_traj_analysis.run_files import (LOGGER_NAME, METADATA_FILE, RunPaths, assert_aggregate_only, build_metadata,
                                         check_resume_config, read_csv, read_metadata, resolve, set_stage, write_csv,
                                         write_metadata, write_text)
from nep_traj_analysis.runner import WorkItem, latest_by_group, run_calls
from nep_traj_analysis.windows import answers, answers_v3
from nep_traj_analysis.windows.build import cut_windows, draw_windows, reserved_developers
from nep_traj_analysis.windows.config import WindowLabelConfig
from nep_traj_analysis.windows.render import StepView, render_window
from nep_eval.store import read_jsonl

CLEAN_TABLES = ("states", "steps", "streams", "developer_clusters")
ANSWER_FORMATS = {"trajectory_v2": answers, "trajectory_v3": answers_v3}
STEP_COLUMNS = ["window_id", "t", "stream_id", "pos", "source_key", "target_key", "is_context", "step_label",
                "flip_pairs", "redaction_class"]


def _now() -> str:
    """The current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def answer_format(prompt_name: str) -> ModuleType:
    """The answer module of a window prompt.

    Raises:
        ValueError: If the prompt has no window answer format.
    """
    if prompt_name not in ANSWER_FORMATS:
        raise ValueError(f"prompt {prompt_name!r} has no window answer format; known: {sorted(ANSWER_FORMATS)}")
    return ANSWER_FORMATS[prompt_name]


def drawn_in_runs(config: WindowLabelConfig) -> set[str]:
    """The window IDs drawn in the runs of `sampling.exclude_runs`, from their raw windows.csv.

    Raises:
        FileNotFoundError: If an excluded run has no windows.csv.
    """
    drawn: set[str] = set()
    for run in config.sampling.exclude_runs:
        path = resolve(config.output_root) / run / "windows.csv"
        if not path.exists():
            raise FileNotFoundError(f"sampling.exclude_runs: {path} does not exist")
        earlier = read_csv(path)
        drawn |= set(earlier.loc[earlier["sampled"], "window_id"])
    return drawn


def window_paths(config: WindowLabelConfig) -> RunPaths:
    """The raw folder (gitignored; prompts, answers, labels) and the results folder (committable aggregates)."""
    return RunPaths(raw_dir=resolve(config.output_root) / config.run_id,
                    results_dir=resolve(config.results_root) / config.run_id)


def load_clean_streams(config: WindowLabelConfig) -> tuple[dict[str, pd.DataFrame], dict]:
    """Reads the tables and the provenance record written by data_engineering/notebooks/01_clean_streams.ipynb.

    Raises:
        FileNotFoundError: If the clean streams have not been built.
    """
    folder = resolve(config.clean_streams_dir)
    if not (folder / "provenance.json").exists():
        raise FileNotFoundError(f"{folder} has no clean streams; run data_engineering/notebooks/01_clean_streams.ipynb")
    tables = {name: pd.read_parquet(folder / f"{name}.parquet") for name in CLEAN_TABLES}
    return tables, json.loads((folder / "provenance.json").read_text(encoding="utf-8"))


def steps_of_window(window: dict, steps: pd.DataFrame) -> pd.DataFrame:
    """The steps a window shows, numbered t = 1 .. n, with whether each is a context step.

    Args:
        window: One row of cut_windows.
        steps: The clean steps of the window's stream, indexed by `pos`.

    Returns:
        STEP_COLUMNS, one row per step.
    """
    part = steps.loc[window["first_pos"] + 1: window["last_pos"]].reset_index()
    flip_columns = ["flips_tag_to_literal", "flips_literal_to_tag", "flips_tag_kind_change"]
    return pd.DataFrame({
        "window_id": window["window_id"], "t": range(1, len(part) + 1), "stream_id": part["stream_id"],
        "pos": part["pos"], "source_key": part["source_key"], "target_key": part["target_key"],
        "is_context": [t <= window["n_context"] for t in range(1, len(part) + 1)],
        "step_label": part["step_label"], "flip_pairs": part[flip_columns].sum(axis=1),
        "redaction_class": part["redaction_class"]})[STEP_COLUMNS]


def run_prepare(config: WindowLabelConfig) -> RunPaths:
    """Runs stage prepare: reserve developers, cut and draw windows, and save their prompts. No API call is made.

    Args:
        config: The run config.

    Returns:
        The run's folders.

    Raises:
        FileExistsError: If either folder already holds a prepared run.
    """
    paths = window_paths(config)
    for folder in (paths.raw_dir, paths.results_dir):
        if (folder / METADATA_FILE).exists():
            raise FileExistsError(f"{folder} already holds a prepared run; use a new run_id")
    log = logging.getLogger(LOGGER_NAME)
    s = config.sampling
    answer_format(config.llm.trajectory_prompt)  # fail before any work if annotate could not read the answers
    tables, provenance = load_clean_streams(config)
    streams, states, steps = tables["streams"], tables["states"], tables["steps"]

    reserved = reserved_developers(streams["developer"].unique(), tables["developer_clusters"], s.seed,
                                   s.reserved_share)
    write_csv(paths.raw_dir / "reserved_developers.csv", reserved)
    candidate = streams[streams["developer"].isin(set(reserved["developer"]))]
    windows = cut_windows(candidate, s.window_steps, s.context_steps, s.min_steps)
    info = streams.set_index("stream_id")
    windows["family"] = windows["stream_id"].map(info["family"])
    windows["size_band"] = windows["stream_id"].map(info["size_band"])
    windows["developer"] = windows["stream_id"].map(info["developer"])
    windows["stratum"] = windows["family"] + " | " + windows["size_band"]
    log.info(f"{len(reserved)} reserved developers ({int((reserved['reason'] == 'cluster').sum())} by cluster), "
             f"{len(candidate)} streams, {len(windows)} windows")

    # Render every candidate window: its prompt length decides whether it can be drawn.
    spec = prompts.load_prompt(config.llm.trajectory_prompt)
    texts = {stream: part.set_index("pos")["text"] for stream, part in
             states[states["stream_id"].isin(set(windows["stream_id"]))].groupby("stream_id")}
    stream_steps = {stream: part.set_index("pos") for stream, part in
                    steps[steps["stream_id"].isin(set(windows["stream_id"]))].groupby("stream_id")}
    rendered, step_tables = {}, {}
    for window in windows.to_dict("records"):
        shown = steps_of_window(window, stream_steps[window["stream_id"]])
        views = [StepView(r["step_label"], int(r["flip_pairs"]), r["redaction_class"])
                 for r in shown.to_dict("records")]
        state_texts = texts[window["stream_id"]].loc[window["first_pos"]: window["last_pos"]].tolist()
        rendered[window["window_id"]] = render_window(spec, state_texts, views)
        step_tables[window["window_id"]] = shown
    windows["prompt_chars"] = windows["window_id"].map(lambda w: len(rendered[w]))
    excluded = drawn_in_runs(config)
    # Window IDs are positions in streams, so they only match if the earlier run cut the same streams the same way.
    unknown = excluded - set(windows["window_id"])
    if unknown:
        raise ValueError(f"sampling.exclude_runs: {len(unknown)} earlier windows are not cut here; "
                         "the clean streams or the cutting settings differ")
    windows["excluded"] = windows["window_id"].isin(excluded)
    windows["eligible"] = (windows["prompt_chars"] <= s.max_prompt_chars) & ~windows["excluded"]
    windows = draw_windows(windows, s.seed, s.windows_per_stratum, s.max_windows_per_developer)
    write_csv(paths.raw_dir / "windows.csv", windows)

    sampled = windows.loc[windows["sampled"], "window_id"].tolist()
    write_csv(paths.raw_dir / "steps.csv", pd.concat([step_tables[w] for w in sampled], ignore_index=True))
    for window_id in sampled:
        write_text(paths.raw_dir / "prompts" / f"{window_id}.txt", rendered[window_id])

    by_stratum = windows.groupby("stratum").agg(
        windows=("window_id", "size"), excluded=("excluded", "sum"), eligible=("eligible", "sum"),
        sampled=("sampled", "sum"),
        median_prompt_chars=("prompt_chars", "median")).reset_index()
    assert_aggregate_only(by_stratum, "windows_by_stratum")
    write_csv(paths.results_dir / "windows_by_stratum.csv", by_stratum)

    dataset = {"clean_streams_dir": config.clean_streams_dir, "version": provenance["dataset"]["version"],
               "clean_streams_git_commit": provenance["git_commit"],
               "clean_streams_built_utc": provenance["timestamp_utc"]}
    write_metadata(paths, build_metadata(config, dataset, {"prompts": {spec.name: spec.sha256}}))
    set_stage(paths, "prepare", {
        "finished_utc": _now(), "n_reserved_developers": len(reserved),
        "n_reserved_by_cluster": int((reserved["reason"] == "cluster").sum()), "n_streams": len(candidate),
        "n_windows": len(windows), "n_excluded": int(windows["excluded"].sum()),
        "n_eligible": int(windows["eligible"].sum()), "n_sampled": len(sampled),
        "n_sampled_steps": int(windows.loc[windows["sampled"], ["n_context", "n_labelled"]].to_numpy().sum()),
        "n_prompt_chars": int(windows.loc[windows["sampled"], "prompt_chars"].sum())})
    log.info(f"prepare done: {len(sampled)} windows drawn; by stratum "
             f"{by_stratum.set_index('stratum')['sampled'].to_dict()}")
    return paths


def run_annotate(config: WindowLabelConfig, client: object = None) -> None:
    """Runs stage annotate: one checked call per drawn window, then the label tables.

    Re-running continues where the last session stopped; answers that came back are never asked again.

    Args:
        config: The run config; it must equal the prepared one except for pacing fields.
        client: An API client; None creates the real one from the config.
    """
    from nep_traj_analysis import request

    log = logging.getLogger(LOGGER_NAME)
    paths = window_paths(config)
    if not (paths.raw_dir / METADATA_FILE).exists():
        raise FileNotFoundError(f"{paths.raw_dir} has no prepared run; run the prepare stage first")
    metadata = read_metadata(paths)
    check_resume_config(metadata["config"], config)
    spec = prompts.load_prompt(config.llm.trajectory_prompt)
    fmt = answer_format(spec.name)
    if spec.sha256 != metadata["versions"]["prompts"][spec.name]:
        raise ValueError(f"prompt {spec.name} changed since prepare (hash mismatch); "
                         "a released prompt is never edited: give the change a new name and a new run")
    if client is None:
        client = request.make_client(config.llm)

    windows = read_csv(paths.raw_dir / "windows.csv")
    sampled = windows[windows["sampled"]]
    steps = read_csv(paths.raw_dir / "steps.csv")
    steps["stream_id"] = steps["stream_id"].astype(int)  # read_csv keeps every *_id column as text
    n_steps = steps.groupby("window_id").size().to_dict()
    items = []
    for window_id in sampled["window_id"]:
        # Read as bytes: read_text would turn CRLF inside the code into LF.
        user_text = (paths.raw_dir / "prompts" / f"{window_id}.txt").read_bytes().decode("utf-8")
        # call_model checks each answer against the schema locally, whether or not the API enforced it.
        params = {**request.build_params(spec, user_text, config.llm, api_schema=config.api_schema),
                  "_file_key": window_id}
        items.append(WorkItem(window_id, params))

    def call_fn(work: WorkItem) -> dict:
        params = {k: v for k, v in work.params.items() if k != "_file_key"}
        record = request.call_model(client, params, config.llm.prices_usd_per_mtok, spec.schema)
        record.update(prompt_name=spec.name, prompt_sha=spec.sha256)
        if record["status"] == "ok":
            reasons = fmt.check_answer(record["parsed"], n_steps[work.group_id])
            if reasons:
                record.update(status="invalid_output", error_message="; ".join(reasons))
        return record

    started = _now()
    responses_path = paths.raw_dir / "responses.jsonl"
    result = run_calls(items, call_fn, responses_path, concurrency=config.llm.concurrency,
                       max_attempts=config.llm.max_attempts, max_cost_usd=config.llm.max_cost_usd,
                       progress_interval_s=config.llm.progress_interval_s, session_id=started, log=log)
    records = read_jsonl(responses_path)[0] if responses_path.exists() else []
    latest = latest_by_group(records)
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in fmt.TABLES}
    for window_id, part in steps.groupby("window_id", sort=True):
        record = latest.get(window_id)
        if record is None or record["status"] != "ok":
            continue
        base = {"run_id": config.run_id, "window_id": window_id, "prompt_sha": record["prompt_sha"]}
        for name, table in fmt.flatten_answer(record["parsed"], part.sort_values("t"), base).items():
            tables[name].append(table)
    for name, parts in tables.items():
        empty = pd.DataFrame(columns=fmt.LABEL_COLUMNS if name == "labels" else [])
        write_csv(paths.raw_dir / f"{name}.csv", pd.concat(parts, ignore_index=True) if parts else empty)

    section = metadata["stages"].get("annotate", {"sessions": []})
    section["sessions"].append({"started_utc": started, "finished_utc": _now(), "calls": result["calls"],
                                "cost_usd": result["cost_usd"], "stopped_by": result["stopped_by"]})
    section["status_counts"] = dict(Counter(r["status"] for r in latest.values()))
    section["total_cost_usd"] = sum(r.get("cost_usd") or 0.0 for r in records)
    set_stage(paths, "annotate", section)
    log.info(f"annotate done: {section['status_counts']}, total cost ${section['total_cost_usd']:.2f}")
