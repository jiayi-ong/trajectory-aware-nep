"""Runs one stage of an LLM-assisted trajectory analysis run (design 6.13).

The same command works on Windows and macOS, from any folder inside the repository:

    uv run python llm-trajectory-analysis/scripts/run.py --config llm-trajectory-analysis/configs/example.yaml --stage prepare

Stages, in order: prepare (no API calls), annotate (one call per sampled
trajectory; re-run to resume), synthesize (statistics and one summary call),
and optionally pool (the statistics on every compatible run up to this one,
each trajectory once; no API calls).

Before annotate and synthesize, variables from the .env file at the
repository root (for example ANTHROPIC_API_KEY) are added to the
environment. Variables already set in the environment are kept.
"""
import argparse
import os
from pathlib import Path

from nep_eval.provenance import REPO_DIR
from nep_traj_analysis.config import load_analysis_config
from nep_traj_analysis.run_files import run_paths, setup_logging
from nep_traj_analysis.stages import run_annotate, run_pool, run_prepare, run_synthesize

STAGES = {"prepare": run_prepare, "annotate": run_annotate, "synthesize": run_synthesize, "pool": run_pool}
API_STAGES = {"annotate", "synthesize"}
ENV_FILE = REPO_DIR / ".env"


def load_env_file(path: Path) -> list[str]:
    """Adds the variables of a .env file to the environment, if the file exists.

    A variable already set in the environment is kept, so a value exported in
    the shell is never silently replaced by the file.

    Args:
        path: The .env file.

    Returns:
        The names of the variables that were set (never their values).
    """
    if not path.exists():
        return []
    # python-dotenv is in the `llm` extra, like anthropic, so prepare runs without it.
    from dotenv import dotenv_values

    names = []
    for name, value in dotenv_values(path, encoding="utf-8").items():
        if value is not None and name not in os.environ:
            os.environ[name] = value
            names.append(name)
    return names


def main(argv: list[str] | None = None) -> int:
    """Parses the arguments, sets up the run log and runs the chosen stage.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        0 when the stage finished. Errors are raised, so the exit code is non-zero.
    """
    parser = argparse.ArgumentParser(description="LLM-assisted trajectory analysis of raw DECODE data.")
    parser.add_argument("--config", required=True, type=Path, help="the run config YAML")
    parser.add_argument("--stage", required=True, choices=list(STAGES), help="the stage to run")
    args = parser.parse_args(argv)
    config = load_analysis_config(args.config)
    log = setup_logging(run_paths(config).raw_dir)
    log.info(f"stage {args.stage}: run {config.run_id} ({args.config})")
    if args.stage in API_STAGES:
        if ENV_FILE.exists():
            names = load_env_file(ENV_FILE)
            log.info(f".env at the repository root set: {', '.join(names) or 'nothing new (all already set)'}")
        else:
            log.info("no .env at the repository root; using the environment only")
    STAGES[args.stage](config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
