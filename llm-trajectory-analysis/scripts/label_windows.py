"""Runs one stage of a window-labelling run on the clean streams (trajectory_v2).

    uv run python llm-trajectory-analysis/scripts/label_windows.py --config llm-trajectory-analysis/configs/run_0003.yaml --stage prepare

Stages: prepare (no API calls; needs the clean streams of
data_engineering/notebooks/01_clean_streams.ipynb) and
annotate (one call per drawn window; re-run to resume). Before annotate, variables from the .env file at the
repository root (for example ANTHROPIC_API_KEY) are added to the environment, as in run.py.
"""
import argparse
from pathlib import Path

from run import ENV_FILE, load_env_file  # run.py in this folder: Python puts the script's folder on sys.path
from nep_traj_analysis.run_files import setup_logging
from nep_traj_analysis.windows.config import load_window_config
from nep_traj_analysis.windows.stages import run_annotate, run_prepare, window_paths

STAGES = {"prepare": run_prepare, "annotate": run_annotate}


def main(argv: list[str] | None = None) -> int:
    """Parses the arguments, sets up the run log and runs the chosen stage.

    Args:
        argv: Command-line arguments; None reads sys.argv.

    Returns:
        0 when the stage finished. Errors are raised, so the exit code is non-zero.
    """
    parser = argparse.ArgumentParser(description="Labels windows of the clean streams with an LLM.")
    parser.add_argument("--config", required=True, type=Path, help="the run config YAML")
    parser.add_argument("--stage", required=True, choices=list(STAGES), help="the stage to run")
    args = parser.parse_args(argv)
    config = load_window_config(args.config)
    log = setup_logging(window_paths(config).raw_dir)
    log.info(f"stage {args.stage}: run {config.run_id} ({args.config})")
    if args.stage == "annotate":
        if ENV_FILE.exists():
            names = load_env_file(ENV_FILE)
            log.info(f".env at the repository root set: {', '.join(names) or 'nothing new (all already set)'}")
        else:
            log.info("no .env at the repository root; using the environment only")
    STAGES[args.stage](config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
