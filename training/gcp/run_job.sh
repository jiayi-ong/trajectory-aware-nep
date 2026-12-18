#!/usr/bin/env bash
# Job runner on the GPU machine: runs one notebook again and again until its
# completion file exists, records progress in logs/job_status.json, then shuts down.
#
# Usage: run_job.sh <train|score> <family>
#
# Environment:
#   NEP_STORAGE_ROOT    storage root (holds <family>/ and logs/)
#   NEP_REPO            the code checkout
#   NEP_MAX_EXECUTIONS  most notebook runs before giving up (reason no_progress)
#   NEP_EXECUTE_CMD     notebook runner, default "uv run --frozen python -m nep_train.run_notebook".
#                       It is a command plus arguments and is split on spaces on purpose.
#   NEP_SHUTDOWN_CMD    default "shutdown -h now"
#   NEP_PYTHON_BIN      python used to write the JSON, default python3 (tests set it)
#
# The files are written with the default umask so that gcp.sh status, which reads
# them over ssh as another user, can read them.
set -euo pipefail

JOB="${1:?usage: run_job.sh <train|score> <family>}"
FAMILY="${2:?usage: run_job.sh <train|score> <family>}"
STORAGE="${NEP_STORAGE_ROOT:?NEP_STORAGE_ROOT is not set}"
REPO="${NEP_REPO:?NEP_REPO is not set}"
MAX_EXECUTIONS="${NEP_MAX_EXECUTIONS:?NEP_MAX_EXECUTIONS is not set}"
EXECUTE_CMD="${NEP_EXECUTE_CMD:-uv run --frozen python -m nep_train.run_notebook}"
SHUTDOWN_CMD="${NEP_SHUTDOWN_CMD:-shutdown -h now}"
PYTHON_BIN="${NEP_PYTHON_BIN:-python3}"

case "$JOB" in
  train) NOTEBOOK="$REPO/training/notebooks/02_train.ipynb"
         COMPLETE_FILE="$STORAGE/$FAMILY/runs_complete.json" ;;
  score) NOTEBOOK="$REPO/training/notebooks/03_score.ipynb"
         COMPLETE_FILE="$STORAGE/$FAMILY/scoring_complete.json" ;;
  *) echo "job must be train or score, got: $JOB" >&2; exit 2 ;;
esac

LOGS="$STORAGE/logs"
STATUS_FILE="$LOGS/job_status.json"
mkdir -p "$LOGS"
# All output of this script goes to the log that gcp.sh status tails.
exec >> "$LOGS/run_job-$JOB-$FAMILY.log" 2>&1

# Write job_status.json atomically (temporary file, then mv) so a reader never sees
# half a file. The job_id that startup.sh wrote is kept. Args: state reason executions last_notebook.
write_status() {
  local tmp
  tmp="$(mktemp "$LOGS/.job_status.XXXXXX")"
  "$PYTHON_BIN" -c '
import json, sys, datetime, pathlib
path, job, family, state, reason, executions, last_notebook = sys.argv[1:]
p = pathlib.Path(path)
old = json.loads(p.read_text()) if p.exists() else {}
new = {
    "job_id": old.get("job_id", ""), "job": job, "family": family, "state": state,
    "reason": reason, "executions": int(executions), "last_notebook": last_notebook,
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
print(json.dumps(new, indent=2))
' "$STATUS_FILE" "$JOB" "$FAMILY" "$1" "$2" "$3" "$4" > "$tmp"
  chmod 644 "$tmp"  # mktemp creates 600; the ssh reader is another user
  mv "$tmp" "$STATUS_FILE"
}

# Shut the machine down. Every way out of the job ends here, so the GPU is never left billing.
finish() {
  echo "$(date -u +%FT%TZ) finished with exit code $1; shutting down"
  $SHUTDOWN_CMD
  exit "$1"
}

n=0
last_notebook=""
while [ ! -f "$COMPLETE_FILE" ]; do
  n=$((n + 1))
  if [ "$n" -gt "$MAX_EXECUTIONS" ]; then
    # The notebook ended cleanly every time but never wrote its completion file.
    write_status failed no_progress "$((n - 1))" "$last_notebook"
    finish 1
  fi
  last_notebook="$LOGS/$JOB-$FAMILY-$(date -u +%Y%m%dT%H%M%SZ)-$n.ipynb"
  write_status running "" "$n" "$last_notebook"
  echo "$(date -u +%FT%TZ) execution $n: $NOTEBOOK"
  rc=0
  (cd "$REPO" && $EXECUTE_CMD "$NOTEBOOK" "$last_notebook") || rc=$?
  if [ "$rc" -ne 0 ]; then
    write_status failed notebook_error "$n" "$last_notebook"
    finish 1
  fi
done
write_status complete "" "$n" "$last_notebook"
finish 0
