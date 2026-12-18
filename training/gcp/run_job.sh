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
# Whatever happens, an EXIT trap shuts the machine down exactly once (startup.sh cancels
# any pending shutdown before starting this script, so a missed shutdown would bill for up to 36 h).
# Exit codes: 0 complete, 1 failed, 2 bad usage or environment.
#
# The files are written with the default umask so that gcp.sh status, which reads
# them over ssh as another user, can read them.
set -euo pipefail

SHUTDOWN_CMD="${NEP_SHUTDOWN_CMD:-shutdown -h now}"  # defined first: the trap needs it
PYTHON_BIN="${NEP_PYTHON_BIN:-python3}"
JOB="${1:-}"
FAMILY="${2:-}"
STORAGE="${NEP_STORAGE_ROOT:-}"
LOGS=""             # set once the storage root is known
STATUS_FINAL=0      # 1 once a final state (complete or failed) has been written

# Write job_status.json atomically (temporary file, then mv) so a reader never sees
# half a file. The job_id that startup.sh wrote is kept; an unreadable old file counts
# as having no job_id. Args: state reason executions last_notebook.
write_status() {
  local tmp status_file="$LOGS/job_status.json"
  tmp="$(mktemp "$LOGS/.job_status.XXXXXX")"
  "$PYTHON_BIN" -c '
import json, sys, datetime, pathlib
path, job, family, state, reason, executions, last_notebook = sys.argv[1:]
p = pathlib.Path(path)
try:
    old = json.loads(p.read_text()) if p.exists() else {}
    job_id = old.get("job_id", "")
except Exception as error:
    print("old job_status.json unreadable, job_id lost:", error, file=sys.stderr)
    job_id = ""
new = {
    "job_id": job_id, "job": job, "family": family, "state": state,
    "reason": reason, "executions": int(executions), "last_notebook": last_notebook,
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
print(json.dumps(new, indent=2))
' "$status_file" "$JOB" "$FAMILY" "$1" "$2" "$3" "$4" > "$tmp"
  chmod 644 "$tmp"  # mktemp creates 600; the ssh reader is another user
  mv "$tmp" "$status_file"
}

# Runs on every exit path, once. If no final state was written, tries to record
# runner_error (best effort). Then shuts the machine down, so the GPU never keeps billing.
# The status and the log line come first, so a failing shutdown cannot lose them.
on_exit() {
  local rc=$?
  trap - EXIT  # guard against running twice
  set +e
  if [ "$STATUS_FINAL" -eq 0 ] && [ -n "$LOGS" ] && [ -d "$LOGS" ]; then
    write_status failed runner_error 0 "" || true
  fi
  echo "$(date -u +%FT%TZ) exit code $rc; shutting down"
  # Word splitting is intended: the command and its arguments are in one string.
  $SHUTDOWN_CMD || true
  exit "$rc"
}
trap on_exit EXIT

case "$JOB" in
  train) NOTEBOOK_NAME=02_train.ipynb; COMPLETE_NAME=runs_complete.json ;;
  score) NOTEBOOK_NAME=03_score.ipynb; COMPLETE_NAME=scoring_complete.json ;;
  *) echo "usage: run_job.sh <train|score> <family>" >&2; exit 2 ;;
esac
[ -n "$FAMILY" ] || { echo "usage: run_job.sh <train|score> <family>" >&2; exit 2; }
[ -n "$STORAGE" ] || { echo "NEP_STORAGE_ROOT is not set" >&2; exit 2; }
LOGS="$STORAGE/logs"
mkdir -p "$LOGS"
# All output of this script goes to the log that gcp.sh status tails.
exec >> "$LOGS/run_job-$JOB-$FAMILY.log" 2>&1

REPO="${NEP_REPO:-}"
[ -n "$REPO" ] || { echo "NEP_REPO is not set" >&2; exit 2; }
MAX_EXECUTIONS="${NEP_MAX_EXECUTIONS:-}"
# A non-integer would make the loop test below fail with status 2 and loop forever.
case "$MAX_EXECUTIONS" in
  ""|*[!0-9]*|0) echo "NEP_MAX_EXECUTIONS must be a positive integer, got: $MAX_EXECUTIONS" >&2; exit 2 ;;
esac
EXECUTE_CMD="${NEP_EXECUTE_CMD:-uv run --frozen python -m nep_train.run_notebook}"
NOTEBOOK="$REPO/training/notebooks/$NOTEBOOK_NAME"
COMPLETE_FILE="$STORAGE/$FAMILY/$COMPLETE_NAME"

n=0
last_notebook=""
while [ ! -f "$COMPLETE_FILE" ]; do
  n=$((n + 1))
  if [ "$n" -gt "$MAX_EXECUTIONS" ]; then
    # The notebook ended cleanly every time but never wrote its completion file.
    write_status failed no_progress "$((n - 1))" "$last_notebook"
    STATUS_FINAL=1
    exit 1
  fi
  last_notebook="$LOGS/$JOB-$FAMILY-$(date -u +%Y%m%dT%H%M%SZ)-$n.ipynb"
  write_status running "" "$n" "$last_notebook"
  echo "$(date -u +%FT%TZ) execution $n: $NOTEBOOK"
  rc=0
  # Word splitting of EXECUTE_CMD is intended: it is a command plus its arguments.
  (cd "$REPO" && $EXECUTE_CMD "$NOTEBOOK" "$last_notebook") || rc=$?
  if [ "$rc" -ne 0 ]; then
    write_status failed notebook_error "$n" "$last_notebook"
    STATUS_FINAL=1
    exit 1
  fi
done
write_status complete "" "$n" "$last_notebook"
STATUS_FINAL=1
exit 0
