#!/usr/bin/env bash
# Job runner on the GPU machine: runs one notebook again and again until its
# completion file exists, records progress in logs/job_status.json, then shuts down.
# If another job was queued meanwhile (`gcp.sh run` during this one), a complete job
# reboots the machine instead, and the boot script starts the queued job. A reboot keeps
# the GPU; a shutdown gives it back, and the zone may have none left at the next start.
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
#   NEP_REBOOT_CMD      default "shutdown -r now"
#   NEP_METADATA_DIR    read nep-job-id from this folder, not the metadata server (tests set it)
#   NEP_SYSTEM_STATE_CMD  default "systemctl is-system-running"; prints "stopping" while
#                       the machine shuts down (tests set it)
#   NEP_PYTHON_BIN      python used to write the JSON, default python3 (tests set it)
#
# Whatever happens, an EXIT trap shuts the machine down (or reboots it) exactly once (startup.sh cancels
# any pending shutdown before starting this script, so a missed shutdown would bill for up to 36 h).
#
# A stop of the machine is an interruption, not a failure. `gcp.sh stop`, host maintenance
# and the run-time limit all shut the machine down, which sends SIGTERM to this script and
# to the notebook. The state then stays "running", so the next boot resumes the job.
#
# Exit codes: 0 complete, 1 failed, 2 bad usage or environment, 129/130/143 interrupted
# (SIGHUP/SIGINT/SIGTERM, or 143 when the notebook ended while the machine was stopping).
#
# The files are written with the default umask so that gcp.sh status, which reads
# them over ssh as another user, can read them.
set -euo pipefail

SHUTDOWN_CMD="${NEP_SHUTDOWN_CMD:-shutdown -h now}"  # defined first: the trap needs it
REBOOT_CMD="${NEP_REBOOT_CMD:-shutdown -r now}"
SYSTEM_STATE_CMD="${NEP_SYSTEM_STATE_CMD:-systemctl is-system-running}"
PYTHON_BIN="${NEP_PYTHON_BIN:-python3}"
JOB="${1:-}"
FAMILY="${2:-}"
STORAGE="${NEP_STORAGE_ROOT:-}"
LOGS=""             # set once the storage root is known
STATUS_FINAL=0      # 1 once a final state (complete or failed) has been written
INTERRUPTED=""      # what interrupted the job (a signal, or the machine stopping); empty if nothing
QUEUED=""           # the ID of a queued job, looked up only after a complete job
n=0                 # notebook executions started; the EXIT trap records it
last_notebook=""    # the executed copy of the latest execution; the EXIT trap records it

# Write job_status.json atomically (temporary file, then mv) so a reader never sees
# half a file. The job_id that startup.sh wrote is kept; an unreadable old file counts
# as having no job_id. Args: state reason executions last_notebook.
# `|| return 1` after python, because the EXIT trap calls this under `|| true`, where
# set -e is off: a failed python must not move an empty file over the old status.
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
' "$status_file" "$JOB" "$FAMILY" "$1" "$2" "$3" "$4" > "$tmp" || { rm -f "$tmp"; return 1; }
  chmod 644 "$tmp"  # mktemp creates 600; the ssh reader is another user
  mv "$tmp" "$status_file"
}

# Print the system state of systemd: "running", "degraded", "stopping", ... Its output is
# used, not its exit code, because is-system-running exits non-zero in every state but "running".
system_state() {
  # Word splitting is intended: the command and its arguments are in one string.
  $SYSTEM_STATE_CMD 2>/dev/null || true
}

# Print the ID of a queued job, or nothing. A job is queued when the instance metadata
# names another job than the one this script ran. An own ID that cannot be read prints
# nothing: a reboot would then not be safe to decide.
queued_job_id() {
  local queued own
  if [ -n "${NEP_METADATA_DIR:-}" ]; then
    queued="$(cat "$NEP_METADATA_DIR/nep-job-id" 2>/dev/null || true)"
  else
    queued="$(curl -sf --max-time 10 -H "Metadata-Flavor: Google" \
      "http://metadata.google.internal/computeMetadata/v1/instance/attributes/nep-job-id" || true)"
  fi
  own="$("$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1]))["job_id"])' \
    "$LOGS/job_status.json" 2>/dev/null | tr -d '\r' || true)"
  if [ -n "$queued" ] && [ -n "$own" ] && [ "$queued" != "$own" ]; then echo "$queued"; fi
}

# Runs on every exit path, once. After an interruption the status is left as it is
# ("running"), so the next boot resumes the job. Otherwise, if no final state was
# written, it tries to record runner_error (best effort). Then it shuts the machine
# down, so the GPU never keeps billing; during a system shutdown that call is harmless.
# The status and the log line come first, so a failing shutdown cannot lose them.
on_exit() {
  local rc=$?
  trap - EXIT  # guard against running twice
  set +e
  if [ -n "$INTERRUPTED" ]; then
    echo "$(date -u +%FT%TZ) interrupted by $INTERRUPTED; job_status.json stays running, so the next boot resumes the job; shutting down"
  else
    if [ "$STATUS_FINAL" -eq 0 ] && [ -n "$LOGS" ] && [ -d "$LOGS" ]; then
      write_status failed runner_error "$n" "$last_notebook" || true
    fi
    if [ -n "$QUEUED" ]; then
      echo "$(date -u +%FT%TZ) exit code $rc; job $QUEUED is queued, so the machine reboots to start it"
      SHUTDOWN_CMD="$REBOOT_CMD"
    else
      echo "$(date -u +%FT%TZ) exit code $rc; shutting down"
    fi
  fi
  # Word splitting is intended: the command and its arguments are in one string.
  $SHUTDOWN_CMD || true
  exit "$rc"
}
trap on_exit EXIT
# Bash runs a trap only once the running notebook returns; in a machine stop the notebook
# gets the same signal, so that is soon. The trap runs before the loop looks at the
# notebook's exit code, then the EXIT trap runs.
trap 'INTERRUPTED=SIGTERM; exit 143' TERM
trap 'INTERRUPTED=SIGHUP; exit 129' HUP
trap 'INTERRUPTED=SIGINT; exit 130' INT

# The jobs train|score are also listed in gcp.sh (cmd_run) and startup.sh (validate_job).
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
    # The stop can kill the notebook before this script gets its own SIGTERM, and nbclient
    # reports a killed kernel as exit code 1. So the exit code cannot tell an interruption
    # from a failure, but the system state can.
    if [ "$(system_state)" = "stopping" ]; then
      INTERRUPTED="the machine stopping (notebook exit code $rc)"
      exit 143
    fi
    write_status failed notebook_error "$n" "$last_notebook"
    STATUS_FINAL=1
    exit 1
  fi
done
write_status complete "" "$n" "$last_notebook"
STATUS_FINAL=1
QUEUED="$(queued_job_id)"
exit 0
