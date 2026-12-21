#!/usr/bin/env bash
# Boot script of the GPU machine. It runs as root at every boot (and when
# `gcp.sh run` calls google_metadata_script_runner on a running machine).
#
# It waits for the GPU, installs tmux and uv, checks out the pushed code, and then
# decides from the instance metadata and logs/job_status.json what to do:
#   wait    no job or no code pushed yet     -> shut down in 60 minutes
#   idle    this job is already finished     -> shut down in 60 minutes
#   start   a new job id                     -> write job_status.json, then as resume
#   resume  same job id, still running       -> cancel the shutdown, run the job in tmux
# main returns promptly: the job runs detached in the tmux session "job".
#
# Test hooks (all have defaults that are right on GCP):
#   NEP_METADATA_DIR          read metadata from files in this folder, not the metadata server
#   NEP_SHUTDOWN_CMD          default "shutdown -h now"
#   NEP_SHUTDOWN_LATER_CMD    default "shutdown -h +60"
#   NEP_SHUTDOWN_CANCEL_CMD   default "shutdown -c"
#   NEP_TMUX_CMD              default "tmux"
#   NEP_PYTHON_BIN            python for the JSON, default python3
#   NEP_UV_BIN                default /usr/local/bin/uv
#   NEP_LOCK_FILE             default /opt/nep/startup.lock (two boot scripts must not overlap)
#   NEP_FLOCK_CMD             default "flock"
set -euo pipefail

# The settings of gcp.env that the machine needs. This script does not source gcp.env
# (it runs before the pushed code is checked out), so these inline values are the ones
# always used. They must equal gcp.env, where the paths are named VM_* (a test checks
# this). A value already set in the environment wins; the tests rely on that.
NEP_REPO_DIR="${NEP_REPO_DIR:-/opt/nep/repo}"
NEP_BUNDLE="${NEP_BUNDLE:-/opt/nep/repo.bundle}"
NEP_STORAGE_ROOT="${NEP_STORAGE_ROOT:-/opt/nep/storage}"
NEP_LOCAL_ROOT="${NEP_LOCAL_ROOT:-/opt/nep/local}"
NEP_HF_HOME="${NEP_HF_HOME:-/opt/nep/hf-cache}"
NEP_MAX_EXECUTIONS="${NEP_MAX_EXECUTIONS:-40}"
NEP_UV_VERSION="${NEP_UV_VERSION:-0.9.28}"
NEP_PYTHON="${NEP_PYTHON:-3.11}"
NEP_UV_EXTRAS="${NEP_UV_EXTRAS:---extra hf --extra test}"

SHUTDOWN_CMD="${NEP_SHUTDOWN_CMD:-shutdown -h now}"
SHUTDOWN_LATER_CMD="${NEP_SHUTDOWN_LATER_CMD:-shutdown -h +60}"
SHUTDOWN_CANCEL_CMD="${NEP_SHUTDOWN_CANCEL_CMD:-shutdown -c}"
TMUX_CMD="${NEP_TMUX_CMD:-tmux}"
PYTHON_BIN="${NEP_PYTHON_BIN:-python3}"
UV_BIN="${NEP_UV_BIN:-/usr/local/bin/uv}"
LOCK_FILE="${NEP_LOCK_FILE:-/opt/nep/startup.lock}"
FLOCK_CMD="${NEP_FLOCK_CMD:-flock}"
JOB_STARTED=0         # 1 once tmux has started the job; the job's own run_job.sh then shuts down
SHUTDOWN_SCHEDULED=0  # 1 once this script has scheduled or run a shutdown itself

# Print the value of one instance metadata key, or nothing when the key is absent.
# Why files: tests cannot reach the metadata server. Why --max-time: this runs before
# any shutdown is scheduled, so a request that hangs would leave the GPU billing.
meta() {
  local key="$1"
  if [ -n "${NEP_METADATA_DIR:-}" ]; then
    if [ -f "$NEP_METADATA_DIR/$key" ]; then cat "$NEP_METADATA_DIR/$key"; fi
  else
    curl -sf --max-time 10 -H "Metadata-Flavor: Google" \
      "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$key" || true
  fi
}

# Print one word: wait, start, resume or idle (table in the header). A missing status
# file means a new job (start). A status file that cannot be parsed, or has no job_id,
# means idle: starting would pay for a GPU on a state nobody can read.
decide_action() {
  local job job_id status_file="$NEP_STORAGE_ROOT/logs/job_status.json"
  job="$(meta nep-job)"
  job_id="$(meta nep-job-id)"
  # Reasons go to stderr, which main sends to the boot log. stdout carries only the word.
  if [ -z "$job" ]; then echo "reason: no nep-job in metadata" >&2; echo wait; return 0; fi
  if [ ! -f "$NEP_BUNDLE" ]; then echo "reason: no code bundle at $NEP_BUNDLE" >&2; echo wait; return 0; fi
  if [ ! -f "$status_file" ]; then echo "reason: no job_status.json, new job" >&2; echo start; return 0; fi
  "$PYTHON_BIN" -c '
import json, sys
path, wanted_id = sys.argv[1:]
try:
    status = json.load(open(path))
    old_id = status["job_id"]
    state = status.get("state", "")
except Exception:
    old_id = None
if not old_id:
    # Unreadable, no job_id, or an empty job_id. Starting on a state nobody can read
    # would pay for a GPU, so stay idle and tell the user how to recover.
    print("reason: job_status.json is unreadable or has no job_id; to recover delete " + path +
          " over ssh, then run gcp.sh run again", file=sys.stderr)
    print("idle")
elif old_id != wanted_id:
    print("reason: new job id", file=sys.stderr)
    print("start")
elif state == "running":
    print("reason: same job id, still running", file=sys.stderr)
    print("resume")
else:
    # complete, failed, or a state we do not know: do not spend
    print("reason: this job id is already finished (state: " + str(state) + ")", file=sys.stderr)
    print("idle")
' "$status_file" "$job_id"
}

# True when the tmux session "job" exists. Why: a live job must not have its code
# replaced or its shutdown schedule changed by a second run of this script.
job_session_alive() {
  $TMUX_CMD has-session -t job 2>/dev/null
}

# Wait up to 10 minutes for the GPU driver, checking every 15 s. If it never comes, shut
# down now: a machine without a GPU only costs money. Each nvidia-smi call gets 60 s,
# because a hung call would otherwise stop the boot before any shutdown is scheduled.
# SECONDS counts real elapsed time, so slow calls count against the 10 minutes too.
wait_for_gpu() {
  SECONDS=0
  until timeout 60 nvidia-smi > /dev/null 2>&1; do
    if [ "$SECONDS" -ge 600 ]; then
      echo "$(date -u +%FT%TZ) no GPU after 10 minutes; shutting down"
      SHUTDOWN_SCHEDULED=1
      $SHUTDOWN_CMD || true
      exit 1
    fi
    sleep 15
  done
}

# Install tmux (apt) and the pinned uv, each only when missing, so reboots are fast.
# The lock timeout makes apt wait up to 5 minutes when another apt run (such as an
# automatic update at boot) holds the lock, instead of failing at once.
install_tools() {
  if ! command -v tmux > /dev/null 2>&1; then
    apt-get -o DPkg::Lock::Timeout=300 update -y
    apt-get -o DPkg::Lock::Timeout=300 install -y tmux
  fi
  if [ ! -x "$UV_BIN" ]; then
    curl -LsSf "https://astral.sh/uv/$NEP_UV_VERSION/install.sh" \
      | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
  fi
}

# Check out the pushed commit and install its locked dependencies. The commit comes
# from metadata, so the code is exactly what push-code bundled.
sync_code() {
  local commit
  commit="$(meta nep-commit)"
  [ -n "$commit" ] || { echo "metadata nep-commit is missing"; return 1; }
  if [ ! -d "$NEP_REPO_DIR/.git" ]; then
    git clone "$NEP_BUNDLE" "$NEP_REPO_DIR"
  else
    git -C "$NEP_REPO_DIR" fetch "$NEP_BUNDLE" HEAD
  fi
  git -C "$NEP_REPO_DIR" checkout --force "$commit"
  # Word splitting of NEP_UV_EXTRAS is intended: it holds several arguments.
  (cd "$NEP_REPO_DIR" && "$UV_BIN" sync --frozen --python "$NEP_PYTHON" $NEP_UV_EXTRAS)
}

# Write logs/job_status.json for a new job. Atomic (temporary file, chmod 644, mv) and
# world-readable, because gcp.sh status reads it over ssh as another user.
write_start_status() {
  local logs="$NEP_STORAGE_ROOT/logs" tmp
  tmp="$(mktemp "$logs/.job_status.XXXXXX")"
  "$PYTHON_BIN" -c '
import json, sys
job_id, job, family = sys.argv[1:]
print(json.dumps({"job_id": job_id, "job": job, "family": family, "state": "running"}, indent=2))
' "$(meta nep-job-id)" "$(meta nep-job)" "$(meta nep-family)" > "$tmp"
  chmod 644 "$tmp"
  mv "$tmp" "$logs/job_status.json"
}

# Cancel any pending shutdown and start run_job.sh detached in tmux session "job".
# NEP_TRAINING_STOPPED comes from metadata; an absent key means 0.
start_job_in_tmux() {
  local job family stopped
  job="$(meta nep-job)"
  family="$(meta nep-family)"
  stopped="$(meta nep-training-stopped)"
  stopped="${stopped:-0}"
  $SHUTDOWN_CANCEL_CMD || true  # nothing scheduled may exit non-zero
  # Only a successful new-session counts as started; set -e stops here otherwise.
  # 9>&- keeps the lock descriptor away from the tmux server, which would hold the lock
  # for the whole job and block every later boot-script run.
  $TMUX_CMD new-session -d -s job "env NEP_STORAGE_ROOT=$NEP_STORAGE_ROOT NEP_LOCAL_ROOT=$NEP_LOCAL_ROOT NEP_FAMILY=$family NEP_PLATFORM=gcp NEP_TRAINING_STOPPED=$stopped NEP_MAX_EXECUTIONS=$NEP_MAX_EXECUTIONS HF_HOME=$NEP_HF_HOME NEP_REPO=$NEP_REPO_DIR bash $NEP_REPO_DIR/training/gcp/run_job.sh $job $family" 9>&-
  JOB_STARTED=1
}

# Fail unless the metadata names a known job, family and training-stopped flag (0 or 1). Why: both go into a shell
# command string for tmux, so unchecked values could run anything.
validate_job() {
  local job family stopped
  job="$(meta nep-job)"
  family="$(meta nep-family)"
  # The lists train|score and qwen|deepseek are also in gcp.sh (cmd_run) and run_job.sh (train|score).
  case "$job" in train|score) ;; *) echo "bad nep-job: '$job'"; return 1 ;; esac
  case "$family" in qwen|deepseek) ;; *) echo "bad nep-family: '$family'"; return 1 ;; esac
  stopped="$(meta nep-training-stopped)"
  case "${stopped:-0}" in 0|1) ;; *) echo "bad nep-training-stopped: '$stopped'"; return 1 ;; esac
}

# Runs on every exit of main except the "job still running" return. If the job was not
# started and no shutdown was scheduled, schedule one: a failed boot must not bill for 36 h.
on_main_exit() {
  local rc=$?
  trap - EXIT  # guard against running twice
  set +e
  if [ "$JOB_STARTED" -eq 0 ] && [ "$SHUTDOWN_SCHEDULED" -eq 0 ]; then
    echo "$(date -u +%FT%TZ) exit code $rc before the job started; shutting down in 60 minutes"
    $SHUTDOWN_LATER_CMD || true
  fi
  exit "$rc"
}

main() {
  # First, so that even a failing lock step below leaves a shutdown scheduled.
  trap on_main_exit EXIT
  mkdir -p "$NEP_STORAGE_ROOT/logs"
  exec > >(tee -a "$NEP_STORAGE_ROOT/logs/boot-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1

  # A second boot script (for example gcp.sh run during a slow first boot) waits here.
  mkdir -p "$(dirname "$LOCK_FILE")"
  exec 9> "$LOCK_FILE"
  $FLOCK_CMD 9

  if job_session_alive; then
    echo "$(date -u +%FT%TZ) a job is still running; nothing to do"
    trap - EXIT  # this path must schedule nothing
    return 0
  fi
  wait_for_gpu
  # Plain statements, not `if ! { ...; }`: inside a condition bash ignores set -e in
  # the called functions, and a failed step would be hidden.
  install_tools
  if [ -f "$NEP_BUNDLE" ]; then sync_code; fi

  local action
  action="$(decide_action)"
  echo "$(date -u +%FT%TZ) action: $action"
  case "$action" in
    wait|idle)
      SHUTDOWN_SCHEDULED=1
      $SHUTDOWN_LATER_CMD || true ;;
    start)
      validate_job
      write_start_status
      start_job_in_tmux ;;
    resume)
      validate_job
      start_job_in_tmux ;;
    *)
      echo "unexpected action: '$action'"
      return 1 ;;
  esac
}

# Run main unless this file is sourced (the tests source it). Without a source file, as
# with `bash -c "<script text>"`, BASH_SOURCE is empty and main must still run.
if [[ "${BASH_SOURCE[0]:-$0}" == "$0" ]]; then
  main
fi
