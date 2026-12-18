#!/usr/bin/env bash
# Local control of the one GPU machine that runs the training notebooks.
# Run from Git Bash. Settings are in gcp.env. See the usage text below.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The startup script path in `create` is relative to the repository root.
cd "$HERE/../.."
source "$HERE/gcp.env"

# GCLOUD can be replaced by a stub in tests. It is not quoted where used,
# so it must not contain spaces.
GC="${GCLOUD:-gcloud}"
DRY_RUN="${GCP_DRY_RUN:-0}"

usage() {
  cat >&2 <<'USAGE'
usage:
  gcp.sh check
  gcp.sh budget
  gcp.sh create|start|stop|delete <t4|l4>
  gcp.sh push-code <gpu>
  gcp.sh push-data <gpu> <src> <dest>
  gcp.sh run <gpu> <train|score> <qwen|deepseek>
  gcp.sh status <gpu>
  gcp.sh pull <gpu> <folder> [--with-checkpoints]
USAGE
  exit 2
}

# Print a command that changes something, then run it unless GCP_DRY_RUN=1.
# The printout goes to stdout so a dry run shows exactly what would happen.
run_cmd() {
  echo "+ gcloud $*"
  if [ "$DRY_RUN" != "1" ]; then
    $GC "$@"
  fi
}

# Print and run a read-only command, also in a dry run, because later steps
# need its answer. The printout goes to stderr so stdout stays the answer.
query() {
  echo "+ gcloud $*" >&2
  $GC "$@"
}

# Machine name for a GPU kind: nep-t4 or nep-l4.
vm_name() {
  echo "nep-$1"
}

# Zone of the named machine, or nothing if it does not exist.
vm_zone() {
  query compute instances list --filter="name=$1" --format="value(zone.basename())"
}

# Zone of a machine that must exist. Stops with an error if it does not, so no
# command is ever sent with an empty --zone.
require_zone() {
  local zone
  zone="$(vm_zone "$1")"
  if [ -z "$zone" ]; then
    echo "no such machine: $1" >&2
    exit 1
  fi
  echo "$zone"
}

# Status of the named machine (RUNNING, TERMINATED, ...).
vm_status() {
  local zone
  zone="$(require_zone "$1")"
  query compute instances describe "$1" --zone "$zone" --format="value(status)"
}

# Make sure the machine is running and accepts ssh. Starts it if stopped, then
# waits up to 5 minutes, because ssh needs the boot to finish.
ensure_running() {
  local name="$1" zone status
  zone="$(require_zone "$name")"
  status="$(vm_status "$name")"
  if [ "$status" != "RUNNING" ]; then
    run_cmd compute instances start "$name" --zone "$zone"
  fi
  echo "+ gcloud compute ssh $name --zone $zone -- true"
  if [ "$DRY_RUN" = "1" ]; then
    return 0
  fi
  # SECONDS counts real elapsed time, so slow ssh attempts also count.
  SECONDS=0
  until $GC compute ssh "$name" --zone "$zone" -- true; do
    if [ "$SECONDS" -ge 300 ]; then
      echo "$name did not accept ssh within 5 minutes" >&2
      return 1
    fi
    sleep 10
  done
}

# Set GPU, NAME, ZONES, MACHINE and ACCELERATOR for the chosen GPU kind.
# Exits with the usage text for anything but t4 or l4.
select_gpu() {
  GPU="${1:-}"
  case "$GPU" in
    t4) ZONES="$NEP_ZONES_T4"; MACHINE="$NEP_MACHINE_T4"; ACCELERATOR="$NEP_ACCELERATOR_T4" ;;
    l4) ZONES="$NEP_ZONES_L4"; MACHINE="$NEP_MACHINE_L4"; ACCELERATOR="$NEP_ACCELERATOR_L4" ;;
    *) usage ;;
  esac
  NAME="$(vm_name "$GPU")"
}

# Show what the project allows before the first create: project, quotas in
# every region we may use, existing machines, and current image families.
cmd_check() {
  echo "project: $(query config get-value project)"
  run_cmd services enable compute.googleapis.com
  query compute project-info describe --flatten=quotas \
    --filter="quotas.metric=GPUS_ALL_REGIONS" --format="table(quotas.metric,quotas.usage,quotas.limit)"
  local region
  for region in $(for z in $NEP_ZONES_T4 $NEP_ZONES_L4; do echo "${z%-*}"; done | sort -u); do
    query compute regions describe "$region" --flatten=quotas \
      --filter="quotas.metric=NVIDIA_T4_GPUS OR quotas.metric=NVIDIA_L4_GPUS" \
      --format="table(name,quotas.metric,quotas.usage,quotas.limit)"
  done
  query compute instances list --filter="name~^nep-"
  echo "PyTorch CUDA 12 image families (pin one as NEP_IMAGE_FAMILY in gcp.env):"
  query compute images list --project deeplearning-platform-release --no-standard-images \
    --filter="family~pytorch AND family~cu12" --format="value(family)" | sort -u
}

# Create the machine in the first zone that has stock. Only a stockout moves on
# to the next zone; any other error stops, so a real problem is not hidden.
cmd_create() {
  select_gpu "${1:-}"
  if [ -z "$NEP_IMAGE_FAMILY" ]; then
    echo "NEP_IMAGE_FAMILY is empty. Run gcp.sh check, then pin a family in gcp.env." >&2
    exit 1
  fi
  # One machine at a time: the project has a quota of one GPU.
  # Assign first: set -e then stops on a failing gcloud, instead of the
  # guard passing because an empty answer looks like "nothing running".
  local running existing
  running="$(query compute instances list --filter="name~^nep- AND status=RUNNING" --format="value(name)")"
  if [ -n "$running" ]; then
    echo "another nep machine is running; stop it first" >&2
    exit 1
  fi
  existing="$(vm_zone "$NAME")"
  if [ -n "$existing" ]; then
    echo "$NAME already exists" >&2
    exit 1
  fi
  local image zone out
  image="$(query compute images describe-from-family "$NEP_IMAGE_FAMILY" \
    --project "$NEP_IMAGE_PROJECT" --format="value(name)")"
  local accel=()
  if [ -n "$ACCELERATOR" ]; then
    accel=(--accelerator "$ACCELERATOR")
  fi
  for zone in $ZONES; do
    local create_args=(compute instances create "$NAME" --zone "$zone" --machine-type "$MACHINE"
      "${accel[@]}"
      --maintenance-policy=TERMINATE --restart-on-failure
      --image="$image" --image-project="$NEP_IMAGE_PROJECT"
      --boot-disk-size="${NEP_DISK_GB}GB" --boot-disk-type="$NEP_DISK_TYPE"
      --max-run-duration="$NEP_MAX_RUN_DURATION" --instance-termination-action=STOP
      --metadata=install-nvidia-driver=True
      --metadata-from-file=startup-script=training/gcp/startup.sh
      --labels=nep-image="$image")
    # Print before running, as run_cmd does; the output is captured to find a stockout.
    echo "+ gcloud ${create_args[*]}"
    if [ "$DRY_RUN" = "1" ]; then
      return 0
    fi
    if out="$($GC "${create_args[@]}" 2>&1)"; then
      echo "$out"
      return 0
    fi
    echo "$out" >&2
    if ! grep -qiE 'ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|stockout' <<<"$out"; then
      exit 1
    fi
    echo "no stock in $zone, trying the next zone" >&2
  done
  echo "no zone had stock" >&2
  exit 1
}

# Start a stopped machine.
cmd_start() {
  select_gpu "${1:-}"
  local zone
  zone="$(require_zone "$NAME")"
  run_cmd compute instances start "$NAME" --zone "$zone"
}

# Stop the machine. The disk stays, so data and the code survive.
cmd_stop() {
  select_gpu "${1:-}"
  local zone
  zone="$(require_zone "$NAME")"
  run_cmd compute instances stop "$NAME" --zone "$zone"
}

# Delete the machine and its disk. `instances delete` asks for confirmation itself.
cmd_delete() {
  select_gpu "${1:-}"
  local zone
  zone="$(require_zone "$NAME")"
  echo "pull the results first: gcp.sh pull $GPU <folder>"
  run_cmd compute instances delete "$NAME" --zone "$zone"
}

# Commands added in later tasks.
not_implemented() {
  echo "not implemented" >&2
  exit 2
}

main() {
  local command="${1:-}"
  [ "$#" -gt 0 ] && shift
  case "$command" in
    check) cmd_check ;;
    create) cmd_create "$@" ;;
    start) cmd_start "$@" ;;
    stop) cmd_stop "$@" ;;
    delete) cmd_delete "$@" ;;
    budget|push-code|push-data|run|status|pull) not_implemented ;;
    *) usage ;;
  esac
}

main "$@"
