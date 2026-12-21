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
  gcp.sh run <gpu> <train|score> <qwen|deepseek> [--stopped]   (--stopped: train only, GPU budget exhausted)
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
# On Windows gcloud ends lines with \r\n. The \r would stay inside the names of a
# list, and no comparison would match, so it is removed here. pipefail keeps a failure.
query() {
  echo "+ gcloud $*" >&2
  $GC "$@" | tr -d '\r'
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

# Make sure a region has a NAT gateway. The machine has no public IP (some organizations
# forbid them), so without a NAT it could not download the code's packages or the model.
# The NAT only lets connections out; ssh comes in through Google's IAP tunnel.
ensure_nat() {
  local region="$1" regions
  regions="$(query compute routers list --filter="name=nep-router" --format="value(region.basename())")"
  if grep -qx "$region" <<<"$regions"; then
    return 0
  fi
  run_cmd compute routers create nep-router --region "$region" --network default
  run_cmd compute routers nats create nep-nat --router nep-router --region "$region" \
    --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
}

# Delete the NAT of every region that has no nep machine: each has an hourly cost.
# `create` leaves one behind in every region it passed through without finding stock.
delete_unused_nats() {
  local zones zone region regions used=""
  zones="$(query compute instances list --filter="name~^nep-" --format="value(zone.basename())")"
  for zone in $zones; do
    used+=" ${zone%-*} "
  done
  regions="$(query compute routers list --filter="name=nep-router" --format="value(region.basename())")"
  for region in $regions; do
    if [[ "$used" != *" $region "* ]]; then
      run_cmd compute routers delete nep-router --region "$region" --quiet
    fi
  done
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
  echo "+ gcloud compute ssh $name --zone $zone --tunnel-through-iap --command true"
  if [ "$DRY_RUN" = "1" ]; then
    return 0
  fi
  # SECONDS counts real elapsed time, so slow ssh attempts also count.
  SECONDS=0
  # --command, not `-- true`: without it, gcloud on Windows opens a PuTTY window and waits for it.
  until $GC compute ssh "$name" --zone "$zone" --tunnel-through-iap --command true; do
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
# `describe` has no --filter, so grep picks the GPU lines out of all quotas.
# Quota lines read: [region,]metric,usage,limit.
cmd_check() {
  echo "project: $(query config get-value project)"
  run_cmd services enable compute.googleapis.com iap.googleapis.com
  local region quotas
  quotas="$(query compute project-info describe --flatten="quotas[]" \
    --format="csv[no-heading](quotas.metric,quotas.usage,quotas.limit)")"
  grep '^GPUS_ALL_REGIONS,' <<<"$quotas" || echo "no GPUS_ALL_REGIONS quota listed"
  for region in $(for z in $NEP_ZONES_T4 $NEP_ZONES_L4; do echo "${z%-*}"; done | sort -u); do
    quotas="$(query compute regions describe "$region" --flatten="quotas[]" \
      --format="csv[no-heading](name,quotas.metric,quotas.usage,quotas.limit)")"
    grep -E ',NVIDIA_(T4|L4)_GPUS,' <<<"$quotas" || echo "$region: no T4 or L4 quota listed"
  done
  query compute instances list --filter="name~^nep-"
  echo "image families with their driver version (NEP_IMAGE_FAMILY in gcp.env needs nvidia-580 or newer):"
  query compute images list --project "$NEP_IMAGE_PROJECT" --no-standard-images \
    --filter="family~nvidia-" --format="value(family)" | sort -u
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
    ensure_nat "${zone%-*}"  # before the machine, whose first boot downloads tools
    # ${accel[@]+...}: bash 3.2 (macOS) stops on an empty array under set -u otherwise.
    local create_args=(compute instances create "$NAME" --zone "$zone" --machine-type "$MACHINE"
      ${accel[@]+"${accel[@]}"}
      --no-address --maintenance-policy=TERMINATE --restart-on-failure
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
      delete_unused_nats
      return 0
    fi
    echo "$out" >&2
    if ! grep -qiE 'ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|stockout' <<<"$out"; then
      exit 1
    fi
    echo "no stock in $zone, trying the next zone" >&2
  done
  delete_unused_nats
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

# Delete the machine and its disk, then the NAT that served it.
# `instances delete` asks for confirmation itself.
cmd_delete() {
  select_gpu "${1:-}"
  local zone
  zone="$(require_zone "$NAME")"
  echo "pull the results first: gcp.sh pull $GPU <folder>"
  run_cmd compute instances delete "$NAME" --zone "$zone"
  delete_unused_nats
}

# Print a command that runs on this computer, then run it unless GCP_DRY_RUN=1.
run_local() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

# Send the committed code to the machine as a git bundle and record the commit
# in the metadata, so the boot script knows which commit to check out. A dirty
# tree is refused: the bundle holds commits only, so uncommitted edits would
# silently not arrive, and the run's recorded commit would not match its code.
cmd_push_code() {
  select_gpu "${1:-}"
  local dirty sha zone
  dirty="$(git status --porcelain --untracked-files=no)"
  if [ -n "$dirty" ]; then
    echo "uncommitted changes to tracked files; commit them first:" >&2
    echo "$dirty" >&2
    exit 1
  fi
  sha="$(git rev-parse HEAD)"
  mkdir -p data/.gcp
  run_local git bundle create data/.gcp/repo.bundle HEAD
  ensure_running "$NAME"
  zone="$(require_zone "$NAME")"
  run_cmd compute scp data/.gcp/repo.bundle "$NAME:/tmp/nep-repo.bundle" --zone "$zone" --tunnel-through-iap
  run_cmd compute ssh "$NAME" --zone "$zone" --tunnel-through-iap \
    --command "sudo mkdir -p ${VM_BUNDLE%/*} && sudo mv /tmp/nep-repo.bundle $VM_BUNDLE"
  run_cmd compute instances add-metadata "$NAME" --zone "$zone" \
    --metadata "nep-commit=$sha" --metadata-from-file startup-script=training/gcp/startup.sh
}

# Copy a local folder into the storage root on the machine. The destination is
# checked first, so a bad path cannot write outside the storage root, and its
# characters are limited because it is placed inside a remote shell command.
cmd_push_data() {
  select_gpu "${1:-}"
  local src="${2:-}" dest="${3:-}" zone
  if [ ! -d "$src" ]; then
    echo "source folder not found: $src" >&2
    exit 2
  fi
  case "/$dest/" in
    //*|*/../*|*/./*|*//*) echo "dest must be a relative path without .. : $dest" >&2; exit 2 ;;
  esac
  if [ -z "$dest" ] || [[ "$dest" =~ [^A-Za-z0-9._/-] ]]; then
    echo "dest must be a non-empty relative path of letters, digits, . _ - /: $dest" >&2
    exit 2
  fi
  mkdir -p data/.gcp
  run_local tar -czf data/.gcp/push.tgz -C "$src" .
  ensure_running "$NAME"
  zone="$(require_zone "$NAME")"
  run_cmd compute scp data/.gcp/push.tgz "$NAME:/tmp/nep-push.tgz" --zone "$zone" --tunnel-through-iap
  run_cmd compute ssh "$NAME" --zone "$zone" --tunnel-through-iap \
    --command "sudo mkdir -p $VM_STORAGE_ROOT/$dest && sudo tar -xzf /tmp/nep-push.tgz --no-same-owner -C $VM_STORAGE_ROOT/$dest"
}

# Start a train or score job: write the job to the metadata, then run the boot
# script, which reads it. A stopped machine runs the boot script by starting;
# a running one is told to run it again. nep-training-stopped is always
# written (1 or 0), so the flag of an earlier run never carries over.
cmd_run() {
  select_gpu "${1:-}"
  local job="${2:-}" family="${3:-}" extra="${4:-}" stopped=0
  # The lists train|score and qwen|deepseek are also in startup.sh (validate_job) and run_job.sh (train|score).
  case "$job" in train|score) ;; *) usage ;; esac
  # Only the two families of the experiment, and each must have its config.
  case "$family" in qwen|deepseek) ;; *) echo "family must be qwen or deepseek: $family" >&2; exit 2 ;; esac
  if [ ! -f "training/configs/$family.yaml" ]; then
    echo "no config training/configs/$family.yaml" >&2
    exit 2
  fi
  case "$extra" in
    "") ;;
    --stopped)
      if [ "$job" != "train" ]; then
        echo "--stopped applies to a train job only" >&2
        exit 2
      fi
      stopped=1 ;;
    *) usage ;;
  esac
  local zone job_id status
  zone="$(require_zone "$NAME")"
  job_id="$(date -u +%Y%m%dT%H%M%SZ)"
  run_cmd compute instances add-metadata "$NAME" --zone "$zone" \
    --metadata "nep-job=$job,nep-family=$family,nep-job-id=$job_id,nep-training-stopped=$stopped"
  status="$(vm_status "$NAME")"
  if [ "$status" = "RUNNING" ]; then
    # The boot script leaves a live job alone (it never swaps code under it).
    echo "note: a job that is still running keeps running; the new job starts at the next boot after it ends" >&2
    run_cmd compute ssh "$NAME" --zone "$zone" --tunnel-through-iap --command "sudo google_metadata_script_runner startup"
  else
    run_cmd compute instances start "$NAME" --zone "$zone"
  fi
}

# Show the machine status and, if it runs, how the job is doing, in one ssh.
# job_status.json and the run_job-*.log files are written by run_job.sh into
# the logs folder of the storage root. The remote command has no inner quotes,
# so it passes unchanged through the ssh client on Windows. Before the first job
# there is no log, and tail without a file would wait on the ssh session's input.
cmd_status() {
  select_gpu "${1:-}"
  local zone status
  zone="$(require_zone "$NAME")"
  status="$(vm_status "$NAME")"
  echo "$NAME: $status"
  if [ "$status" != "RUNNING" ]; then
    return 0
  fi
  local remote="cd $VM_STORAGE_ROOT"
  remote+='; cat logs/job_status.json; echo'
  remote+='; if ls logs/run_job-*.log >/dev/null 2>&1; then tail -n 20 $(ls -t logs/run_job-*.log | head -n 1); else echo no job log yet; fi'
  remote+='; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv'
  remote+='; echo finished runs: $(ls -d */runs/*/finished.json 2>/dev/null | wc -l)'
  remote+='; echo scored folders: $(ls -d */scoring/scored/*/* 2>/dev/null | wc -l)'
  run_cmd compute ssh "$NAME" --zone "$zone" --tunnel-through-iap --command "$remote"
}

# Copy the storage root of the machine into a local folder that git ignores,
# so no code text and no data can be committed by accident. Checkpoints are
# large and skipped unless asked for.
cmd_pull() {
  select_gpu "${1:-}"
  local folder="${2:-}" with_checkpoints="${3:-}" zone
  if [ -z "$folder" ]; then
    usage
  fi
  if ! git check-ignore -q "$folder"; then
    echo "$folder is not ignored by git; pull into an ignored folder (such as data/...)" >&2
    exit 1
  fi
  local exclude=""
  case "$with_checkpoints" in
    "") exclude="'--exclude=checkpoint-*'" ;;  # quoted, so the remote shell does not expand it
    --with-checkpoints) ;;
    *) usage ;;
  esac
  ensure_running "$NAME"
  zone="$(require_zone "$NAME")"
  mkdir -p data/.gcp
  # tar exits 1 when a file changed while it was read, as happens during a live
  # job. That is acceptable, so 0 and 1 count as success, and chmod always runs.
  local remote="sudo tar -czf /tmp/nep-pull.tgz -C $VM_STORAGE_ROOT $exclude ."
  remote+='; rc=$?; sudo chmod 644 /tmp/nep-pull.tgz; [ $rc -le 1 ]'
  run_cmd compute ssh "$NAME" --zone "$zone" --tunnel-through-iap --command "$remote"
  run_cmd compute scp "$NAME:/tmp/nep-pull.tgz" data/.gcp/pull.tgz --zone "$zone" --tunnel-through-iap
  run_local mkdir -p "$folder"
  run_local tar -xzf data/.gcp/pull.tgz -C "$folder"
}

# Print how to create the budget by hand and stop. Used whenever a budget step
# fails, because the account may simply not allow API budgets (spec 6.5). The
# values come from gcp.env, so the steps match what the command would create.
print_budget_steps() {
  cat >&2 <<STEPS
The budget could not be set up by this command. Create it by hand in the console:
  Billing -> Budgets & alerts -> Create budget
  name: $NEP_BUDGET_NAME; scope: this project only; amount: $NEP_BUDGET_AMOUNT
  alert thresholds (fractions of the budget): $NEP_BUDGET_THRESHOLDS
  untick the credits, so the alerts count spending before credits
STEPS
  exit 1
}

# Create, once, a budget with alerts on the billing account of the active
# project. The project and account are read from gcloud and only printed, never
# written to a file. Credits are excluded from the discount, so the credit does
# not hide spending from the alerts. If any step fails (for example because the
# account does not allow a budget), gcloud's error is shown and the console
# steps are printed instead.
cmd_budget() {
  local project number account existing rules=() t
  project="$(query config get-value project)"
  if [ -z "$project" ]; then
    echo "no active project; run: gcloud config set project <project>" >&2
    exit 1
  fi
  # The Budget API wants the project number, not the project ID, in --filter-projects.
  number="$(query projects describe "$project" --format="value(projectNumber)")" || print_budget_steps
  account="$(query billing projects describe "$project" --format="value(billingAccountName)")" || print_budget_steps
  account="${account#billingAccounts/}"
  if [ -z "$account" ] || [ -z "$number" ]; then
    echo "the project has no billing account or no project number" >&2
    exit 1
  fi
  echo "project: $project, billing account: $account"
  run_cmd services enable billingbudgets.googleapis.com || print_budget_steps
  existing="$(query billing budgets list --billing-account="$account" \
    --filter="displayName=$NEP_BUDGET_NAME" --format="value(name)")" || print_budget_steps
  if [ -n "$existing" ]; then
    echo "budget exists"
    return 0
  fi
  for t in $NEP_BUDGET_THRESHOLDS; do
    rules+=("--threshold-rule=percent=$t")
  done
  run_cmd billing budgets create --billing-account="$account" \
    --display-name="$NEP_BUDGET_NAME" --budget-amount="$NEP_BUDGET_AMOUNT" \
    "${rules[@]}" --filter-projects="projects/$number" \
    --credit-types-treatment=exclude-all-credits || print_budget_steps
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
    push-code) cmd_push_code "$@" ;;
    push-data) cmd_push_data "$@" ;;
    run) cmd_run "$@" ;;
    status) cmd_status "$@" ;;
    pull) cmd_pull "$@" ;;
    budget) cmd_budget ;;
    *) usage ;;
  esac
}

main "$@"
