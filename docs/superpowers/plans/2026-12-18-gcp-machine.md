# GCP machine for training and scoring — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One `gcloud`-based script on the user's machine creates, feeds, starts, watches, empties and deletes one GPU virtual machine. A boot script on the machine runs `02_train` or `03_score` unattended, resumes after any restart, and shuts down when the job ends or fails.

**Architecture:** There are four files in `training/gcp/`:
- `gcp.env` holds the settings;
- `gcp.sh` has one bash function per command and runs locally;
- `startup.sh` runs as root at every boot and decides from metadata and `job_status.json` whether to start, resume or idle;
- `run_job.sh` runs inside `tmux` and executes the job's notebook until its completion file exists.

The code travels as a `git bundle`, so the machine never needs git credentials.

**Tech Stack:** bash, Google Cloud SDK (`gcloud`, installed locally as SDK 558), Deep Learning VM PyTorch image, uv 0.9.28, tmux, pytest for the script tests.

**Spec:** `docs/superpowers/specs/2026-12-18-sft-training-target-design.md`, §3 (credit plan and rules) and §6.5 (the machine). Execute after Task 1 of `docs/superpowers/plans/2026-12-18-sft-training.md` (the merge). This plan does not depend on the other training tasks: its tests stub the notebook runner.

## Global Constraints

- No project ID, billing account or other identifier in any file. `gcp.sh` reads them from the active `gcloud` configuration at run time.
- No code text in git. Pulled folders must be ignored by git; `pull` refuses one that is not.
- Every `gcp.sh` command prints each `gcloud` command before running it. With `GCP_DRY_RUN=1` it only prints.
- `gcloud` is called through `${GCLOUD:-gcloud}`, so tests can substitute a stub.
- One machine at a time (`GPUS_ALL_REGIONS = 1`). Machines are named `nep-t4` and `nep-l4`.
- On demand only, never Spot. `--maintenance-policy=TERMINATE`, automatic restart on, and `--max-run-duration=36h` with `--instance-termination-action=STOP`.
- **Paths on the machine:**

  | Path | Holds |
  |---|---|
  | `/opt/nep/repo` | the code |
  | `/opt/nep/repo.bundle` | the last pushed bundle |
  | `/opt/nep/storage` | the storage root (`NEP_STORAGE_ROOT`) |
  | `/opt/nep/local` | `NEP_LOCAL_ROOT` |
  | `/opt/nep/hf-cache` | `HF_HOME` |
  | `/opt/nep/storage/logs` | the logs |

- **Metadata keys:**
  - `nep-commit`;
  - `nep-job` (`train` or `score`);
  - `nep-family` (`qwen` or `deepseek`);
  - `nep-job-id` (a UTC timestamp set by `run`);
  - `startup-script`;
  - `install-nvidia-driver=True`.
- **Local temporary files** go in `data/.gcp/`, which git ignores, never `/tmp`. Git Bash and `gcloud.cmd` disagree on what `/tmp` means.
- **Script style:** `set -euo pipefail`; one function per command; a comment on each function saying what it does and why; no attribution lines.
- **Tests** live in `tests/unit/test_gcp_scripts.py`:
  - they run the scripts with bash through `subprocess`;
  - the test finds bash with `shutil.which("bash")` on Linux, and `C:/Program Files/Git/bin/bash.exe` on Windows, and skips if neither exists. This avoids WSL's bash;
  - they make no cloud calls.

## Review Focus

1. **A start that is only meant for `pull`, after the job has finished.** Expected: the job is not run again; the machine schedules a shutdown in 60 minutes and stays reachable for `pull`. Pinned by `test_decide_idle_after_complete` (Task 4).
2. **A `run` after a failed job, with a fix pushed.** Expected: the new job ID starts the job, though `job_status.json` still says `failed`. Pinned by `test_decide_start_on_new_job_id` (Task 4).
3. **A zone out of stock.** Expected: `create` tries the next zone; any other error stops at once and shows the error. Pinned by `test_create_falls_back_on_stockout_only` (Task 1).
4. **A notebook that ends cleanly without its completion file, again and again.** Expected: `run_job.sh` stops after `NEP_MAX_EXECUTIONS`, writes `failed` with reason `no_progress`, and shuts down. Pinned by `test_run_job_stops_without_progress` (Task 3).
5. **`pull` into a folder that git would commit.** Expected: refused before any cloud call. Pinned by `test_pull_refuses_tracked_folder` (Task 2).

---

### Task 1: Settings, test harness and the machine commands

**Files:**
- Create: `training/gcp/gcp.env`, `training/gcp/gcp.sh`
- Test: `tests/unit/test_gcp_scripts.py`

**Interfaces:**
- **`gcp.env` variables:**

  | Variable | Value |
  |---|---|
  | `NEP_ZONES_T4` | the builder's list, from `check`; start with `us-central1-a us-central1-b us-central1-c us-central1-f us-east1-c us-east1-d us-west1-a us-west1-b` |
  | `NEP_ZONES_L4` | start with `us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east4-a us-west1-a us-west1-b` |
  | `NEP_MACHINE_T4` | `n1-standard-4` |
  | `NEP_ACCELERATOR_T4` | `type=nvidia-tesla-t4,count=1` |
  | `NEP_MACHINE_L4` | `g2-standard-4` |
  | `NEP_ACCELERATOR_L4` | empty: the L4 is built in |
  | `NEP_IMAGE_PROJECT` | `deeplearning-platform-release` |
  | `NEP_IMAGE_FAMILY` | the builder pins a current PyTorch / CUDA 12 family from `gcloud compute images list --project deeplearning-platform-release` |
  | `NEP_DISK_GB` | `100` |
  | `NEP_DISK_TYPE` | `pd-balanced` |
  | `NEP_MAX_RUN_DURATION` | `36h` |
  | `NEP_MAX_EXECUTIONS` | `40` |
  | `NEP_BUDGET_NAME` | `nep-gpu` |
  | `NEP_BUDGET_AMOUNT` | `100USD` |
  | `NEP_BUDGET_THRESHOLDS` | `"0.5 0.8"` |
  | `NEP_UV_VERSION` | `0.9.28` |
  | `NEP_PYTHON` | `3.11` |
  | `NEP_UV_EXTRAS` | `"--extra hf --extra test"` (the `test` extra carries `nbclient` and `ipykernel`) |

  It also sets the machine paths of Global Constraints.
- **`gcp.sh` usage:**

  ```
  gcp.sh check
  gcp.sh budget
  gcp.sh create|start|stop|delete <t4|l4>
  gcp.sh push-code <gpu>
  gcp.sh push-data <gpu> <src> <dest>
  gcp.sh run <gpu> <train|score> <qwen|deepseek>
  gcp.sh status <gpu>
  gcp.sh pull <gpu> <folder> [--with-checkpoints]
  ```

  An unknown command or GPU prints the usage and exits 2.
- **Helpers in `gcp.sh`:**
  - `run_cmd`: prints `+ <command>`, then runs it unless `GCP_DRY_RUN=1`;
  - `vm_name <gpu>`;
  - `vm_zone <name>`: from `instances list --filter="name=<name>" --format="value(zone.basename())"`, empty when absent;
  - `vm_status <name>`;
  - `ensure_running <name>`: starts the machine if it is stopped, then waits until `ssh -- true` succeeds, for up to 5 minutes.
- **`check`:**
  1. prints `gcloud config get-value project`;
  2. `services enable compute.googleapis.com`;
  3. the project quota `GPUS_ALL_REGIONS`;
  4. for each region in either zone list, its `NVIDIA_T4_GPUS` and `NVIDIA_L4_GPUS` quotas;
  5. `instances list --filter="name~^nep-"`.
- **`create <gpu>`:**
  1. Refuses, exiting 1, if `instances list --filter="name~^nep- AND status=RUNNING"` is non-empty, or if the machine already exists.
  2. Resolves the image with `images describe-from-family`.
  3. For each zone in order, runs:

     ```
     instances create <name> --zone <z> --machine-type <m> [--accelerator <a>]
       --maintenance-policy=TERMINATE --restart-on-failure
       --image=<resolved> --image-project=<project>
       --boot-disk-size=<N>GB --boot-disk-type=<type>
       --max-run-duration=36h --instance-termination-action=STOP
       --metadata=install-nvidia-driver=True
       --metadata-from-file=startup-script=training/gcp/startup.sh
       --labels=nep-image=<resolved>
     ```

     - On an error whose text holds `ZONE_RESOURCE_POOL_EXHAUSTED`, `does not have enough resources` or `stockout`, it moves to the next zone.
     - Any other error prints and exits 1.
     - In dry-run mode it prints the first zone's command and stops.
- **`start`, `stop`, `delete <gpu>`:** `delete` first prints "pull the results first: gcp.sh pull <gpu> <folder>", then calls `instances delete`, which asks for confirmation itself.

- [ ] **Step 1: Write the failing tests**

  The harness:
  - `bash_path()`;
  - `run_gcp(args, env, cwd=REPO) -> CompletedProcess`;
  - a stub `gcloud` written to `tmp_path/bin/gcloud`. It appends `"$*"` to `$STUB_LOG` and answers from files: `$STUB_DIR/list` is printed for `instances list`, and `$STUB_DIR/create_err_<zone>` makes `create` in that zone print the file to stderr and exit 1.

  ```python
  def test_scripts_parse():              # bash -n on gcp.sh, startup.sh, run_job.sh (the latter two exist after Tasks 3-4;
      ...                                # parametrize and skip a missing file until then)
  def test_usage_on_unknown_command(): assert run_gcp(["frobnicate"]).returncode == 2
  def test_create_dry_run_command(tmp_path):
      out = run_gcp(["create", "t4"], env={"GCP_DRY_RUN": "1", ...}).stdout
      for part in ("--machine-type n1-standard-4", "--accelerator type=nvidia-tesla-t4,count=1",
                   "--maintenance-policy=TERMINATE", "--max-run-duration=36h",
                   "--instance-termination-action=STOP", "install-nvidia-driver=True", "startup-script="):
          assert part in out
      assert "--provisioning-model=SPOT" not in out
  def test_create_refuses_while_a_machine_runs(tmp_path):
      # stub list -> "nep-l4"; create t4 exits 1, and the log has no "instances create"
  def test_create_falls_back_on_stockout_only(tmp_path):
      # first zone: ZONE_RESOURCE_POOL_EXHAUSTED -> second zone created
      # first zone: "PERMISSION_DENIED" -> exit 1, only one create in the log
  def test_l4_has_no_accelerator_flag(): ...
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -v`. Expected: FAIL (scripts missing).

- [ ] **Step 3: Implement `gcp.env` and `gcp.sh`**

  Write the helpers and the commands `check`, `create`, `start`, `stop` and `delete`. The other commands print "not implemented" and exit 2 until Task 2.

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(gcp): settings and the create, check, start, stop and delete commands"`.

---

### Task 2: Moving code and data, starting jobs, status and pull

**Files:**
- Modify: `training/gcp/gcp.sh`
- Test: `tests/unit/test_gcp_scripts.py`

**Interfaces:**
- **`push-code <gpu>`:**
  - Refuses, exiting 1, if `git status --porcelain --untracked-files=no` is non-empty.
  - Then:
    1. `git bundle create data/.gcp/repo.bundle HEAD`;
    2. `ensure_running`;
    3. `compute scp` of the bundle to `<name>:/tmp/nep-repo.bundle`;
    4. `compute ssh --command "sudo mkdir -p /opt/nep && sudo mv /tmp/nep-repo.bundle /opt/nep/repo.bundle"`;
    5. `instances add-metadata --metadata nep-commit=<HEAD sha> --metadata-from-file startup-script=training/gcp/startup.sh`.
- **`push-data <gpu> <src> <dest>`:**
  - `<dest>` must be relative and contain no `..`.
  - Then:
    1. `tar -czf data/.gcp/push.tgz -C <src> .`;
    2. scp;
    3. ssh `sudo mkdir -p /opt/nep/storage/<dest> && sudo tar -xzf /tmp/nep-push.tgz -C /opt/nep/storage/<dest>`.
- **`run <gpu> <train|score> <family>`:**
  - `<family>` must have `training/configs/<family>.yaml`.
  - The job ID is `date -u +%Y%m%dT%H%M%SZ`.
  - Then:
    1. `add-metadata --metadata nep-job=<job>,nep-family=<family>,nep-job-id=<id>`;
    2. if the machine is `RUNNING`, ssh `sudo google_metadata_script_runner startup`; otherwise `instances start`, which runs the boot script.
- **`status <gpu>`:**
  - Prints the machine status.
  - When it is `RUNNING`, one ssh prints:
    - `job_status.json`;
    - the last 20 lines of the newest `logs/run_job-*.log`;
    - `nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv`;
    - the count of `*/runs/*/finished.json` and of `*/scoring/scored/*/*` folders.
- **`pull <gpu> <folder> [--with-checkpoints]`:**
  1. Refuses, exiting 1, unless `git check-ignore -q <folder>` succeeds.
  2. `ensure_running`.
  3. ssh `sudo tar -czf /tmp/nep-pull.tgz -C /opt/nep/storage [--exclude=checkpoint-*] . && sudo chmod 644 /tmp/nep-pull.tgz`.
  4. scp back to `data/.gcp/pull.tgz`.
  5. `mkdir -p <folder> && tar -xzf ... -C <folder>`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_push_code_refuses_dirty_tree(tmp_path):
      # copy gcp.sh/gcp.env into a temporary git repo with one modified tracked file -> exit 1, no gcloud call
  def test_pull_refuses_tracked_folder(tmp_path):
      # folder "training/pulled" (not ignored) -> exit 1, STUB_LOG empty
  def test_pull_dry_run_excludes_checkpoints(): ...           # "--exclude=checkpoint-*" present; absent with --with-checkpoints
  def test_run_sets_job_metadata(): ...                       # dry-run: "nep-job=train,nep-family=deepseek,nep-job-id="
  def test_run_refuses_unknown_family(): ...
  def test_push_data_refuses_parent_path(): ...               # dest "../x" -> exit 2
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -v`. Expected: the new tests FAIL.

- [ ] **Step 3: Implement the five commands**

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(gcp): push code and data, start jobs, show status and pull results"`.

---

### Task 3: `run_job.sh`

**Files:**
- Create: `training/gcp/run_job.sh`
- Test: `tests/unit/test_gcp_scripts.py`

**Interfaces:**
- **Usage:** `run_job.sh <train|score> <family>`.
- **Environment:**
  - `NEP_STORAGE_ROOT`, `NEP_REPO`, `NEP_MAX_EXECUTIONS`;
  - `NEP_EXECUTE_CMD`, defaulting to `uv run --frozen python -m nep_train.run_notebook`, run in `$NEP_REPO`;
  - `NEP_SHUTDOWN_CMD`, defaulting to `shutdown -h now`.
- **Notebook and completion file:**

  | Job | Notebook | Completion file |
  |---|---|---|
  | `train` | `$NEP_REPO/training/notebooks/02_train.ipynb` | `$NEP_STORAGE_ROOT/<family>/runs_complete.json` |
  | `score` | `$NEP_REPO/training/notebooks/03_score.ipynb` | `$NEP_STORAGE_ROOT/<family>/scoring_complete.json` |
- **The loop:**

  ```
  n = 0
  while completion file is absent:
      n += 1
      if n > NEP_MAX_EXECUTIONS: status failed (reason no_progress); shutdown; exit 1
      execute <notebook> <logs/<job>-<family>-<UTC time>-<n>.ipynb>
      on a non-zero exit: status failed (reason notebook_error, with the executed copy's path); shutdown; exit 1
  status complete; shutdown; exit 0
  ```

- **`job_status.json`** is in `$NEP_STORAGE_ROOT/logs/`. It is written atomically (a temporary file, then `mv`), keeping the `job_id` it already holds. Its fields:
  - `job_id`, `job`, `family`;
  - `state`: `running`, `complete` or `failed`;
  - `reason`, `executions`, `last_notebook`, `updated_utc`.
- **Logging:** all output is appended to `logs/run_job-<job>-<family>.log`.

- [ ] **Step 1: Write the failing tests**

  The stub runner is a bash script. It counts its calls in a file and, on call N, touches the completion file or exits 1, depending on env vars. `NEP_SHUTDOWN_CMD` is set to `touch <tmp>/shutdown_called`.

  ```python
  def test_run_job_reruns_until_complete(tmp_path):   # completion appears on call 3 -> 3 calls; state complete; shutdown called
  def test_run_job_stops_at_first_failure(tmp_path):  # call 2 exits 1 -> 2 calls; state failed, reason notebook_error
  def test_run_job_stops_without_progress(tmp_path):  # never completes, MAX 3 -> 3 calls; reason no_progress
  def test_run_job_keeps_job_id(tmp_path):            # job_status.json pre-seeded with job_id "J1" -> still "J1" after
  def test_run_job_skips_when_already_complete(tmp_path):  # completion file exists -> 0 calls; state complete
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -k run_job -v`. Expected: FAIL.

- [ ] **Step 3: Implement `run_job.sh`**

  Write the JSON with `python3 -c`, which every DLVM image and CI runner has, so no `jq` is needed.

- [ ] **Step 4: Run the tests and confirm they pass**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -k run_job -v`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(gcp): job runner that re-executes a notebook until its completion file exists"`.

---

### Task 4: `startup.sh`

**Files:**
- Create: `training/gcp/startup.sh`
- Test: `tests/unit/test_gcp_scripts.py`

**Interfaces:**
- **Structure:** functions, plus `if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then main; fi`, so tests can `source` it. It sources `gcp.env` from the repository when the repository exists. Before the first `push-code` it uses defaults written inline, which match `gcp.env`.
- **`meta <key>`:**
  - reads `$NEP_METADATA_DIR/<key>` when that variable is set (tests);
  - otherwise `curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/<key>`;
  - prints nothing when the key is absent.
- **`decide_action`** prints one word:

  | Situation | Prints |
  |---|---|
  | No `nep-job`, or no `/opt/nep/repo.bundle` | `wait` |
  | `nep-job-id` differs from `job_status.json`'s `job_id`, or there is no status file | `start` |
  | Same ID, state `running` | `resume` |
  | Same ID, state `complete` or `failed` | `idle` |

  The bundle path is `$NEP_BUNDLE`, default `/opt/nep/repo.bundle`, so tests can point it elsewhere.
- **`main`:**
  1. **Logging:** output goes through `tee -a $NEP_STORAGE_ROOT/logs/boot-<UTC time>.log`. Startup-script output already reaches the serial console.
  2. **`wait_for_gpu`:** polls `nvidia-smi` every 15 s for up to 10 minutes. On a timeout it runs `$NEP_SHUTDOWN_CMD`.
  3. **`install_tools`, once:**
     - `apt-get install -y tmux` if it is missing;
     - uv from `https://astral.sh/uv/<NEP_UV_VERSION>/install.sh` into `/usr/local/bin`.
  4. **`sync_code`, if a bundle exists:**
     - clones it into `/opt/nep/repo` if absent, else `git fetch` from the bundle;
     - `git checkout --force <nep-commit>`;
     - `uv sync --frozen --python $NEP_PYTHON $NEP_UV_EXTRAS`.
  5. **Act on `decide_action`:**
     - `wait` or `idle`: `shutdown -h +60`, with a log line saying why;
     - `start`: write `job_status.json` (`job_id`, `job`, `family`, `state=running`), then the same as `resume`;
     - `resume`: `shutdown -c`, then, unless `tmux has-session -t job`, run `tmux new-session -d -s job "env NEP_STORAGE_ROOT=... NEP_LOCAL_ROOT=... NEP_FAMILY=<family> NEP_PLATFORM=gcp HF_HOME=... NEP_REPO=... bash /opt/nep/repo/training/gcp/run_job.sh <job> <family>"`.

- [ ] **Step 1: Write the failing tests**

  The tests source `startup.sh` in bash with `NEP_METADATA_DIR`, `NEP_STORAGE_ROOT` and `NEP_BUNDLE` pointing into `tmp_path`, call `decide_action`, and compare its output.

  ```python
  def test_decide_wait_without_job(tmp_path): ...
  def test_decide_wait_without_bundle(tmp_path): ...          # job set, no bundle -> wait
  def test_decide_start_on_new_job_id(tmp_path): ...          # status {"job_id": "J1", "state": "failed"}, meta id "J2" -> start
  def test_decide_resume_when_running(tmp_path): ...
  def test_decide_idle_after_complete(tmp_path): ...          # and after failed with the same id
  def test_sourcing_does_not_run_main(tmp_path): ...          # no boot log written by `source`
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -k decide -v`. Expected: FAIL.

- [ ] **Step 3: Implement `startup.sh`**

- [ ] **Step 4: Run all script tests**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -v`. Expected: PASS, including `test_scripts_parse` for all three scripts.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(gcp): boot script that installs, resumes or idles the job and shuts down"`.

---

### Task 5: Budget alerts, README and the GPU test-run checklist

**Files:**
- Modify: `training/gcp/gcp.sh` (the `budget` command)
- Create: `training/gcp/README.md`
- Modify: `training/README.md` (a link to the GCP route)
- Test: `tests/unit/test_gcp_scripts.py`

**Interfaces:**
- **`budget`:**
  1. Reads the project from `gcloud config get-value project`, and the account from `gcloud billing projects describe <project> --format="value(billingAccountName)"`, with the `billingAccounts/` prefix stripped.
  2. `services enable billingbudgets.googleapis.com`.
  3. If `billing budgets list --billing-account=<a> --filter="displayName=nep-gpu" --format="value(name)"` is non-empty, it prints "budget exists" and exits 0.
  4. Otherwise it runs:

     ```
     billing budgets create --billing-account=<a> --display-name=nep-gpu
       --budget-amount=100USD --threshold-rule=percent=0.5 --threshold-rule=percent=0.8
       --filter-projects=projects/<project> --credit-types-treatment=exclude-all-credits
     ```

  5. If `create` fails, it prints the console steps and exits 1: Billing → Budgets & alerts → Create, this project, $100, alerts at 50% and 80%, credits unticked.
  - The IDs are only printed, never written.
- **`training/gcp/README.md`** covers:
  - one-time setup: install the SDK, `gcloud auth login`, `gcloud config set project`, `gcp.sh check`, `gcp.sh budget`;
  - the sequence per family: `create`, `push-code`, `push-data` of the export and the example tables, `run train`, `status`, `pull`, copying decisions into `training/decisions/<family>/` and committing them, `run score`, `pull`, `delete`;
  - what each event does (the table of spec §6.5);
  - the costs, including the disk while stopped;
  - on Windows, the first `gcloud compute ssh` installs PuTTY tools and asks to cache the host key.
- **The GPU test-run checklist** (spec §8), as a checkbox list in the README, run once on the pilot export with outputs discarded:
  - the whole cycle on a T4;
  - `stop` in the middle of a run, then `start`, and the job resumes;
  - the smoke tests of both families on their GPU types;
  - the first steps of one search trial per arm;
  - `delete`.

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_budget_dry_run_flags(): ...                  # both threshold rules, exclude-all-credits, 100USD
  def test_budget_exists_is_a_no_op(tmp_path): ...      # stub list returns a name -> no "budgets create" in the log
  def test_no_identifiers_in_committed_files():
      # training/gcp/* contain no "billingAccounts/" followed by an ID and no "projects/" followed by a literal name
  ```

- [ ] **Step 2: Run the tests and confirm they fail**

  Run `uv run pytest tests/unit/test_gcp_scripts.py -k budget -v`. Expected: FAIL.

- [ ] **Step 3: Implement `budget` and write both READMEs**

- [ ] **Step 4: Run all tests**

  Run `uv run pytest -m "not hf and not torch" -q`. Expected: PASS.

- [ ] **Step 5: Commit**

  Run `git commit -m "feat(gcp): budget alerts and the GCP route README with the GPU test-run checklist"`.

---

## Checked only on GCP (the GPU test run, not in CI)

- That the pinned image family installs the driver on first boot, and that the `uv` environment's torch sees the T4 and L4.
- `gcloud compute ssh` and `scp` from Git Bash on Windows.
- Whether a stopped machine releases the GPU quota, so that `create` of the other GPU works while one machine is stopped. `create` refuses only a running machine.
- Whether `--credit-types-treatment=exclude-all-credits` makes the alerts count spending before credits. Check it in the console after the first day.
