# The GCP machine

This folder runs the training notebooks on one GCP GPU machine. The design is in spec 6.5 (`docs/superpowers/specs/2026-12-18-sft-training-target-design.md`). It is meant for the DeepSeek family (T4). The L4 machine is only for scoring Qwen if it does not fit on Colab (spec 5.10).

| File | Runs on | What it does |
|---|---|---|
| `gcp.env` | your computer, sourced by `gcp.sh` | The settings. `startup.sh` carries the same values inline, and a test keeps them equal. An environment variable of the same name overrides a setting, except the paths on the machine (`VM_*`), which nothing overrides. |
| `gcp.sh` | your computer (Git Bash) | One command per step. It prints every `gcloud` command first. `GCP_DRY_RUN=1` only prints the commands that change something. |
| `startup.sh` | the machine, at every boot | Installs the code and environment, then starts, resumes or skips the job. |
| `run_job.sh` | the machine, inside `tmux` | Runs the notebook again and again until its completion file exists, then shuts the machine down, or reboots it if another job is queued. |

No project ID, billing account or email is written in any file. `gcp.sh` reads them from the active `gcloud` configuration.

## 1. One-time setup

1. Install the Google Cloud SDK.
2. `gcloud auth login`. If any `gcloud` command later says that re-authentication is needed, run this again.
3. `gcloud config set project <your project>`.
4. `training/gcp/gcp.sh check`. It enables the Compute Engine API and the IAP API (for ssh), prints the GPU quotas, lists any `nep-*` machines, and lists the current image families with their NVIDIA driver version.
5. Check that the family pinned as `NEP_IMAGE_FAMILY` in `gcp.env` is still in that list. If not, pin another one. Its driver must be 580 or newer, because the torch in `uv.lock` is built for CUDA 13.
6. `training/gcp/gcp.sh budget`. It creates one budget, `nep-gpu`: $100, alerts at 50% and 80%, credits excluded so the alerts count spending before credits. If the budget already exists it does nothing. If any step fails, for example because your account does not allow budgets, it shows the gcloud error and prints the console steps. Afterwards, check once in the console that the alerts count spending before credits.

On Windows, run the commands from Git Bash. From a Command Prompt, `bash` is WSL's shell, so give the full path: `"C:\Program Files\Git\bin\bash.exe" training/gcp/gcp.sh status t4`. The first `gcloud compute ssh` creates an ssh key and accepts the host key by itself. Ignore a question about the host key in the output.

The machine has no public IP address, because an organization can forbid them. It downloads through a NAT gateway, which only lets connections out, and ssh goes through Google's IAP tunnel. `create` makes the router `nep-router` and its NAT `nep-nat` in the region of the machine. `create` and `delete` both remove them from every region that has no `nep-*` machine. To open a shell yourself: `gcloud compute ssh nep-<gpu> --tunnel-through-iap`.

T4 machines can be out of stock in most US zones at once (on 2026-12-20, 16 of 17 zones). A stopped machine gives its GPU back, so a later `start` can fail for the same reason. Then try again later, or `delete` the machine and `create` it in another zone.

Only one GPU can run in the project at a time (`GPUS_ALL_REGIONS = 1`). `create` refuses while any `nep-*` machine is running.

## 2. The sequence for one family

Machines are `nep-t4` and `nep-l4`. Below, `<gpu>` is `t4` or `l4`, and `<family>` is `qwen` or `deepseek`.

1. `gcp.sh create <gpu>`. It tries the zones of `gcp.env` in order and moves on only when a zone is out of stock.
2. `gcp.sh push-code <gpu>`. It refuses uncommitted changes to tracked files. It sends the committed code as a git bundle and records the commit.
3. `gcp.sh push-data <gpu> <local folder> <dest>`, twice:
   - the data-engineering export, with `<dest>` = `data/<export>`;
   - the family's example tables with their `provenance.json`, with `<dest>` = `<family>/examples`.
4. `gcp.sh run <gpu> train <family>`. The job runs on the machine inside `tmux`. On a stopped machine, `run` starts it and returns; the boot script then runs on the machine. On a running machine, it waits for the boot script, which waits for the GPU and installs the code first: the first `uv sync` can take several minutes.
5. `gcp.sh status <gpu>` as often as you like. It shows the machine state, `job_status.json`, the last lines of the job log, `nvidia-smi`, and the number of finished runs.
6. When the machine has shut down itself, `gcp.sh pull <gpu> data/gcp-pull`. `pull` starts the machine if it is stopped, and refuses a folder that git does not ignore. It leaves out `checkpoint-*` folders unless you add `--with-checkpoints`.
7. Copy `data/gcp-pull/<family>/decisions/` to `training/decisions/<family>/` and commit it. Do this only after the train job has ended (see section 4).
8. Check that `training/configs/scoring.yaml` is set and committed (see `training/README.md`, section 2).
9. Only if `scoring.yaml` changed since step 2: `gcp.sh push-code <gpu>`. `03_score` refuses to start until its settings are set and committed. This push is allowed because the train job has ended (section 4). Then `gcp.sh run <gpu> score <family>`, then `status`, then `pull` again.
10. `gcp.sh delete <gpu>`. Pull first: the disk and its results are gone after this.

**Score right after training, without giving the GPU back.** A machine that shuts down releases its GPU, and the zone may have none left at the next start. To avoid that:

- Commit `scoring.yaml` before step 2, so that steps 8 and 9 need no new `push-code`.
- During the **last main run**, queue the next job: `gcp.sh run <gpu> score <family>`. When training completes, the machine reboots, which keeps the GPU, and scoring starts.
- Do not queue it earlier. If the machine crashes while a job is queued, the next boot starts the queued job instead of resuming the training.

If the GPU budget is used up before all main runs finish (spec 5.9):

1. `gcp.sh stop <gpu>`, if the machine is running. A `run` does not stop a live job: without this, the train job keeps training and billing.
2. `gcp.sh run <gpu> train <family> --stopped`. The job then runs `02_train` with `TRAINING_STOPPED = True`. It trains nothing more and writes `runs_complete.json` with the finished and the unfinished main runs. `--stopped` is for `train` jobs only.

`stop` releases the GPU. To keep it, leave the machine running, skip step 1, give the `run` of step 2, then reboot over ssh: `gcloud compute ssh nep-<gpu> --tunnel-through-iap --command "sudo reboot"`. The next boot starts the new job.

A later `run` without `--stopped` does not undo this: `runs_complete.json` stays, so the train job counts as complete. To train again, delete `/opt/nep/storage/<family>/runs_complete.json` on the machine with `sudo`, over ssh (`gcloud compute ssh nep-<gpu> --tunnel-through-iap`), then `run` without `--stopped`.

## 3. What each event does

A stop of the machine interrupts the job; it is not a failure. `gcp.sh stop`, host maintenance and the run-time limit all shut the machine down, and `run_job.sh` then leaves `job_status.json` at `running`. So any later start of the machine resumes the interrupted job: `start`, and also the start inside `pull`, `push-code` and `push-data` when the machine is stopped. A `pull` after a stop therefore also resumes the job, which then runs until it ends.

| Event | What happens |
|---|---|
| Host maintenance or a crash | Google restarts the machine. The boot script resumes the job. |
| The run-time limit (36 hours) | The machine stops. `gcp.sh start <gpu>` resumes the job. |
| The job finishes | The machine shuts down. If another job is queued, it reboots instead and starts that job. |
| A notebook fails | The machine shuts down and the failure is in `logs/job_status.json`. Fix it, `push-code`, then `run` again. Restarts do not retry it. Read section 4 before pushing the fix. After a failure that was not in the code (for example a network error while downloading the model), just `run` again, without `push-code`. |
| `stop`, then `start` | The job resumes by itself, as after a crash. |
| A boot with no job to do (a new machine, or a start only for `pull`) | The machine schedules a shutdown in 60 minutes, and stays reachable for `pull` until then. `push-data` and `pull` on such a machine must finish within those 60 minutes. If the machine shuts down first, run the command again, or `start` the machine again: each new boot gives another 60 minutes. |
| `gcp.sh run` while a job is still running | The running job keeps running, and the boot script changes nothing; the boot log says so, and `run` prints a note. The new job is now queued: when the running job completes, the machine reboots and starts it. If the running job fails, the machine shuts down, and the queued job starts at the next start. |
| A notebook ends without its completion file, again and again | `run_job.sh` stops after `NEP_MAX_EXECUTIONS`, writes `failed` with reason `no_progress`, and shuts down. |
| `job_status.json` cannot be read, or has an empty `job_id` | The machine idles and schedules a shutdown. To recover, delete `/opt/nep/storage/logs/job_status.json` with `sudo`, over ssh, then `gcp.sh run` again. |

Logs are on the machine in `/opt/nep/storage/logs/`: `boot-*.log`, `run_job-*.log`, `job_status.json`, and each executed notebook. `pull` brings them back with everything else.

## 4. The commit rule

The code commit is part of every run's identity (spec 7). If you push a new commit after `02_train` has started runs, every started run refuses to resume. So:

- Push a fix only for a failure before the first run (the data or the smoke test), or to restart from scratch.
- Settle `microbatch` with the smoke test before the first run.
- Copy and commit the decision files only after the train job has ended. `03_score` may run on a newer commit, and the decisions must come from the commit that trained.

## 5. Costs and billing safety

- On-demand prices, as in spec 3: a T4 costs $0.35 per hour plus about $0.19 to $0.38 per hour for the host; an L4 machine costs about $0.71 per hour.
- The 100 GB disk is billed while the machine is stopped, about $0.35 per day. `delete` ends it.
- The NAT gateway costs at most $0.12 per day while it exists, plus $0.045 per GB downloaded: about $0.50 for the first install and model download of a new machine. `delete` ends it.
- Every job exit (finished, failed, no progress) shuts the machine down, except a finished job with another job queued.
- A boot with nothing to do schedules a shutdown in 60 minutes.
- `--max-run-duration=36h` stops the machine, counted from its latest start.
- `create` refuses a second running machine.
- `budget` sends alerts at 50% and 80% of $100. Alerts only warn. They stop nothing.

## 6. GPU test run checklist

Run once, on the pilot export, with very small runs of the DeepSeek family and the outputs discarded (spec 8, about 2 hours). It must find the bugs before any real budget is spent. The training side has its own checklist: [`training/README.md`, section 6](../README.md#6-gpu-test-run-checklist). A ticked item was seen on the T4 machine on 2026-12-20.

**The cycle**
- [x] `create`, `push-code`, `push-data`, `run`, `status` and `pull` on a T4.
- [x] All of `02_train`: the smoke test, six search trials, both decisions, the budget, six main runs and `runs_complete.json`.
- [x] A notebook that fails (the smoke test refused a microbatch of 4) shuts the machine down with `failed` and `notebook_error`. The next start does not retry it, and a new `run` does.
- [x] A reboot in the middle of a main run. The `run_job` log says `interrupted by`, not `failed`, and the job resumes by itself within about a minute.
- [x] The finished job shuts the machine down, and `pull` starts it again.
- [ ] `delete`, and `gcp.sh check` shows no `nep-*` machine.

**Machine facts that the unit tests cannot check**
- [x] The driver of the pinned image (580.196) is ready at the first boot, and the torch of the `uv` environment (2.15, CUDA 13.2) sees the T4.
- [x] `google_metadata_script_runner` runs `startup.sh`, so that `main` runs.
- [x] The `tmux` job survives the end of the boot unit and the end of the `gcp.sh run` ssh session.
- [x] `gcp.sh run` on a running machine returns when the boot script ends: the job's `tmux` session does not keep it waiting.
- [x] The bundle clone checks out the pinned commit.
- [x] `uv` lands in `/usr/local/bin`, and the first `uv sync` takes about 2 minutes.
- [x] `tmux` is present, or the boot installs it.
- [x] While the job runs, `sudo fuser -v /opt/nep/startup.lock` over ssh lists no process. Only a running `startup.sh` may hold the lock, never `tmux`.
- [x] `gcloud compute ssh` and `scp` work from Git Bash on Windows, and `gcp.sh status` shows the job status.
- [ ] The L4 machine. It is only the fallback for scoring Qwen (spec 5.10).
- [ ] A stopped machine releases the GPU quota: `create` of the other GPU works while one machine is stopped. (`create` refuses only a running machine.)
- [ ] After the first day, the console shows that the budget alerts count spending before credits (`exclude-all-credits`).
