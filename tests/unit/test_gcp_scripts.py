"""Tests for the GCP machine scripts in training/gcp/.

The scripts run under bash through subprocess. No test calls the cloud:
every `gcloud` call goes to a stub script, or is only printed (GCP_DRY_RUN=1).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
GCP_DIR = REPO / "training" / "gcp"

# Stub gcloud. It logs every call, prints $STUB_DIR/list for `instances list`,
# prints a fixed image name for `images describe-from-family`, and fails
# `instances create` with the text of $STUB_DIR/create_err_<zone> if that file exists.
# Like the real gcloud, it refuses --filter on a `describe` command: only `list` has it.
STUB = r"""#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
case "$*" in
  *" describe "*"--filter"*)
    echo "ERROR: unrecognized arguments: --filter" >&2
    exit 2 ;;
  *"project-info describe"*)
    printf 'SNAPSHOTS,0.0,1000.0\nGPUS_ALL_REGIONS,0.0,1.0\n'
    exit 0 ;;
  *"regions describe us-east4"*)
    printf 'us-east4,CPUS,0.0,12.0\n'
    exit 0 ;;
  *"regions describe"*)
    printf '%s,CPUS,0.0,12.0\n%s,NVIDIA_T4_GPUS,0.0,1.0\n%s,PREEMPTIBLE_NVIDIA_T4_GPUS,0.0,1.0\n' "$4" "$4" "$4"
    exit 0 ;;
  *"routers list"*)
    [ -f "$STUB_DIR/routers" ] && cat "$STUB_DIR/routers"
    exit 0 ;;
  *"instances delete"*)
    rm -f "$STUB_DIR/list"
    [ -f "$STUB_DIR/list_after_delete" ] && mv "$STUB_DIR/list_after_delete" "$STUB_DIR/list"
    exit 0 ;;
  *"images list"*)
    printf 'common-test-nvidia-580\ncommon-test-nvidia-580\n'
    exit 0 ;;
  *"instances list"*)
    [ -f "$STUB_DIR/list_fails" ] && exit 1
    [ -f "$STUB_DIR/list" ] && cat "$STUB_DIR/list"
    exit 0 ;;
  *"instances describe"*)
    [ -f "$STUB_DIR/describe" ] && cat "$STUB_DIR/describe"
    exit 0 ;;
  *"images describe-from-family"*)
    echo "stub-image-1"
    exit 0 ;;
  *"config get-value project"*)
    echo "stub-project"
    exit 0 ;;
  *"billing projects describe"*)
    echo "billingAccounts/STUB-ACCOUNT"
    exit 0 ;;
  *"services enable"*)
    [ -f "$STUB_DIR/enable_fails" ] && { echo "enable denied" >&2; exit 1; }
    exit 0 ;;
  *"projects describe"*)
    echo "424242"
    exit 0 ;;
  *"budgets list"*)
    [ -f "$STUB_DIR/budgets" ] && cat "$STUB_DIR/budgets"
    exit 0 ;;
  *"budgets create"*)
    [ -f "$STUB_DIR/budget_create_fails" ] && exit 1
    exit 0 ;;
  *"instances create"*)
    zone=""
    prev=""
    for a in "$@"; do
      [ "$prev" = "--zone" ] && zone="$a"
      prev="$a"
    done
    if [ -f "$STUB_DIR/create_err_$zone" ]; then
      cat "$STUB_DIR/create_err_$zone" >&2
      exit 1
    fi
    [ -f "$STUB_DIR/list_after_create" ] && mv "$STUB_DIR/list_after_create" "$STUB_DIR/list"
    exit 0 ;;
esac
exit 0
"""


def bash_path() -> str:
    """Return a bash that is not WSL's: Git Bash on Windows, PATH bash elsewhere."""
    if sys.platform == "win32":
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        if git_bash.exists():
            return str(git_bash)
        pytest.skip("Git Bash not found")
    found = shutil.which("bash")
    if found is None:
        pytest.skip("bash not found")
    return found


def run_gcp(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run gcp.sh from the repository root with extra environment variables."""
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(
        [bash_path(), str(GCP_DIR / "gcp.sh"), *args],
        cwd=REPO, env=full_env, capture_output=True, text=True,
    )


@pytest.fixture
def stub(tmp_path: Path) -> dict[str, str]:
    """Write the stub gcloud and return the environment that points gcp.sh at it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gcloud = bin_dir / "gcloud"
    gcloud.write_bytes(STUB.encode())  # bytes, so Windows does not turn LF into CRLF
    gcloud.chmod(0o755)
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    return {
        "GCLOUD": gcloud.as_posix(),
        "STUB_LOG": (tmp_path / "log.txt").as_posix(),
        "STUB_DIR": stub_dir.as_posix(),
        "NEP_IMAGE_FAMILY": "pytorch-test-family",
    }


def stub_log(stub_env: dict[str, str]) -> str:
    path = Path(stub_env["STUB_LOG"])
    return path.read_text() if path.exists() else ""


@pytest.mark.parametrize("name", ["gcp.sh", "startup.sh", "run_job.sh"])
def test_scripts_parse(name: str) -> None:
    path = GCP_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is written in a later task")
    result = subprocess.run([bash_path(), "-n", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_usage_on_unknown_command() -> None:
    assert run_gcp(["frobnicate"]).returncode == 2


def test_usage_on_unknown_gpu(stub: dict[str, str]) -> None:
    assert run_gcp(["create", "a100"], stub).returncode == 2


def test_check_prints_quotas_and_images(stub: dict[str, str]) -> None:
    """`check` reaches its last step, and shows only the on-demand GPU quotas."""
    result = run_gcp(["check"], stub)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "GPUS_ALL_REGIONS,0.0,1.0" in lines
    assert "us-central1,NVIDIA_T4_GPUS,0.0,1.0" in lines
    assert "us-east4: no T4 or L4 quota listed" in lines  # a region without a GPU metric does not stop it
    assert not any("PREEMPTIBLE" in line or "CPUS" in line or "SNAPSHOTS" in line for line in lines)
    assert lines.count("common-test-nvidia-580") == 1
    assert lines[-1] == "common-test-nvidia-580"


def test_pinned_image_has_a_driver_for_the_locked_torch() -> None:
    """The pinned family names its driver, at least 580: the locked torch is built for CUDA 13."""
    text = (GCP_DIR / "gcp.env").read_text(encoding="utf-8")
    match = re.search(r'^NEP_IMAGE_FAMILY="\$\{NEP_IMAGE_FAMILY-([\w-]+)\}"', text, re.M)
    assert match, "NEP_IMAGE_FAMILY must be pinned, and an empty value in the environment must stay empty"
    driver = re.search(r"-nvidia-(\d+)$", match.group(1))
    assert driver and int(driver.group(1)) >= 580, match.group(1)


def test_create_dry_run_command(stub: dict[str, str]) -> None:
    out = run_gcp(["create", "t4"], {**stub, "GCP_DRY_RUN": "1"}).stdout
    for part in (
        "--machine-type n1-standard-4", "--accelerator type=nvidia-tesla-t4,count=1",
        "--maintenance-policy=TERMINATE", "--max-run-duration=36h",
        "--instance-termination-action=STOP", "install-nvidia-driver=True", "startup-script=",
    ):
        assert part in out
    assert "--provisioning-model=SPOT" not in out
    assert "instances create" not in stub_log(stub)


def test_create_makes_a_private_machine_with_a_way_out(stub: dict[str, str]) -> None:
    """No public IP. The NAT of the region is created first, because the first boot downloads tools."""
    result = run_gcp(["create", "t4"], stub)
    assert result.returncode == 0, result.stderr
    log = stub_log(stub)
    assert "--no-address" in log
    router = log.index("compute routers create nep-router --region us-central1 --network default")
    nat = log.index("compute routers nats create nep-nat --router nep-router --region us-central1")
    assert router < nat < log.index("instances create")


def test_create_reuses_the_nat_of_a_region(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "routers").write_text("us-central1\n")
    assert run_gcp(["create", "t4"], stub).returncode == 0
    assert "routers create" not in stub_log(stub)
    assert "nats create" not in stub_log(stub)


@pytest.mark.parametrize("left", ["", "us-east1-b\n"])
def test_delete_removes_the_nats_without_a_machine(stub: dict[str, str], left: str) -> None:
    """A NAT has an hourly cost. `left` is the zone of the other machine, if one is left."""
    stub_dir = Path(stub["STUB_DIR"])
    (stub_dir / "list").write_text("us-east1-c\n")
    (stub_dir / "routers").write_text("us-central1\nus-east1\n")
    (stub_dir / "list_after_delete").write_text(left)
    result = run_gcp(["delete", "t4"], stub)
    assert result.returncode == 0, result.stderr
    log = stub_log(stub)
    assert "compute routers delete nep-router --region us-central1" in log
    assert ("compute routers delete nep-router --region us-east1" in log) is (left == "")


def test_create_removes_the_nats_of_regions_without_stock(stub: dict[str, str]) -> None:
    stub_dir = Path(stub["STUB_DIR"])
    (stub_dir / "create_err_us-west1-a").write_text("ZONE_RESOURCE_POOL_EXHAUSTED\n")
    (stub_dir / "routers").write_text("us-west1\nus-east4\n")
    (stub_dir / "list_after_create").write_text("us-east4-a\n")
    result = run_gcp(["create", "t4"], {**stub, "NEP_ZONES_T4": "us-west1-a us-east4-a"})
    assert result.returncode == 0, result.stderr
    deletes = [line for line in stub_log(stub).splitlines() if "routers delete" in line]
    assert deletes == ["compute routers delete nep-router --region us-west1 --quiet"]


@pytest.mark.parametrize("args", [
    ["push-data", "t4", "training/configs", "data/x"], ["run", "t4", "train", "deepseek"],
    ["status", "t4"], ["pull", "t4", "data/x"],
])
def test_every_ssh_and_scp_uses_the_iap_tunnel(stub: dict[str, str], args: list[str]) -> None:
    """The machine has no public IP, so a direct connection is never possible.

    Every ssh also has --command. Without it, gcloud on Windows opens a PuTTY window and waits for it.
    """
    stub_dir = Path(stub["STUB_DIR"])
    (stub_dir / "list").write_text("us-central1-a\n")
    (stub_dir / "describe").write_text("RUNNING\n")
    out = run_gcp(args, {**stub, "GCP_DRY_RUN": "1"}).stdout
    calls = [line for line in out.splitlines() if re.search(r"gcloud compute (ssh|scp) ", line)]
    assert calls
    assert all("--tunnel-through-iap" in call for call in calls), calls
    assert all("--command" in call for call in calls if "compute ssh" in call), calls


def test_l4_has_no_accelerator_flag(stub: dict[str, str]) -> None:
    out = run_gcp(["create", "l4"], {**stub, "GCP_DRY_RUN": "1"}).stdout
    assert "--machine-type g2-standard-4" in out
    assert "--accelerator" not in out


def test_create_refuses_with_empty_image_family(stub: dict[str, str]) -> None:
    result = run_gcp(["create", "t4"], {**stub, "NEP_IMAGE_FAMILY": ""})
    assert result.returncode == 1
    assert "gcp.sh check" in result.stderr + result.stdout
    assert stub_log(stub) == ""  # refused before any gcloud call


def test_create_refuses_while_a_machine_runs(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "list").write_text("nep-l4\n")
    result = run_gcp(["create", "t4"], stub)
    assert result.returncode == 1
    assert "instances create" not in stub_log(stub)


def test_create_falls_back_on_stockout_only(stub: dict[str, str]) -> None:
    zones = "zone-a zone-b"
    env = {**stub, "NEP_ZONES_T4": zones}
    Path(stub["STUB_DIR"], "create_err_zone-a").write_text("ZONE_RESOURCE_POOL_EXHAUSTED\n")
    result = run_gcp(["create", "t4"], env)
    assert result.returncode == 0, result.stderr
    log = stub_log(stub)
    assert "--zone zone-a" in log and "--zone zone-b" in log

    Path(stub["STUB_LOG"]).unlink()
    Path(stub["STUB_DIR"], "create_err_zone-a").write_text("PERMISSION_DENIED\n")
    result = run_gcp(["create", "t4"], env)
    assert result.returncode == 1
    assert stub_log(stub).count("instances create") == 1


def test_create_stops_when_the_list_call_fails(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "list_fails").write_text("")
    result = run_gcp(["create", "t4"], stub)
    assert result.returncode != 0
    assert "instances create" not in stub_log(stub)


@pytest.mark.parametrize("command", ["start", "stop", "delete"])
def test_machine_commands_refuse_a_missing_machine(stub: dict[str, str], command: str) -> None:
    result = run_gcp([command, "t4"], stub)  # stub list is empty: no machine
    assert result.returncode == 1
    assert "no such machine: nep-t4" in result.stderr
    assert "compute instances " + command not in stub_log(stub)


def test_create_prints_its_command_before_running_it(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "create_err_zone-a").write_text("PERMISSION_DENIED\n")
    result = run_gcp(["create", "t4"], {**stub, "NEP_ZONES_T4": "zone-a"})
    assert "+ gcloud compute instances create nep-t4 --zone zone-a" in result.stdout


def dry_run_env(stub: dict[str, str]) -> dict[str, str]:
    """Stub environment for a dry run on a machine that the stub lists and reports as stopped."""
    Path(stub["STUB_DIR"], "list").write_text("zone-a\n")
    return {**stub, "GCP_DRY_RUN": "1"}


def make_temp_repo(tmp_path: Path) -> Path:
    """A temporary git repository holding gcp.sh and gcp.env, so the real working tree is not touched."""
    repo = tmp_path / "repo"
    (repo / "training" / "gcp").mkdir(parents=True)
    for name in ("gcp.sh", "gcp.env"):
        shutil.copy(GCP_DIR / name, repo / "training" / "gcp" / name)
    (repo / "tracked.txt").write_text("one\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], cwd=repo, check=True)
    return repo


def run_in_repo(repo: Path, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [bash_path(), str(repo / "training" / "gcp" / "gcp.sh"), *args],
        cwd=repo, env={**os.environ, **env}, capture_output=True, text=True,
    )


def test_push_code_refuses_dirty_tree(tmp_path: Path, stub: dict[str, str]) -> None:
    repo = make_temp_repo(tmp_path)
    (repo / "tracked.txt").write_text("two\n")
    result = run_in_repo(repo, ["push-code", "t4"], stub)
    assert result.returncode == 1
    assert stub_log(stub) == ""


def test_push_code_dry_run_steps(tmp_path: Path, stub: dict[str, str]) -> None:
    repo = make_temp_repo(tmp_path)
    result = run_in_repo(repo, ["push-code", "t4"], dry_run_env(stub))
    assert result.returncode == 0, result.stderr
    for part in ("git bundle create data/.gcp/repo.bundle HEAD", ":/tmp/nep-repo.bundle",
                 "/opt/nep/repo.bundle", "nep-commit=", "startup-script=training/gcp/startup.sh"):
        assert part in result.stdout


def test_pull_refuses_tracked_folder(stub: dict[str, str]) -> None:
    result = run_gcp(["pull", "t4", "training/pulled"], stub)
    assert result.returncode == 1
    assert stub_log(stub) == ""


def test_pull_dry_run_excludes_checkpoints(stub: dict[str, str]) -> None:
    env = dry_run_env(stub)
    assert "--exclude=checkpoint-*" in run_gcp(["pull", "t4", "data/.gcp/pulled"], env).stdout
    assert "--exclude=checkpoint-*" not in run_gcp(
        ["pull", "t4", "data/.gcp/pulled", "--with-checkpoints"], env).stdout


def test_run_sets_job_metadata(stub: dict[str, str]) -> None:
    out = run_gcp(["run", "t4", "train", "deepseek"], dry_run_env(stub)).stdout
    assert "nep-job=train,nep-family=deepseek,nep-job-id=" in out


def test_run_writes_training_stopped(stub: dict[str, str]) -> None:
    env = dry_run_env(stub)
    assert "nep-training-stopped=1" in run_gcp(["run", "t4", "train", "deepseek", "--stopped"], env).stdout
    assert "nep-training-stopped=0" in run_gcp(["run", "t4", "train", "deepseek"], env).stdout


def test_run_refuses_stopped_for_score(stub: dict[str, str]) -> None:
    result = run_gcp(["run", "t4", "score", "deepseek", "--stopped"], stub)
    assert result.returncode == 2
    assert stub_log(stub) == ""


def test_run_refuses_unknown_family(stub: dict[str, str]) -> None:
    result = run_gcp(["run", "t4", "train", "nonesuch"], stub)
    assert result.returncode == 2
    assert stub_log(stub) == ""


def test_push_data_refuses_parent_path(stub: dict[str, str]) -> None:
    result = run_gcp(["push-data", "t4", "training", "../x"], stub)
    assert result.returncode == 2
    assert stub_log(stub) == ""


def test_run_refuses_a_family_outside_the_experiment(stub: dict[str, str]) -> None:
    # training/configs/scoring.yaml exists, but "scoring" is not a model family.
    result = run_gcp(["run", "t4", "train", "scoring"], stub)
    assert result.returncode == 2
    assert stub_log(stub) == ""


def test_status_dry_run_reads_the_logs_folder(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "list").write_text("zone-a\n")
    Path(stub["STUB_DIR"], "describe").write_text("RUNNING\n")
    out = run_gcp(["status", "t4"], stub).stdout
    assert "logs/job_status.json" in out and "logs/run_job-" in out


def test_pull_dry_run_tolerates_tar_exit_one(stub: dict[str, str]) -> None:
    out = run_gcp(["pull", "t4", "data/.gcp/pulled"], dry_run_env(stub)).stdout
    assert "'--exclude=checkpoint-*'" in out
    assert "chmod 644 /tmp/nep-pull.tgz; [ $rc -le 1 ]" in out


# The notebooks read NEP_STORAGE_ROOT locally and on Colab, so a researcher may have it set.
LOCAL_PATHS = {"NEP_STORAGE_ROOT": "C:/somewhere", "VM_STORAGE_ROOT": "C:/somewhere",
               "NEP_BUNDLE": "C:/somewhere/b", "VM_BUNDLE": "C:/somewhere/b"}


@pytest.mark.parametrize("args, expected", [
    (["push-data", "t4", "training", "qwen/examples"], "-C /opt/nep/storage/qwen/examples"),
    (["status", "t4"], "cd /opt/nep/storage;"),
    (["pull", "t4", "data/.gcp/pulled"], "-C /opt/nep/storage "),
])
def test_machine_paths_ignore_the_local_environment(stub: dict[str, str], args: list[str], expected: str) -> None:
    """A local path in the caller's environment must never reach a command that runs on the machine."""
    env = {**dry_run_env(stub), **LOCAL_PATHS}
    Path(stub["STUB_DIR"], "describe").write_text("RUNNING\n")
    result = run_gcp(args, env)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout
    assert "somewhere" not in result.stdout + stub_log(stub)


def test_push_code_ignores_a_local_bundle_path(tmp_path: Path, stub: dict[str, str]) -> None:
    repo = make_temp_repo(tmp_path)
    result = run_in_repo(repo, ["push-code", "t4"], {**dry_run_env(stub), **LOCAL_PATHS})
    assert result.returncode == 0, result.stderr
    assert "sudo mv /tmp/nep-repo.bundle /opt/nep/repo.bundle" in result.stdout
    assert "somewhere" not in result.stdout


def test_status_without_a_job_log_does_not_read_input(tmp_path: Path, stub: dict[str, str]) -> None:
    """Before the first job there is no run_job log. The remote command must not then wait on stdin,
    which ssh keeps open."""
    Path(stub["STUB_DIR"], "describe").write_text("RUNNING\n")
    out = run_gcp(["status", "t4"], dry_run_env(stub)).stdout
    remote = out.split("--command ", 1)[1].strip()
    # Run the remote command here, in a storage root with an empty logs folder, with stdin left open.
    remote = remote.replace("cd /opt/nep/storage", "true", 1)
    (tmp_path / "storage" / "logs").mkdir(parents=True)
    output = tmp_path / "out.txt"
    with output.open("w") as out_file:
        process = subprocess.Popen([bash_path(), "-c", remote], cwd=tmp_path / "storage",
                                   stdin=subprocess.PIPE, stdout=out_file, stderr=subprocess.STDOUT)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            pytest.fail("the status command waited for input")
        finally:
            process.stdin.close()
    assert "no job log yet" in output.read_text()


def test_run_on_a_running_machine_says_a_live_job_keeps_running(stub: dict[str, str]) -> None:
    env = dry_run_env(stub)
    Path(stub["STUB_DIR"], "describe").write_text("RUNNING\n")
    assert "keeps running" in run_gcp(["run", "t4", "train", "deepseek"], env).stderr
    Path(stub["STUB_DIR"], "describe").write_text("TERMINATED\n")
    assert "keeps running" not in run_gcp(["run", "t4", "train", "deepseek"], env).stderr


# Stub notebook runner. It counts its calls in $RUN_DIR/count. On call $COMPLETE_ON it
# creates $COMPLETE_FILE; on call $FAIL_ON it exits 1; on call $HANG_ON it creates
# $RUN_DIR/runner_started and sleeps $HANG_SECONDS, as a long notebook would.
RUNNER_STUB = r"""#!/usr/bin/env bash
n=$(( $(cat "$RUN_DIR/count" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$RUN_DIR/count"
[ "$n" = "${COMPLETE_ON:-}" ] && touch "$COMPLETE_FILE"
[ "$n" = "${FAIL_ON:-}" ] && exit 1
if [ "$n" = "${HANG_ON:-}" ]; then
  touch "$RUN_DIR/runner_started"
  sleep "${HANG_SECONDS:-20}"
fi
exit 0
"""


SHUTDOWN_STUB = r"""#!/usr/bin/env bash
echo called >> "$RUN_DIR/shutdown_calls"
"""

REBOOT_STUB = r"""#!/usr/bin/env bash
echo called >> "$RUN_DIR/reboot_calls"
"""

# Stub for `systemctl is-system-running`: prints $SYSTEM_STATE, "running" by default.
SYSTEM_STATE_STUB = r"""#!/usr/bin/env bash
echo "${SYSTEM_STATE:-running}"
"""

# Stub python for the status writes. It fails call $PY_FAIL_ON and passes every other
# call on to the real python in $REAL_PYTHON.
PYTHON_STUB = r"""#!/usr/bin/env bash
n=$(( $(cat "$RUN_DIR/py_count" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$RUN_DIR/py_count"
[ "$n" = "${PY_FAIL_ON:-}" ] && exit 1
exec "$REAL_PYTHON" "$@"
"""


def write_stub(path: Path, body: str) -> Path:
    """Write an executable stub script with LF line endings and return its path."""
    path.write_bytes(body.encode())  # bytes, so Windows does not turn LF into CRLF
    path.chmod(0o755)
    return path


def run_job(
    tmp_path: Path,
    extra: dict[str, str] | None = None,
    job_id: str | None = None,
    args: tuple[str, ...] = ("train", "qwen"),
    drop: tuple[str, ...] = (),
    old_status: str | None = None,
    signal_to: str | None = None,
):
    """Run run_job.sh with a stubbed runner, shutdown and system state. Returns (result, state).

    NEP_SHUTDOWN_CMD is always set to a stub: on Windows a bare `shutdown -h now`
    would hibernate the test machine. NEP_REBOOT_CMD and NEP_SYSTEM_STATE_CMD are always
    stubs too, and NEP_METADATA_DIR always replaces the metadata server.

    signal_to sends SIGTERM once the runner has started (set HANG_ON): "script" signals
    run_job.sh alone; "group" signals its whole process group, notebook included, as a
    machine stop does.
    """
    storage = tmp_path / "storage"
    (storage / "logs").mkdir(parents=True, exist_ok=True)
    (storage / "qwen").mkdir(exist_ok=True)
    runner = write_stub(tmp_path / "runner.sh", RUNNER_STUB)
    shutdown = write_stub(tmp_path / "shutdown.sh", SHUTDOWN_STUB)
    reboot = write_stub(tmp_path / "reboot.sh", REBOOT_STUB)
    system_state = write_stub(tmp_path / "system_state.sh", SYSTEM_STATE_STUB)
    if job_id is not None:
        old_status = f'{{"job_id": "{job_id}"}}'
    if old_status is not None:
        (storage / "logs" / "job_status.json").write_text(old_status)
    env = {
        **os.environ,
        "NEP_STORAGE_ROOT": storage.as_posix(), "NEP_REPO": tmp_path.as_posix(),
        "NEP_MAX_EXECUTIONS": "5", "NEP_EXECUTE_CMD": runner.as_posix(),
        "NEP_SHUTDOWN_CMD": shutdown.as_posix(), "NEP_REBOOT_CMD": reboot.as_posix(),
        "NEP_METADATA_DIR": (tmp_path / "metadata").as_posix(),
        "NEP_SYSTEM_STATE_CMD": system_state.as_posix(),
        "NEP_PYTHON_BIN": Path(sys.executable).as_posix(),
        "RUN_DIR": tmp_path.as_posix(),
        "COMPLETE_FILE": (storage / "qwen" / "runs_complete.json").as_posix(),
        **(extra or {}),
    }
    for name in drop:
        env.pop(name, None)
    assert env.get("NEP_SHUTDOWN_CMD"), "tests must never run the real shutdown"
    assert env.get("NEP_REBOOT_CMD"), "tests must never run the real reboot"
    assert env.get("NEP_SYSTEM_STATE_CMD"), "tests must stub the system state"
    command = [bash_path(), (GCP_DIR / "run_job.sh").as_posix(), *args]
    if signal_to is not None:
        # set -m gives run_job.sh its own process group, so "group" reaches only it and its children.
        target = '"$pid"' if signal_to == "script" else '-- -"$pid"'
        wrapper = ('set -m; bash "$0" "$@" & pid=$!; '
                   'for i in $(seq 1 100); do [ -f "$RUN_DIR/runner_started" ] && break; sleep 0.2; done; '
                   f'sleep 1; kill -TERM {target}; wait "$pid"')
        command = [bash_path(), "-c", wrapper, *command[1:]]
    result = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    status_path = storage / "logs" / "job_status.json"
    try:
        state = json.loads(status_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    return result, state


def shutdown_count(tmp_path: Path) -> int:
    path = tmp_path / "shutdown_calls"
    return len(path.read_text().splitlines()) if path.exists() else 0


def call_count(tmp_path: Path) -> int:
    path = tmp_path / "count"
    return int(path.read_text()) if path.exists() else 0


def test_run_job_reruns_until_complete(tmp_path: Path) -> None:
    result, state = run_job(tmp_path, {"COMPLETE_ON": "3"})
    assert result.returncode == 0, result.stderr
    assert call_count(tmp_path) == 3
    assert state["state"] == "complete" and state["executions"] == 3
    assert shutdown_count(tmp_path) == 1


def test_run_job_stops_at_first_failure(tmp_path: Path) -> None:
    result, state = run_job(tmp_path, {"FAIL_ON": "2"})
    assert result.returncode == 1
    assert call_count(tmp_path) == 2
    assert state["state"] == "failed" and state["reason"] == "notebook_error"
    assert state["last_notebook"].endswith("-2.ipynb")
    assert shutdown_count(tmp_path) == 1


def test_run_job_stops_without_progress(tmp_path: Path) -> None:
    result, state = run_job(tmp_path, {"NEP_MAX_EXECUTIONS": "3"})
    assert result.returncode == 1
    assert call_count(tmp_path) == 3
    assert state["state"] == "failed" and state["reason"] == "no_progress"
    assert state["executions"] == 3
    assert shutdown_count(tmp_path) == 1


def test_run_job_keeps_job_id(tmp_path: Path) -> None:
    _, state = run_job(tmp_path, {"COMPLETE_ON": "1"}, job_id="J1")
    assert state["job_id"] == "J1" and state["state"] == "complete"


@pytest.mark.parametrize(
    ("metadata_job_id", "outcome", "calls"),
    [
        ("J2", {"COMPLETE_ON": "1"}, (0, 1)),  # a queued job: reboot, which keeps the GPU
        ("J1", {"COMPLETE_ON": "1"}, (1, 0)),  # no other job: shut down
        ("J2", {"FAIL_ON": "1"}, (1, 0)),  # a failed job never hands over
    ],
)
def test_run_job_reboots_only_for_a_queued_job(
    tmp_path: Path, metadata_job_id: str, outcome: dict[str, str], calls: tuple[int, int]
) -> None:
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "nep-job-id").write_text(metadata_job_id)
    result, _ = run_job(tmp_path, outcome, job_id="J1")
    reboots = tmp_path / "reboot_calls"
    reboot_count = len(reboots.read_text().splitlines()) if reboots.exists() else 0
    assert (shutdown_count(tmp_path), reboot_count) == calls, result.stderr


def test_run_job_skips_when_already_complete(tmp_path: Path) -> None:
    complete = tmp_path / "storage" / "qwen" / "runs_complete.json"
    complete.parent.mkdir(parents=True, exist_ok=True)
    complete.write_text("{}")
    result, state = run_job(tmp_path)
    assert result.returncode == 0, result.stderr
    assert call_count(tmp_path) == 0
    assert state["state"] == "complete"


def test_run_job_usage_error_still_shuts_down(tmp_path: Path) -> None:
    result, _ = run_job(tmp_path, args=("bogus", "qwen"))
    assert result.returncode == 2
    assert shutdown_count(tmp_path) == 1


def test_run_job_missing_storage_root_still_shuts_down(tmp_path: Path) -> None:
    result, _ = run_job(tmp_path, drop=("NEP_STORAGE_ROOT",))
    assert result.returncode == 2
    assert call_count(tmp_path) == 0
    assert shutdown_count(tmp_path) == 1


def test_run_job_corrupt_old_status_still_finishes(tmp_path: Path) -> None:
    result, state = run_job(tmp_path, {"COMPLETE_ON": "1"}, old_status="{not json")
    assert result.returncode == 0, result.stderr
    assert state["state"] == "complete" and state["job_id"] == ""
    assert shutdown_count(tmp_path) == 1


def test_run_job_rejects_non_integer_max_executions(tmp_path: Path) -> None:
    result, _ = run_job(tmp_path, {"NEP_MAX_EXECUTIONS": "three"})
    assert result.returncode == 2
    assert call_count(tmp_path) == 0
    assert shutdown_count(tmp_path) == 1


def test_run_job_failed_status_write_still_shuts_down(tmp_path: Path) -> None:
    result, _ = run_job(tmp_path, {"NEP_PYTHON_BIN": "false"})  # every status write fails
    assert result.returncode != 0
    assert shutdown_count(tmp_path) == 1


def run_job_log(tmp_path: Path) -> str:
    return (tmp_path / "storage" / "logs" / "run_job-train-qwen.log").read_text()


@pytest.mark.parametrize("signal_to", ["script", "group"])
def test_run_job_sigterm_mid_notebook_leaves_running(tmp_path: Path, signal_to: str) -> None:
    """A machine stop sends SIGTERM. That is an interruption: the next boot must resume the job."""
    result, state = run_job(tmp_path, {"HANG_ON": "1", "HANG_SECONDS": "5"}, signal_to=signal_to,
                            old_status='{"job_id": "J1", "state": "running"}')
    assert result.returncode == 143, result.stdout + result.stderr
    assert state["state"] == "running" and state["job_id"] == "J1", state
    assert shutdown_count(tmp_path) == 1
    log = run_job_log(tmp_path)
    assert "SIGTERM" in log and "exit code 0" not in log, log


def test_run_job_notebook_error_while_stopping_leaves_running(tmp_path: Path) -> None:
    """The notebook can die from the stop before run_job.sh gets its own signal (exit code 1)."""
    result, state = run_job(tmp_path, {"FAIL_ON": "1", "SYSTEM_STATE": "stopping"},
                            old_status='{"job_id": "J1", "state": "running"}')
    assert result.returncode == 143
    assert state["state"] == "running" and state["job_id"] == "J1", state
    assert shutdown_count(tmp_path) == 1
    assert state["reason"] == "" and "stopping" in run_job_log(tmp_path)


def test_run_job_runner_error_keeps_progress(tmp_path: Path) -> None:
    """When the final write fails, the fallback runner_error keeps the executions and the notebook."""
    python = write_stub(tmp_path / "python.sh", PYTHON_STUB)
    # Call 1 writes running, call 2 (complete) fails, call 3 is the fallback in the EXIT trap.
    extra = {"COMPLETE_ON": "1", "NEP_PYTHON_BIN": python.as_posix(), "PY_FAIL_ON": "2",
             "REAL_PYTHON": Path(sys.executable).as_posix()}
    result, state = run_job(tmp_path, extra, job_id="J1")
    assert result.returncode != 0
    assert state["state"] == "failed" and state["reason"] == "runner_error", state
    assert state["executions"] == 1 and state["last_notebook"].endswith("-1.ipynb"), state
    assert state["job_id"] == "J1"
    assert shutdown_count(tmp_path) == 1


def test_run_job_failed_status_write_keeps_the_old_file(tmp_path: Path) -> None:
    """A failing python must not replace job_status.json with an empty file."""
    old = '{"job_id": "J1", "state": "running"}'
    result, _ = run_job(tmp_path, {"NEP_PYTHON_BIN": "false"}, old_status=old)
    assert result.returncode != 0
    assert (tmp_path / "storage" / "logs" / "job_status.json").read_text() == old
    assert shutdown_count(tmp_path) == 1


def run_startup(tmp_path: Path, snippet: str, meta: dict[str, str], status: str | None = None,
                bundle: bool = True, extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Source startup.sh in bash and run a snippet. Never runs main, so nothing touches the machine."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(exist_ok=True)
    for key, value in meta.items():
        (meta_dir / key).write_text(value)
    storage = tmp_path / "storage"
    (storage / "logs").mkdir(parents=True, exist_ok=True)
    if status is not None:
        (storage / "logs" / "job_status.json").write_text(status)
    bundle_path = tmp_path / "repo.bundle"
    if bundle:
        bundle_path.write_text("x")
    env = {
        **os.environ,
        "NEP_METADATA_DIR": meta_dir.as_posix(), "NEP_STORAGE_ROOT": storage.as_posix(),
        "NEP_BUNDLE": bundle_path.as_posix(), "NEP_PYTHON_BIN": Path(sys.executable).as_posix(),
        # Never reach a real shutdown: on Windows `shutdown -h` hibernates the machine.
        "NEP_SHUTDOWN_CMD": "false", "NEP_SHUTDOWN_LATER_CMD": "false", "NEP_SHUTDOWN_CANCEL_CMD": "false",
        **(extra or {}),
    }
    for name in ("NEP_SHUTDOWN_CMD", "NEP_SHUTDOWN_LATER_CMD", "NEP_SHUTDOWN_CANCEL_CMD"):
        assert env[name] == "false", "tests must never run a real shutdown"
    return subprocess.run(
        [bash_path(), "-c", f'source "{(GCP_DIR / "startup.sh").as_posix()}"; {snippet}'],
        cwd=REPO, env=env, capture_output=True, text=True,
    )


def decide(tmp_path: Path, meta: dict[str, str], status: str | None = None, bundle: bool = True) -> str:
    result = run_startup(tmp_path, "decide_action", meta, status, bundle)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_decide_wait_without_job(tmp_path: Path) -> None:
    assert decide(tmp_path, {"nep-job-id": "J1"}) == "wait"


def test_decide_wait_without_bundle(tmp_path: Path) -> None:
    meta = {"nep-job": "train", "nep-job-id": "J1"}
    assert decide(tmp_path, meta, bundle=False) == "wait"


def test_decide_start_on_new_job_id(tmp_path: Path) -> None:
    meta = {"nep-job": "train", "nep-job-id": "J2"}
    assert decide(tmp_path, meta, '{"job_id": "J1", "state": "failed"}') == "start"


def test_decide_start_without_status_file(tmp_path: Path) -> None:
    assert decide(tmp_path, {"nep-job": "train", "nep-job-id": "J1"}) == "start"


def test_decide_resume_when_running(tmp_path: Path) -> None:
    meta = {"nep-job": "train", "nep-job-id": "J1"}
    assert decide(tmp_path, meta, '{"job_id": "J1", "state": "running"}') == "resume"


@pytest.mark.parametrize("state", ["complete", "failed"])
def test_decide_idle_after_complete(tmp_path: Path, state: str) -> None:
    meta = {"nep-job": "train", "nep-job-id": "J1"}
    assert decide(tmp_path, meta, f'{{"job_id": "J1", "state": "{state}"}}') == "idle"


@pytest.mark.parametrize("status", ["{not json", '{"state": "running"}', "[]", '{"job_id": ""}'])
def test_decide_idle_on_unreadable_status(tmp_path: Path, status: str) -> None:
    meta = {"nep-job": "train", "nep-job-id": "J1"}
    assert decide(tmp_path, meta, status) == "idle"


def test_decide_unaffected_by_a_live_session(tmp_path: Path) -> None:
    meta = {"nep-job": "train", "nep-job-id": "J1"}
    result = run_startup(tmp_path, "decide_action", meta, '{"job_id": "J1", "state": "running"}',
                         extra={"NEP_TMUX_CMD": "true"})
    assert result.stdout.strip() == "resume"


def test_job_session_alive_uses_tmux_cmd(tmp_path: Path) -> None:
    alive = run_startup(tmp_path, "job_session_alive", {}, extra={"NEP_TMUX_CMD": "true"})
    dead = run_startup(tmp_path, "job_session_alive", {}, extra={"NEP_TMUX_CMD": "false"})
    assert alive.returncode == 0 and dead.returncode == 1


def test_meta_is_empty_for_an_absent_key(tmp_path: Path) -> None:
    result = run_startup(tmp_path, "meta nep-training-stopped", {})
    assert result.returncode == 0 and result.stdout == ""


def test_sourcing_does_not_run_main(tmp_path: Path) -> None:
    result = run_startup(tmp_path, "true", {"nep-job": "train"})
    assert result.returncode == 0, result.stderr
    assert list((tmp_path / "storage" / "logs").glob("boot-*")) == []


def test_startup_defaults_match_gcp_env() -> None:
    """startup.sh does not source gcp.env, so its inline values must equal gcp.env's.

    The machine paths have other names in gcp.env (VM_*), so a local NEP_STORAGE_ROOT
    cannot reach gcp.sh's remote commands.
    """
    pairs = {  # name in startup.sh: name in gcp.env
        "NEP_UV_VERSION": "NEP_UV_VERSION", "NEP_PYTHON": "NEP_PYTHON", "NEP_UV_EXTRAS": "NEP_UV_EXTRAS",
        "NEP_MAX_EXECUTIONS": "NEP_MAX_EXECUTIONS",
        "NEP_REPO_DIR": "VM_REPO_DIR", "NEP_BUNDLE": "VM_BUNDLE", "NEP_STORAGE_ROOT": "VM_STORAGE_ROOT",
        "NEP_LOCAL_ROOT": "VM_LOCAL_ROOT", "NEP_HF_HOME": "VM_HF_HOME",
    }
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NEP_", "VM_"))}

    def values(script: str, names: list[str]) -> list[str]:
        dump = "; ".join(f'printf "%s\\n" "${n}"' for n in names)
        result = subprocess.run([bash_path(), "-c", f'set -u; source "{(GCP_DIR / script).as_posix()}"; {dump}'],
                                cwd=REPO, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()

    startup = dict(zip(pairs, values("startup.sh", list(pairs))))
    gcp_env = dict(zip(pairs, values("gcp.env", list(pairs.values()))))
    assert len(startup) == len(pairs) and startup == gcp_env


def test_decide_idle_logs_how_to_recover(tmp_path: Path) -> None:
    meta = {"nep-job": "train", "nep-job-id": "J1"}
    result = run_startup(tmp_path, "decide_action", meta, "{not json")
    assert result.stdout.strip() == "idle"
    assert "delete" in result.stderr and "job_status.json" in result.stderr


def msys_path(path: Path) -> str:
    """Path in the form bash accepts inside PATH: /c/dir on Windows, unchanged elsewhere."""
    posix = path.as_posix()
    return f"/{posix[0].lower()}{posix[2:]}" if sys.platform == "win32" else posix


def run_main(tmp_path: Path, git_fails: bool, tmux_new_body: str = 'echo x >> "$RUN_DIR/tmux_new"',
             stopped: str | None = None, session_alive: bool = False,
             as_text: bool = False) -> subprocess.CompletedProcess:
    """Run main of startup.sh with PATH stubs.

    Every shutdown variable points at a stub: on Windows a real `shutdown -h` hibernates the machine.
    session_alive makes `tmux has-session` succeed (a job is still running). as_text hands bash the
    script text with `bash -c` instead of the file.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "nvidia-smi": "exit 0",
        "apt-get": "exit 100",
        "curl": "exit 1",
        "git": 'echo "$*" >> "$RUN_DIR/git_calls"\n'
               + ('[ "$1" = "-C" ] && [ "$3" = "checkout" ] && exit 128\nexit 0' if git_fails else "exit 0"),
        "uv": 'echo uv >> "$RUN_DIR/uv_calls"',
        "tmux": (f'case "$1" in has-session) exit {0 if session_alive else 1};; '
                 f'new-session) {tmux_new_body}; exit 0;; esac'),
        "later": 'echo x >> "$RUN_DIR/later_calls"',
        "cancel": 'echo x >> "$RUN_DIR/cancel_calls"',
        "now": 'echo x >> "$RUN_DIR/now_calls"',
        "flock": "exit 0",
        # GNU timeout is on the GCP machine but not on macOS, where wait_for_gpu would then loop for 10 minutes.
        "timeout": 'shift; exec "$@"',
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_bytes(f"#!/usr/bin/env bash\n{body}\n".encode())
        path.chmod(0o755)
    (tmp_path / "repo" / ".git").mkdir(parents=True)  # so sync_code takes the fetch path
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    for key, value in {"nep-job": "train", "nep-family": "qwen", "nep-job-id": "J1", "nep-commit": "abc"}.items():
        (meta_dir / key).write_text(value)
    if stopped is not None:
        (meta_dir / "nep-training-stopped").write_text(stopped)
    (tmp_path / "repo.bundle").write_text("x")
    env = {
        **os.environ,
        "STUB_BIN": msys_path(bin_dir),
        "RUN_DIR": tmp_path.as_posix(),
        "NEP_METADATA_DIR": meta_dir.as_posix(), "NEP_STORAGE_ROOT": (tmp_path / "storage").as_posix(),
        "NEP_BUNDLE": (tmp_path / "repo.bundle").as_posix(), "NEP_REPO_DIR": (tmp_path / "repo").as_posix(),
        "NEP_LOCK_FILE": (tmp_path / "lock").as_posix(), "NEP_FLOCK_CMD": (bin_dir / "flock").as_posix(),
        "NEP_UV_BIN": (bin_dir / "uv").as_posix(), "NEP_PYTHON_BIN": Path(sys.executable).as_posix(),
        "NEP_SHUTDOWN_CMD": (bin_dir / "now").as_posix(),
        "NEP_SHUTDOWN_LATER_CMD": (bin_dir / "later").as_posix(),
        "NEP_SHUTDOWN_CANCEL_CMD": (bin_dir / "cancel").as_posix(),
    }
    for name in ("NEP_SHUTDOWN_CMD", "NEP_SHUTDOWN_LATER_CMD", "NEP_SHUTDOWN_CANCEL_CMD"):
        assert env[name].startswith(bin_dir.as_posix()), "tests must never run a real shutdown"
    # Git Bash puts /mingw64/bin ahead of PATH, so the stubs are put first from inside bash.
    run = 'exec bash -c "$(cat "$0")"' if as_text else 'exec bash "$0"'
    return subprocess.run([bash_path(), "-c", f'PATH="$STUB_BIN:$PATH"; {run}', (GCP_DIR / "startup.sh").as_posix()],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=120)


def test_main_schedules_shutdown_when_setup_fails(tmp_path: Path) -> None:
    """A failing git checkout must stop main, schedule one delayed shutdown, and start no job."""
    result = run_main(tmp_path, git_fails=True)
    assert result.returncode != 0
    assert (tmp_path / "later_calls").read_text().count("x") == 1
    for name in ("tmux_new", "cancel_calls", "now_calls", "uv_calls"):
        assert not (tmp_path / name).exists(), name


def test_main_start_keeps_the_lock_out_of_tmux(tmp_path: Path) -> None:
    """tmux daemonises and would keep fd 9 (the lock) for the whole job, so new-session must not get it."""
    probe = '{ : >&9; } 2>/dev/null && echo leaked > "$RUN_DIR/fd9"; echo x >> "$RUN_DIR/tmux_new"'
    result = run_main(tmp_path, git_fails=False, tmux_new_body=probe)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "tmux_new").read_text().count("x") == 1
    assert not (tmp_path / "fd9").exists(), "fd 9 leaked into tmux"
    assert not (tmp_path / "later_calls").exists()  # job started: no shutdown scheduled here


@pytest.mark.parametrize("stopped", ["2", "yes; reboot"])
def test_main_rejects_a_bad_training_stopped(tmp_path: Path, stopped: str) -> None:
    result = run_main(tmp_path, git_fails=False, stopped=stopped)
    assert result.returncode != 0
    assert not (tmp_path / "tmux_new").exists()
    assert (tmp_path / "later_calls").read_text().count("x") == 1


def test_main_leaves_a_live_job_alone(tmp_path: Path) -> None:
    """While the tmux session "job" exists, main touches no code, starts nothing and schedules nothing."""
    result = run_main(tmp_path, git_fails=False, session_alive=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("git_calls", "uv_calls", "tmux_new", "later_calls", "cancel_calls", "now_calls"):
        assert not (tmp_path / name).exists(), name
    assert "a job is still running" in result.stdout


def test_main_runs_when_given_as_script_text(tmp_path: Path) -> None:
    """A runner that passes the script text to `bash -c` must still run main, never skip it silently."""
    result = run_main(tmp_path, git_fails=False, as_text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "tmux_new").read_text().count("x") == 1


def test_budget_dry_run_flags(stub: dict[str, str]) -> None:
    result = run_gcp(["budget"], {**stub, "GCP_DRY_RUN": "1"})
    assert result.returncode == 0, result.stderr
    for part in (
        "--billing-account=STUB-ACCOUNT", "--display-name=nep-gpu", "--budget-amount=100USD",
        "--threshold-rule=percent=0.5", "--threshold-rule=percent=0.8",
        "--filter-projects=projects/424242", "--credit-types-treatment=exclude-all-credits",
        "services enable billingbudgets.googleapis.com",
    ):
        assert part in result.stdout, part
    assert "budgets create" not in stub_log(stub)  # a dry run only prints it


def test_budget_exists_is_a_no_op(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "budgets").write_text("billingAccounts/STUB-ACCOUNT/budgets/1\n")
    result = run_gcp(["budget"], stub)
    assert result.returncode == 0, result.stderr
    assert "budget exists" in result.stdout
    assert "budgets create" not in stub_log(stub)


def test_budget_prints_console_steps_when_create_fails(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "budget_create_fails").write_text("")
    result = run_gcp(["budget"], stub)
    assert result.returncode == 1
    assert "Budgets & alerts" in result.stderr
    assert "100USD" in result.stderr and "0.5 0.8" in result.stderr  # the values of gcp.env


def test_budget_prints_console_steps_when_enable_fails(stub: dict[str, str]) -> None:
    Path(stub["STUB_DIR"], "enable_fails").write_text("")
    result = run_gcp(["budget"], stub)
    assert result.returncode == 1
    assert "enable denied" in result.stderr  # gcloud's own error stays visible
    assert "Budgets & alerts" in result.stderr
    assert "budgets create" not in stub_log(stub)


def test_no_identifiers_in_committed_files() -> None:
    """No billing account ID, literal project name or email in training/gcp/*."""
    patterns = [
        r"billingAccounts/[A-Za-z0-9]", r"projects/[a-z][a-z0-9-]+", r"[\w.+-]+@[\w-]+\.[\w.]+",
        r"\b[0-9A-F]{6}-[0-9A-F]{6}-[0-9A-F]{6}\b",  # a bare billing account ID
    ]
    for path in sorted(GCP_DIR.iterdir()):
        text = path.read_text(encoding="utf-8")
        for pattern in patterns:
            assert not re.search(pattern, text), f"{path.name} matches {pattern}"
        # A variable named *PROJECT* set to a literal, also as the default in ${VAR:-literal}, is an
        # identifier. Only the public image project is allowed.
        assignment = r"^\s*(?:export\s+)?(\w*PROJECT\w*)=[\"']?(?:\$\{\w+:-)?([^\s\"'$}][^\s\"'}]*)"
        for match in re.finditer(assignment, text, re.M):
            name, value = match.groups()
            assert (name, value) == ("NEP_IMAGE_PROJECT", "deeplearning-platform-release"), match.group(0)
