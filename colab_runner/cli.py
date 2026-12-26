"""CLI orchestrator for running repository trainers on Google Colab GPUs."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import TextIO

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
ALLOC_SCRIPT = PACKAGE_DIR / "alloc.py"
REMOTE_HELPER_LOCAL = PACKAGE_DIR / "remote.py"
REMOTE_HELPER_PATH = "/content/colab_remote.py"

REMOTE_DIR = "/content/tetris"
REMOTE_RUNS_DIR = f"{REMOTE_DIR}/runs"
REMOTE_ARCHIVE = "/content/tetris_repo.tar.gz"
REMOTE_JOB_LOG = f"{REMOTE_RUNS_DIR}/job.log"
REMOTE_META_FILES = {"job.log", "job.pid", "job.exit", "job.known", "job_spec.json"}

DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs"
DEFAULT_QUOTA_PROJECT = "gen-lang-client-0881044613"
SUPPORTED_GPUS = ("T4", "L4", "G4", "A100", "H100")


class _RunLogger:
    """Write timestamped runner logs and raw remote output to terminal and file."""

    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = log_path
        self._start = time.monotonic()
        self._fh: TextIO = log_path.open("w", encoding="utf-8", buffering=1)

    def info(self, msg: str, *, stderr: bool = False) -> None:
        """Emit a timestamped `[colab_run]` line to console and log file."""
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        elapsed = time.monotonic() - self._start
        line = f"[{ts} +{elapsed:6.1f}s] [colab_run] {msg}\n"
        stream = sys.stderr if stderr else sys.stdout
        stream.write(line)
        stream.flush()
        self._fh.write(line)

    def write_raw(self, text: str) -> None:
        """Mirror raw remote command output to stdout and log file."""
        sys.stdout.write(text)
        sys.stdout.flush()
        self._fh.write(text)

    def close(self) -> None:
        """Close the underlying log file handle."""
        self._fh.close()


@dataclass
class RunResult:
    """Summary of one remote trainer execution."""

    index: int
    command: str
    duration_s: float
    status: str
    artifacts: list[Path]


def _run_local(
    cmd: list[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run a local CLI command, streaming output directly."""
    return subprocess.run(cmd, check=check, text=True)


def _upload_remote_helper(session: str) -> None:
    """Upload `colab_runner/remote.py` to `/content/colab_remote.py`."""
    _run_local(
        [
            "colab",
            "upload",
            "-s",
            session,
            str(REMOTE_HELPER_LOCAL),
            REMOTE_HELPER_PATH,
        ]
    )


def _remote_call_snippet(func_name: str, **kwargs: object) -> str:
    """Build a minimal snippet calling `colab_remote.<func_name>`."""
    args_json = json.dumps(kwargs)
    return (
        "import importlib.util, json\n"
        f"_s = importlib.util.spec_from_file_location('colab_remote', {REMOTE_HELPER_PATH!r})\n"
        "_m = importlib.util.module_from_spec(_s)\n"
        "_s.loader.exec_module(_m)\n"
        f"_m.{func_name}(**json.loads({args_json!r}))\n"
    )


def _colab_exec_helper(
    session: str,
    func_name: str,
    *,
    timeout: int = 600,
    capture: bool = False,
    **kwargs: object,
) -> subprocess.CompletedProcess[str]:
    """Invoke a function in `/content/colab_remote.py` via `colab exec`."""
    code = _remote_call_snippet(func_name, **kwargs)
    return subprocess.run(
        ["colab", "exec", "-s", session, "--timeout", str(timeout)],
        input=code,
        text=True,
        capture_output=capture,
        check=True,
    )


def _stream_remote_shell(
    session: str,
    bash_cmd: str,
    timeout: int,
    *,
    logger: _RunLogger | None = None,
) -> None:
    """Run a bash command remotely via `colab_remote.run_shell`, streaming output."""
    code = _remote_call_snippet("run_shell", cmd=bash_cmd)
    cmd = ["colab", "exec", "-s", session, "--timeout", str(timeout)]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(code)
    proc.stdin.close()
    for line in proc.stdout:
        if logger is not None:
            logger.write_raw(line)
        else:
            sys.stdout.write(line)
            sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _build_repo_archive(archive_path: Path) -> None:
    """Create a minimal tarball of repo code, lockfile, and Linux wheels."""
    exclude_names = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}

    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if any(part in exclude_names for part in parts) or info.name.endswith(".pyc"):
            return None
        return info

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(REPO_ROOT / "rl", arcname="rl", filter=_filter)
        for py_file in sorted(REPO_ROOT.glob("*.py")):
            tar.add(py_file, arcname=py_file.name)
        for meta_file in ("pyproject.toml", "uv.lock"):
            tar.add(REPO_ROOT / meta_file, arcname=meta_file)
        wheels_dir = REPO_ROOT / "wheels"
        if wheels_dir.is_dir():
            linux_wheels = sorted(
                {
                    *wheels_dir.glob("*linux_x86_64*.whl"),
                    *wheels_dir.glob("*manylinux*.whl"),
                }
            )
            for whl in linux_wheels:
                tar.add(whl, arcname=f"wheels/{whl.name}")


def _resolve_local_checkpoint(raw_path: str) -> Path:
    """Resolve a `--resume` checkpoint path locally and fail fast if missing."""
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    if not candidate.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found locally: {candidate}")
    return candidate


def _extract_resume_path(command: list[str]) -> tuple[list[str], Path | None]:
    """If `--resume <path>` points to a local file, return its Path and rewrite it."""
    updated = list(command)
    for i, token in enumerate(updated):
        if token == "--resume" and i + 1 < len(updated):
            candidate = _resolve_local_checkpoint(updated[i + 1])
            updated[i + 1] = f"{REMOTE_RUNS_DIR}/{candidate.name}"
            return updated, candidate
        if token.startswith("--resume="):
            candidate = _resolve_local_checkpoint(token.split("=", 1)[1])
            updated[i] = f"--resume={REMOTE_RUNS_DIR}/{candidate.name}"
            return updated, candidate
    return updated, None


def _ensure_cuda_device(command: list[str]) -> list[str]:
    """Default `--device cuda` when the caller did not specify one."""
    if any(tok == "--device" or tok.startswith("--device=") for tok in command):
        return command
    return [*command, "--device", "cuda"]


def _ensure_no_remote_test(command: list[str]) -> list[str]:
    """Default `--test-episodes 0` on Colab so GPU VMs skip CPU-bound real NES tests."""
    if not command:
        return command
    script = Path(command[0]).name
    if script != "train_afterstate_ppo.py":
        return command
    if any(
        tok == "--test-episodes" or tok.startswith("--test-episodes=")
        for tok in command
    ):
        return command
    return [*command, "--test-episodes", "0"]


def _resolve_colab_python() -> Path:
    """Locate the Python interpreter installed alongside the `colab` CLI."""
    colab_bin = shutil.which("colab")
    if colab_bin is not None:
        sibling = Path(colab_bin).resolve().parent / "python"
        if sibling.is_file():
            return sibling
    fallback = Path.home() / ".local/share/uv/tools/google-colab-cli/bin/python"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        "Could not locate google-colab-cli Python interpreter next to `colab`."
    )


def _create_session_public_api(
    session: str,
    gpu: str,
    quota_project: str,
    *,
    timeout_s: int = 180,
) -> None:
    """Allocate a Colab GPU runtime via `colab_runner/alloc.py`."""
    colab_python = _resolve_colab_python()
    _run_local(
        [
            str(colab_python),
            str(ALLOC_SCRIPT),
            "--session",
            session,
            "--gpu",
            gpu,
            "--quota-project",
            quota_project,
            "--timeout",
            str(timeout_s),
        ]
    )


def _session_exists(session: str) -> bool:
    """Return True if a locally tracked Colab session with the exact name is active."""
    res = subprocess.run(
        ["colab", "status", "-s", session],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def _list_remote_runs(session: str) -> set[str]:
    """Return the set of filenames currently in `/content/tetris/runs/` via REST."""
    res = subprocess.run(
        ["colab", "ls", "-s", session, REMOTE_RUNS_DIR],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}".lower()
        if "404" in combined or "not found" in combined or "no such file" in combined:
            return set()
        raise RuntimeError(
            f"Could not list remote runs via `colab ls` (rc={res.returncode}):\n"
            f"{res.stdout}{res.stderr}"
        )
    names: set[str] = set()
    for line in res.stdout.splitlines():
        entry = line.strip()
        if not entry or entry.endswith("/") or entry.startswith("[colab]"):
            continue
        names.add(entry)
    return names


def _download_new_artifacts(
    session: str,
    before: set[str],
    output_dir: Path,
) -> list[Path]:
    """Download newly created files from remote `runs/`."""
    after = _list_remote_runs(session)
    new_files = sorted(after - before)
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for name in new_files:
        remote_path = f"{REMOTE_RUNS_DIR}/{name}"
        local_path = output_dir / name
        print(f"[colab_run] Downloading {name} -> {local_path}")
        _run_local(["colab", "download", "-s", session, remote_path, str(local_path)])
        downloaded.append(local_path)
    return downloaded


def _load_batch_commands(batch_path: Path) -> list[list[str]]:
    """Parse a batch file containing one trainer command per non-comment line."""
    if not batch_path.is_file():
        raise FileNotFoundError(f"Batch file not found: {batch_path}")
    commands: list[list[str]] = []
    for line in batch_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        commands.append(shlex.split(stripped))
    if not commands:
        raise ValueError(f"Batch file contains no runnable commands: {batch_path}")
    return commands


def _print_usage() -> None:
    """Display current Colab compute-unit balance and burn rate."""
    _run_local(["colab", "usage"], check=False)


def _stop_session_safely(session: str, *, retries: int = 3) -> None:
    """Stop a Colab session with retries and verify it is no longer active."""
    for attempt in range(1, retries + 1):
        print(
            f"[colab_run] Stopping session '{session}' (attempt {attempt}/{retries})..."
        )
        _run_local(["colab", "stop", "-s", session], check=False)
        if not _session_exists(session):
            print(f"[colab_run] Confirmed session '{session}' is stopped.")
            _print_usage()
            return
        if attempt < retries:
            time.sleep(2 * attempt)
    print(
        f"[colab_run] WARNING: could not confirm '{session}' stopped. "
        f"Run `colab stop -s {session}` (or `colab stop --all`) manually.",
        file=sys.stderr,
    )
    _print_usage()


def _attach_remote_job(
    session: str,
    output_dir: Path,
    idle_timeout: int,
    *,
    keep_session: bool,
    logger: _RunLogger,
) -> int:
    """Reconnect to a detached Colab job, stream logs until exit, download, and stop."""
    if not _session_exists(session):
        logger.info(f"Session '{session}' is not active.", stderr=True)
        return 1

    _upload_remote_helper(session)
    code = _remote_call_snippet("watch_job")
    cmd = ["colab", "exec", "-s", session, "--timeout", str(idle_timeout)]
    known_runs = set(REMOTE_META_FILES)
    job_rc: int | None = None
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(code)
    proc.stdin.close()
    for line in proc.stdout:
        if line.startswith("__KNOWN__:"):
            raw = line.removeprefix("__KNOWN__:").strip()
            if raw:
                known_runs.update(name for name in raw.split(",") if name)
            continue
        if line.startswith("__JOB_EXIT__:"):
            job_rc = int(line.removeprefix("__JOB_EXIT__:").strip() or "0")
            continue
        logger.write_raw(line)
    exec_rc = proc.wait()
    if job_rc is None:
        logger.info(
            f"Disconnected while watching '{session}' (rc={exec_rc}). "
            f"VM left running; re-run `--attach --session {session}` to resume.",
            stderr=True,
        )
        return 1

    t_dl = time.monotonic()
    downloaded = _download_new_artifacts(session, known_runs, output_dir)
    if downloaded:
        logger.info(
            f"Downloaded {len(downloaded)} artifact(s) to {output_dir} "
            f"({time.monotonic() - t_dl:.1f}s)."
        )
    else:
        logger.info("No new artifacts found in remote runs/.")

    if keep_session:
        logger.info(f"Keeping session '{session}' alive (--keep-session).")
    else:
        _stop_session_safely(session)
    return job_rc


def _show_remote_status(session: str, idle_timeout: int, *, tail: int = 20) -> int:
    """Print detached job state, GPU utilization, remote runs/, and log tail."""
    if not _session_exists(session):
        print(f"[colab_run] Session '{session}' is not active.", file=sys.stderr)
        return 1
    _upload_remote_helper(session)
    res = _colab_exec_helper(
        session, "status", timeout=idle_timeout, capture=True, tail=tail
    )
    sys.stdout.write(res.stdout)
    sys.stdout.flush()
    return 0


def _pull_remote_logs(session: str, output_dir: Path, *, tail: int = 0) -> int:
    """Download remote `job.log` locally without stopping the VM."""
    if not _session_exists(session):
        print(f"[colab_run] Session '{session}' is not active.", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)
    local_log = output_dir / f"{session}-job.log"
    _run_local(["colab", "download", "-s", session, REMOTE_JOB_LOG, str(local_log)])
    print(f"[colab_run] Saved remote log -> {local_log}")
    if tail > 0:
        lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"--- tail -n {min(tail, len(lines))} / {len(lines)} ---")
        for line in lines[-tail:]:
            print(line)
    return 0


def _install_signal_handlers() -> None:
    """Convert SIGTERM into KeyboardInterrupt so `finally` always stops the VM."""

    def _handle_sigterm(_signum: int, _frame: FrameType | None) -> None:
        raise KeyboardInterrupt("Received SIGTERM")

    signal.signal(signal.SIGTERM, _handle_sigterm)


def _print_summary(results: list[RunResult]) -> None:
    """Print a compact summary table for all executed runs."""
    print("\n[colab_run] Summary:")
    for item in results:
        print(
            f"  [{item.index}] {item.status:<6} {item.duration_s:7.1f}s "
            f"({len(item.artifacts)} files)  {item.command}"
        )


def _build_setup_cmd(*, no_sync: bool) -> str:
    """Build the single remote setup command (unpack, sync env, wheels, snapshot)."""
    parts = [
        f"mkdir -p {shlex.quote(REMOTE_RUNS_DIR)}",
        f"tar -xzf {shlex.quote(REMOTE_ARCHIVE)} -C {shlex.quote(REMOTE_DIR)}",
        f"cd {shlex.quote(REMOTE_DIR)}",
    ]
    if not no_sync:
        parts.append("uv sync --frozen")
    parts.extend(
        [
            (
                "if ls wheels/*.whl >/dev/null 2>&1; then "
                "uv pip install --python .venv/bin/python --force-reinstall --no-deps wheels/*.whl; fi"
            ),
            "echo '--- REMOTE ENV ---'",
            (
                'uv run --no-sync python -c "import sys, torch; '
                "gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'; "
                "print(f'python={sys.version.split()[0]} torch={torch.__version__} "
                "cuda={torch.cuda.is_available()} gpu={gpu}')\""
            ),
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
            'echo "cpus=$(nproc)"',
            "free -h | sed -n '1,2p'",
            "df -h /content | tail -n 1",
            "echo '------------------'",
        ]
    )
    return "set -e && " + " && ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one or more repo training CLIs on a Google Colab GPU using "
            "`uv sync --frozen`, streaming logs and syncing new `runs/*` artifacts back locally."
        ),
        epilog=(
            "Examples:\n"
            "  Single detached run (safe to close laptop):\n"
            "    uv run python -m colab_runner --gpu L4 --session exp25 --detach -- "
            "train_afterstate_ppo.py --sim --total-pieces 819200\n\n"
            "  Check status / pull logs / attach:\n"
            "    uv run python -m colab_runner --status --session exp25 --tail 25\n"
            "    uv run python -m colab_runner --logs --session exp25\n"
            "    uv run python -m colab_runner --attach --session exp25"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--gpu",
        type=str.upper,
        default="L4",
        choices=SUPPORTED_GPUS,
        help="Colab GPU accelerator (default: L4).",
    )
    parser.add_argument("--session", type=str, default="tetris-colab")
    parser.add_argument(
        "--quota-project",
        type=str,
        default=os.environ.get("COLAB_QUOTA_PROJECT", DEFAULT_QUOTA_PROJECT),
        help=(
            "GCP project for Colab Public API allocation (`X-Goog-User-Project`). "
            "Set empty string '' to fall back to `colab new`."
        ),
    )
    parser.add_argument(
        "--batch",
        type=Path,
        default=None,
        help="Path to a text file with one trainer command per line (# comments allowed).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="In batch mode, keep running remaining commands if one fails.",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Do not terminate the Colab VM after the run finishes.",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip `uv sync --frozen` (useful when reusing an active session).",
    )
    parser.add_argument(
        "--idle-timeout",
        type=int,
        default=600,
        help="Seconds allowed without output per `colab exec` call (default: 600).",
    )
    parser.add_argument(
        "--detach",
        action="store_true",
        help="Start training detached on the Colab VM and exit without stopping it.",
    )
    parser.add_argument(
        "--attach",
        action="store_true",
        help="Reconnect to a detached job, stream its log, download artifacts, and stop the VM.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show detached job state, GPU usage, remote runs/, and log tail (leaves VM running).",
    )
    parser.add_argument(
        "--logs",
        action="store_true",
        help="Download remote `job.log` to `--output-dir` without stopping the VM.",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=20,
        help="Number of trailing log lines to print with `--status` or `--logs` (default: 20).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Local directory for downloaded `runs/*` artifacts (default: ./runs).",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Trainer script and arguments after `--` (ignored when `--batch` is set).",
    )
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    modes = sum((args.detach, args.attach, args.status, args.logs))
    if modes > 1:
        parser.error("Use only one of `--detach`, `--attach`, `--status`, or `--logs`.")
    if args.attach or args.status or args.logs:
        if args.batch is not None or args.command:
            parser.error(
                "Do not pass `--batch` or a command with `--attach`/`--status`/`--logs`."
            )
        return args
    if args.batch is not None and args.command:
        parser.error("Use either `--batch <file>` or a command after `--`, not both.")
    if args.batch is None and not args.command:
        parser.error("Provide `--batch <file>` or a trainer command after `--`.")
    return args


def _prepare_runs(raw_commands: list[list[str]]) -> tuple[list[list[str]], list[Path]]:
    """Validate `--resume` paths and default `--device cuda` + `--test-episodes 0`."""
    prepared: list[list[str]] = []
    resume_files: list[Path] = []
    seen_resumes: set[Path] = set()
    for cmd in raw_commands:
        updated, local_resume = _extract_resume_path(cmd)
        updated = _ensure_cuda_device(updated)
        updated = _ensure_no_remote_test(updated)
        prepared.append(updated)
        if local_resume is not None and local_resume not in seen_resumes:
            seen_resumes.add(local_resume)
            resume_files.append(local_resume)
    return prepared, resume_files


def main() -> int:
    _install_signal_handlers()
    args = parse_args()

    if args.status:
        return _show_remote_status(args.session, args.idle_timeout, tail=args.tail)
    if args.logs:
        return _pull_remote_logs(args.session, args.output_dir, tail=args.tail)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_path = args.output_dir / f"colab-{args.session}-{stamp}.log"
    logger = _RunLogger(log_path)
    logger.info(f"Console log: {log_path}")

    if args.attach:
        try:
            return _attach_remote_job(
                args.session,
                args.output_dir,
                args.idle_timeout,
                keep_session=args.keep_session,
                logger=logger,
            )
        finally:
            logger.close()

    raw_commands = (
        _load_batch_commands(args.batch) if args.batch is not None else [args.command]
    )
    prepared_cmds, resume_files = _prepare_runs(raw_commands)

    results: list[RunResult] = []
    had_error = False
    session_active = False
    detached_started = False

    try:
        t_phase = time.monotonic()
        if _session_exists(args.session):
            logger.info(f"Reusing active session '{args.session}'.")
            session_active = True
        else:
            logger.info(f"Creating session '{args.session}' on GPU {args.gpu}...")
            session_active = True
            if args.quota_project:
                logger.info(
                    f"Allocating via Colab Public API (quota_project={args.quota_project})."
                )
                _create_session_public_api(args.session, args.gpu, args.quota_project)
            else:
                _run_local(["colab", "new", "-s", args.session, "--gpu", args.gpu])
            logger.info(f"Session ready ({time.monotonic() - t_phase:.1f}s).")
        _print_usage()

        t_phase = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="tetris_colab_") as tmp_dir:
            archive = Path(tmp_dir) / "tetris_repo.tar.gz"
            _build_repo_archive(archive)
            size_kb = archive.stat().st_size / 1024
            logger.info(f"Uploading repo archive ({size_kb:.1f} KiB)...")
            _run_local(
                ["colab", "upload", "-s", args.session, str(archive), REMOTE_ARCHIVE]
            )
        _upload_remote_helper(args.session)
        logger.info(
            f"Repo and remote helper uploaded ({time.monotonic() - t_phase:.1f}s)."
        )

        t_phase = time.monotonic()
        logger.info("Unpacking repo, syncing environment, and capturing snapshot...")
        _stream_remote_shell(
            args.session,
            _build_setup_cmd(no_sync=args.no_sync),
            timeout=args.idle_timeout,
            logger=logger,
        )
        logger.info(f"Environment ready ({time.monotonic() - t_phase:.1f}s).")

        for local_resume in resume_files:
            remote_resume = f"{REMOTE_RUNS_DIR}/{local_resume.name}"
            size_mb = local_resume.stat().st_size / (1024 * 1024)
            t_phase = time.monotonic()
            logger.info(
                f"Uploading resume checkpoint {local_resume.name} ({size_mb:.2f} MiB)..."
            )
            _run_local(
                [
                    "colab",
                    "upload",
                    "-s",
                    args.session,
                    str(local_resume),
                    remote_resume,
                ]
            )
            logger.info(
                f"Resume checkpoint uploaded ({time.monotonic() - t_phase:.1f}s)."
            )

        known_runs = _list_remote_runs(args.session)
        total = len(prepared_cmds)

        if args.detach:
            logger.info(f"Launching {total} command(s) detached on '{args.session}'...")
            res = _colab_exec_helper(
                args.session,
                "start_job",
                timeout=args.idle_timeout,
                capture=True,
                commands=prepared_cmds,
                continue_on_error=args.continue_on_error,
                known_files=sorted(known_runs),
            )
            logger.write_raw(res.stdout)
            detached_started = True
            logger.info(
                "Detached job is running. Safe to close your laptop.\n"
                f"  Status: uv run python -m colab_runner --status --session {args.session}\n"
                f"  Logs:   uv run python -m colab_runner --logs --session {args.session}\n"
                f"  Attach: uv run python -m colab_runner --attach --session {args.session}"
            )
            return 0

        for idx, cmd in enumerate(prepared_cmds, start=1):
            if idx == 1:
                time.sleep(2.0)
            cmd_str = shlex.join(["uv", "run", "--no-sync", "python", *cmd])
            train_cmd = (
                f"cd {shlex.quote(REMOTE_DIR)} && "
                f"MPLCONFIGDIR=/tmp/matplotlib PYTHONUNBUFFERED=1 "
                f"TRITON_DEFAULT_FP_FUSION=1 {cmd_str}"
            )
            logger.info(f"[{idx}/{total}] Executing: {cmd_str}")
            t0 = time.monotonic()
            status = "OK"
            try:
                _stream_remote_shell(
                    args.session, train_cmd, timeout=args.idle_timeout, logger=logger
                )
            except (subprocess.CalledProcessError, RuntimeError) as exc:
                status = "FAILED"
                had_error = True
                logger.info(f"[{idx}/{total}] Error: {exc}", stderr=True)
            duration_s = time.monotonic() - t0
            logger.info(f"[{idx}/{total}] Finished ({status}) in {duration_s:.1f}s.")

            t_dl = time.monotonic()
            downloaded = _download_new_artifacts(
                args.session, known_runs, args.output_dir
            )
            known_runs.update(path.name for path in downloaded)
            if downloaded:
                logger.info(
                    f"Downloaded {len(downloaded)} artifact(s) to {args.output_dir} "
                    f"({time.monotonic() - t_dl:.1f}s)."
                )
            elif status == "OK":
                logger.info("Warning: no new files were produced in remote runs/.")

            results.append(RunResult(idx, cmd_str, duration_s, status, downloaded))
            if status == "FAILED" and not args.continue_on_error:
                break

        _print_summary(results)
        return 1 if had_error else 0
    finally:
        if detached_started:
            logger.info(f"Keeping session '{args.session}' alive for detached job.")
        elif args.keep_session:
            logger.info(f"Keeping session '{args.session}' alive (--keep-session).")
        elif session_active:
            _stop_session_safely(args.session)
        logger.close()
