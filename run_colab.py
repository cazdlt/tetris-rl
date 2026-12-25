"""Run existing repository training CLIs on a Google Colab GPU via `colab` CLI."""

from __future__ import annotations

import argparse
import json
import shlex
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

REPO_ROOT = Path(__file__).resolve().parent
REMOTE_DIR = "/content/tetris"
REMOTE_RUNS_DIR = f"{REMOTE_DIR}/runs"
REMOTE_ARCHIVE = "/content/tetris_repo.tar.gz"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs"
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
    """Run a local CLI command, streaming output directly when not captured."""
    return subprocess.run(cmd, check=check, text=True)


def _colab_exec(
    session: str,
    code: str,
    *,
    timeout: int = 600,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute Python code in a running Colab session via `colab exec`."""
    cmd = ["colab", "exec", "-s", session, "--timeout", str(timeout)]
    return subprocess.run(
        cmd,
        input=code,
        text=True,
        capture_output=capture,
        check=True,
    )


def _build_repo_archive(archive_path: Path) -> None:
    """Create a minimal tarball of repo code and uv lockfile (no runs/.venv/.git)."""
    exclude_names = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}

    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if any(part in exclude_names for part in parts) or info.name.endswith(".pyc"):
            return None
        return info

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(REPO_ROOT / "rl", arcname="rl", filter=_filter)
        for py_file in sorted(REPO_ROOT.glob("*.py")):
            if py_file.name == Path(__file__).name:
                continue
            tar.add(py_file, arcname=py_file.name)
        for meta_file in ("pyproject.toml", "uv.lock"):
            tar.add(REPO_ROOT / meta_file, arcname=meta_file)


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


def _session_exists(session: str) -> bool:
    """Return True if a Colab session with the exact given name is active."""
    res = subprocess.run(
        ["colab", "sessions"], capture_output=True, text=True, check=False
    )
    for line in res.stdout.splitlines():
        tokens = [tok.strip("│|,:") for tok in line.split()]
        if session in tokens:
            return True
    return False


def _list_remote_runs(session: str, timeout: int) -> set[str]:
    """Return the set of filenames currently in `/content/tetris/runs/`."""
    code = f"""
import json, pathlib
p = pathlib.Path({REMOTE_RUNS_DIR!r})
names = sorted(f.name for f in p.iterdir() if f.is_file()) if p.is_dir() else []
print("__RUNS_JSON__" + json.dumps(names))
"""
    res = _colab_exec(session, code, timeout=timeout, capture=True)
    for line in res.stdout.splitlines():
        if line.startswith("__RUNS_JSON__"):
            return set(json.loads(line.removeprefix("__RUNS_JSON__")))
    raise RuntimeError(f"Could not parse remote runs listing:\n{res.stdout}")


def _stream_remote_shell(
    session: str,
    bash_cmd: str,
    timeout: int,
    *,
    logger: _RunLogger | None = None,
) -> None:
    """Run a bash command on the Colab VM, streaming output line-by-line."""
    code = f"""
import subprocess, sys
proc = subprocess.Popen(
    ["bash", "-lc", {bash_cmd!r}],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Remote command failed with exit code {{rc}}")
"""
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


def _log_remote_snapshot(
    session: str,
    timeout: int,
    logger: _RunLogger,
) -> None:
    """Print a compact hardware and software snapshot of the remote Colab VM."""
    snapshot_cmd = (
        f"cd {shlex.quote(REMOTE_DIR)} && "
        "echo '--- REMOTE ENV ---' && "
        'uv run python -c "import sys, torch; '
        "gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'; "
        "print(f'python={sys.version.split()[0]} torch={torch.__version__} "
        "cuda={torch.cuda.is_available()} gpu={gpu}')\" && "
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
        'echo "cpus=$(nproc)" && '
        "free -h | sed -n '1,2p' && "
        "df -h /content | tail -n 1 && "
        "echo '------------------'"
    )
    logger.info("Remote environment snapshot:")
    _stream_remote_shell(session, snapshot_cmd, timeout=timeout, logger=logger)


def _download_new_artifacts(
    session: str,
    before: set[str],
    output_dir: Path,
    timeout: int,
) -> list[Path]:
    """Download newly created `.jsonl` and `.pt` files from remote `runs/`."""
    after = _list_remote_runs(session, timeout)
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
    """Stop a Colab session with retries and verify it is no longer listed as active."""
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


def _install_signal_handlers() -> None:
    """Convert SIGTERM into KeyboardInterrupt so `finally` teardown always runs."""

    def _handle_sigterm(signum: int, _frame: FrameType | None) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_sigterm)


def _print_summary(results: list[RunResult]) -> None:
    """Print a compact summary table for all executed runs."""
    print("\n[colab_run] Summary:")
    for item in results:
        print(
            f"  [{item.index}] {item.status:<6} {item.duration_s:7.1f}s "
            f"({len(item.artifacts)} files)  {item.command}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one or more repo training CLIs on a Google Colab GPU using "
            "`uv sync --frozen`, streaming logs and syncing new `runs/*` artifacts back locally."
        ),
        epilog=(
            "Examples:\n"
            "  Single run:\n"
            "    uv run python run_colab.py --gpu L4 -- "
            "train_afterstate_ppo.py --level 18 --sim --level-features "
            "--reward-mode nes_score --critic-mode hl_gauss "
            "--total-pieces 81920 --eval-every 10 --test-episodes 10\n\n"
            "  Batch (ablations on one VM, one `uv sync`):\n"
            "    uv run python run_colab.py --gpu L4 --batch ablations.txt --continue-on-error"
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
    if args.batch is not None and args.command:
        parser.error("Use either `--batch <file>` or a command after `--`, not both.")
    if args.batch is None and not args.command:
        parser.error("Provide `--batch <file>` or a trainer command after `--`.")
    return args


def _prepare_runs(raw_commands: list[list[str]]) -> tuple[list[list[str]], list[Path]]:
    """Validate `--resume` paths locally and default `--device cuda` for every command."""
    prepared: list[list[str]] = []
    resume_files: list[Path] = []
    seen_resumes: set[Path] = set()
    for cmd in raw_commands:
        updated, local_resume = _extract_resume_path(cmd)
        prepared.append(_ensure_cuda_device(updated))
        if local_resume is not None and local_resume not in seen_resumes:
            seen_resumes.add(local_resume)
            resume_files.append(local_resume)
    return prepared, resume_files


def main() -> int:
    _install_signal_handlers()
    args = parse_args()
    raw_commands = (
        _load_batch_commands(args.batch) if args.batch is not None else [args.command]
    )
    prepared_cmds, resume_files = _prepare_runs(raw_commands)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_path = args.output_dir / f"colab-{args.session}-{stamp}.log"
    logger = _RunLogger(log_path)
    logger.info(f"Console log: {log_path}")

    results: list[RunResult] = []
    had_error = False
    session_active = False

    try:
        t_phase = time.monotonic()
        if _session_exists(args.session):
            logger.info(f"Reusing active session '{args.session}'.")
            session_active = True
        else:
            logger.info(f"Creating session '{args.session}' on GPU {args.gpu}...")
            session_active = True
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
        logger.info(f"Repo uploaded ({time.monotonic() - t_phase:.1f}s).")

        setup_parts = [
            f"mkdir -p {shlex.quote(REMOTE_RUNS_DIR)}",
            f"tar -xzf {shlex.quote(REMOTE_ARCHIVE)} -C {shlex.quote(REMOTE_DIR)}",
            f"cd {shlex.quote(REMOTE_DIR)}",
        ]
        if not args.no_sync:
            setup_parts.append("uv sync --frozen")
        setup_cmd = "set -e && " + " && ".join(setup_parts)
        t_phase = time.monotonic()
        logger.info("Unpacking repo and syncing environment...")
        _stream_remote_shell(
            args.session, setup_cmd, timeout=args.idle_timeout, logger=logger
        )
        logger.info(f"Environment ready ({time.monotonic() - t_phase:.1f}s).")

        _log_remote_snapshot(args.session, args.idle_timeout, logger)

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

        known_runs = _list_remote_runs(args.session, args.idle_timeout)
        total = len(prepared_cmds)

        for idx, cmd in enumerate(prepared_cmds, start=1):
            cmd_str = shlex.join(["uv", "run", "python", *cmd])
            train_cmd = (
                f"cd {shlex.quote(REMOTE_DIR)} && "
                f"MPLCONFIGDIR=/tmp/matplotlib PYTHONUNBUFFERED=1 {cmd_str}"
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
                args.session,
                known_runs,
                args.output_dir,
                args.idle_timeout,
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
        if args.keep_session:
            logger.info(f"Keeping session '{args.session}' alive (--keep-session).")
        elif session_active:
            _stop_session_safely(args.session)
        logger.close()


if __name__ == "__main__":
    sys.exit(main())
