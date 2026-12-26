"""Remote execution helpers uploaded to and executed on a Google Colab VM.

Uses only the Python standard library so it works both in the Colab Jupyter kernel
and when invoked as a detached subprocess via `python3 /content/colab_remote.py _run`.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REMOTE_DIR = Path("/content/tetris")
REMOTE_RUNS_DIR = REMOTE_DIR / "runs"
REMOTE_JOB_LOG = REMOTE_RUNS_DIR / "job.log"
REMOTE_JOB_PID = REMOTE_RUNS_DIR / "job.pid"
REMOTE_JOB_EXIT = REMOTE_RUNS_DIR / "job.exit"
REMOTE_JOB_KNOWN = REMOTE_RUNS_DIR / "job.known"
REMOTE_JOB_SPEC = REMOTE_RUNS_DIR / "job_spec.json"
REMOTE_SELF = Path("/content/colab_remote.py")

IGNORED_META_FILES = {"job.log", "job.pid", "job.exit", "job.known", "job_spec.json"}


def _pid_alive(pid_str: str) -> bool:
    """Return True if a numeric PID appears alive on POSIX."""
    if not pid_str.isdigit():
        return False
    try:
        os.kill(int(pid_str), 0)
        return True
    except OSError:
        return False


def run_shell(cmd: str) -> None:
    """Execute a bash command and stream merged stdout/stderr line-by-line."""
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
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
        raise RuntimeError(f"Remote command failed with exit code {rc}")


def start_job(
    commands: list[list[str]],
    *,
    continue_on_error: bool,
    known_files: list[str],
) -> None:
    """Persist job spec and launch `_run_detached_job` in its own session."""
    REMOTE_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for path in (REMOTE_JOB_EXIT, REMOTE_JOB_LOG, REMOTE_JOB_PID):
        path.unlink(missing_ok=True)
    REMOTE_JOB_KNOWN.write_text("\n".join(sorted(known_files)), encoding="utf-8")
    REMOTE_JOB_SPEC.write_text(
        json.dumps(
            {"commands": commands, "continue_on_error": continue_on_error}, indent=2
        ),
        encoding="utf-8",
    )
    with REMOTE_JOB_LOG.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, str(REMOTE_SELF), "_run"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    REMOTE_JOB_PID.write_text(str(proc.pid), encoding="utf-8")
    time.sleep(1.0)
    alive = proc.poll() is None
    print(f"DETACHED_PID={proc.pid} ALIVE={alive}")
    if not alive:
        print(REMOTE_JOB_LOG.read_text(encoding="utf-8", errors="replace"))
        raise RuntimeError(
            f"Detached job exited immediately with code {proc.returncode}"
        )


def _run_detached_job() -> int:
    """Worker entrypoint executed inside the detached subprocess."""
    spec = json.loads(REMOTE_JOB_SPEC.read_text(encoding="utf-8"))
    commands: list[list[str]] = spec["commands"]
    continue_on_error: bool = bool(spec.get("continue_on_error", False))
    env = {
        **os.environ,
        "MPLCONFIGDIR": "/tmp/matplotlib",
        "PYTHONUNBUFFERED": "1",
        "TRITON_DEFAULT_FP_FUSION": "1",
    }
    rc = 0
    total = len(commands)
    for idx, cmd in enumerate(commands, start=1):
        full_cmd = ["uv", "run", "--no-sync", "python", *cmd]
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        print(
            f"[detached] [{idx}/{total}] {ts} START: {shlex.join(full_cmd)}",
            flush=True,
        )
        res = subprocess.run(full_cmd, cwd=REMOTE_DIR, env=env, check=False)
        ts_end = datetime.now(UTC).strftime("%H:%M:%S")
        if res.returncode == 0:
            print(f"[detached] [{idx}/{total}] {ts_end} DONE (OK)", flush=True)
        else:
            print(
                f"[detached] [{idx}/{total}] {ts_end} DONE (FAILED rc={res.returncode})",
                flush=True,
            )
            rc = res.returncode
            if not continue_on_error:
                break
    REMOTE_JOB_EXIT.write_text(str(rc), encoding="utf-8")
    return rc


def status(tail: int = 20) -> None:
    """Print detached job state, GPU usage, remote runs/, and trailing log lines."""
    pid = (
        REMOTE_JOB_PID.read_text(encoding="utf-8").strip()
        if REMOTE_JOB_PID.exists()
        else ""
    )
    exit_code = (
        REMOTE_JOB_EXIT.read_text(encoding="utf-8").strip()
        if REMOTE_JOB_EXIT.exists()
        else ""
    )
    if exit_code:
        state_str = f"FINISHED (exit={exit_code})"
    elif _pid_alive(pid):
        state_str = f"RUNNING (pid={pid})"
    elif pid:
        state_str = f"DEAD (stale pid={pid})"
    else:
        state_str = "NO_JOB"

    print(f"STATE: {state_str}")
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if gpu:
        print(f"GPU:   {gpu}")
    if REMOTE_RUNS_DIR.is_dir():
        files = sorted(
            f
            for f in os.listdir(REMOTE_RUNS_DIR)
            if f not in (IGNORED_META_FILES - {"job.log"})
        )
        print(f"FILES: {', '.join(files) if files else '(none)'}")
    if REMOTE_JOB_LOG.exists():
        lines = REMOTE_JOB_LOG.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        shown = lines[-tail:] if tail > 0 else lines
        print(f"--- tail -n {len(shown)} / {len(lines)} lines of job.log ---")
        for line in shown:
            print(line)
    else:
        print("(job.log not found)")


def watch_job(poll_s: float = 2.0) -> None:
    """Stream `job.log` until `job.exit` exists (or the detached PID dies)."""
    if REMOTE_JOB_KNOWN.exists():
        known = REMOTE_JOB_KNOWN.read_text(encoding="utf-8").replace("\n", ",")
        print(f"__KNOWN__:{known}", flush=True)

    pos = 0
    while True:
        if REMOTE_JOB_LOG.exists():
            with REMOTE_JOB_LOG.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(pos)
                chunk = fh.read()
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    pos = fh.tell()
        if REMOTE_JOB_EXIT.exists():
            rc_str = REMOTE_JOB_EXIT.read_text(encoding="utf-8").strip() or "0"
            print(f"__JOB_EXIT__:{rc_str}", flush=True)
            break
        if REMOTE_JOB_PID.exists():
            pid = REMOTE_JOB_PID.read_text(encoding="utf-8").strip()
            if pid and not _pid_alive(pid) and not REMOTE_JOB_EXIT.exists():
                print("__JOB_EXIT__:1", flush=True)
                break
        time.sleep(poll_s)


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "_run":
        return _run_detached_job()
    return 0


if __name__ == "__main__":
    sys.exit(main())
