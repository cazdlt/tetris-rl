"""Build precompiled wheels for `rust_tetris` (`tetris_rs`) locally, via Zig, or on Colab CPU."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CRATE_DIR = REPO_ROOT / "rust_tetris"
CARGO_TOML = CRATE_DIR / "Cargo.toml"
DEFAULT_WHEELS_DIR = REPO_ROOT / "wheels"
DEFAULT_QUOTA_PROJECT = "gen-lang-client-0881044613"
COLAB_PUBLIC_API_BASE = "https://colaboratory.googleapis.com/v1beta"


def _run(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command with inherited stdio."""
    print(f"[build_rust_wheel] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    return subprocess.run(cmd, env=env, check=check, text=True)


def _ensure_crate_exists() -> None:
    if not CARGO_TOML.is_file():
        raise FileNotFoundError(f"Rust crate manifest not found: {CARGO_TOML}")


def _build_local(wheels_dir: Path, *, install: bool) -> list[Path]:
    """Build a release wheel for the current platform via maturin and optionally install it."""
    wheels_dir.mkdir(parents=True, exist_ok=True)
    before = set(wheels_dir.glob("tetris_rs-*.whl"))
    env = dict(os.environ)
    # Allow building abi3-py312 wheels when the host interpreter is Python 3.14+.
    env.setdefault("PYO3_USE_ABI3_FORWARD_COMPATIBILITY", "1")
    _run(
        [
            "uvx",
            "maturin",
            "build",
            "--release",
            "-m",
            str(CARGO_TOML),
            "-o",
            str(wheels_dir),
            "-i",
            sys.executable,
        ],
        env=env,
    )
    created = sorted(set(wheels_dir.glob("tetris_rs-*.whl")) - before)
    if not created:
        created = sorted(wheels_dir.glob("tetris_rs-*.whl"))
    if install and created:
        latest = max(created, key=lambda p: p.stat().st_mtime)
        _run(["uv", "pip", "install", "--reinstall", str(latest)])
    return created


def _build_linux_zig(wheels_dir: Path) -> list[Path]:
    """Cross-compile a manylinux2014 x86_64 wheel from macOS using maturin + zig."""
    wheels_dir.mkdir(parents=True, exist_ok=True)
    before = set(wheels_dir.glob("tetris_rs-*linux*.whl"))
    env = dict(os.environ)
    env.setdefault("PYO3_USE_ABI3_FORWARD_COMPATIBILITY", "1")
    _run(
        [
            "uvx",
            "maturin",
            "build",
            "--release",
            "--zig",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--compatibility",
            "manylinux2014",
            "-m",
            str(CARGO_TOML),
            "-o",
            str(wheels_dir),
        ],
        env=env,
    )
    return sorted(set(wheels_dir.glob("tetris_rs-*linux*.whl")) - before)


def _resolve_colab_python() -> Path:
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


def _create_colab_cpu_session(
    session: str, quota_project: str, *, timeout_s: int = 180
) -> None:
    """Allocate a cheap Colab CPU runtime via the Public API and register it locally."""
    colab_python = _resolve_colab_python()
    helper = f"""
import json
import time
import uuid
from datetime import datetime, timezone

from colab_cli.common import SessionState, state

session_name = {session!r}
quota_project = {quota_project!r}
base_url = {COLAB_PUBLIC_API_BASE!r}
timeout_s = {timeout_s!r}

http = state.client.session
headers = {{"X-Goog-User-Project": quota_project}}
body = {{
    "runtimeSpec": {{
        "variant": "VARIANT_DEFAULT",
        "shape": "SHAPE_STANDARD",
    }}
}}
create_resp = http.post(
    f"{{base_url}}/runtimes",
    headers=headers,
    params={{"requestId": str(uuid.uuid4())}},
    json=body,
)
create_resp.raise_for_status()
op = create_resp.json()

deadline = time.monotonic() + timeout_s
while not op.get("done", False):
    if time.monotonic() >= deadline:
        raise TimeoutError(f"Timed out waiting for CPU runtime: {{op.get('name')}}")
    op_name = op["name"]
    time.sleep(2.0)
    poll_resp = http.get(f"{{base_url}}/{{op_name}}", headers=headers)
    poll_resp.raise_for_status()
    op = poll_resp.json()

if "error" in op:
    raise RuntimeError(f"Colab CPU runtime creation failed: {{json.dumps(op['error'])}}")

resp = op.get("response", {{}})
conn = resp["connectionInfo"]
expire_raw = conn.get("expireTime")
token_expires_at = (
    datetime.fromisoformat(expire_raw.replace("Z", "+00:00"))
    if expire_raw
    else datetime.now(timezone.utc)
)
endpoint = resp.get("name", "").removeprefix("runtimes/")
sess = SessionState(
    name=session_name,
    token=conn["token"],
    url=conn["url"],
    endpoint=endpoint,
    token_expires_at=token_expires_at,
    variant="DEFAULT",
    accelerator=None,
    machine_shape="STANDARD",
)
state.store.add(sess)
print(f"[colab] Registered CPU session '{{session_name}}' (endpoint={{endpoint}}).")
"""
    _run([str(colab_python), "-c", helper])


def _stop_colab_session(session: str) -> None:
    for attempt in range(1, 4):
        res = subprocess.run(["colab", "stop", "-s", session], check=False, text=True)
        if res.returncode == 0:
            break
        print(
            f"[build_rust_wheel] colab stop attempt {attempt}/3 returned {res.returncode}",
            flush=True,
        )
    subprocess.run(["colab", "sessions"], check=False, text=True)


def _pack_crate(archive_path: Path) -> None:
    exclude = {"target", ".git", "__pycache__"}

    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if any(part in exclude for part in Path(info.name).parts):
            return None
        return info

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(CRATE_DIR, arcname="rust_tetris", filter=_filter)


def _build_colab_cpu(
    wheels_dir: Path,
    *,
    session: str,
    quota_project: str,
    keep_session: bool,
) -> list[Path]:
    """Build the Linux x86_64 wheel on a temporary Colab CPU VM and download it."""
    wheels_dir.mkdir(parents=True, exist_ok=True)
    remote_archive = "/content/rust_tetris.tar.gz"
    remote_wheels = "/content/rust_tetris_wheels"

    _create_colab_cpu_session(session, quota_project)
    try:
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "rust_tetris.tar.gz"
            _pack_crate(archive)
            _run(["colab", "cp", "-s", session, str(archive), remote_archive])

        build_py = f"""
import os, subprocess, sys

def sh(cmd):
    print(f"+ {{cmd}}", flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("rm -rf /content/rust_tetris {remote_wheels} && mkdir -p {remote_wheels}")
sh("tar -xzf {remote_archive} -C /content")
sh("command -v cargo >/dev/null 2>&1 || (curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal)")
env = dict(os.environ)
env["PATH"] = f"{{os.path.expanduser('~')}}/.cargo/bin:{{env.get('PATH', '')}}"
env["PYO3_USE_ABI3_FORWARD_COMPATIBILITY"] = "1"
subprocess.run("command -v uv >/dev/null 2>&1 || pip install -q uv maturin", shell=True, check=True, env=env)
subprocess.run(
    "cargo test --manifest-path /content/rust_tetris/Cargo.toml",
    shell=True,
    check=True,
    env=env,
)
subprocess.run(
    "maturin build --release -m /content/rust_tetris/Cargo.toml -o {remote_wheels} -i " + sys.executable,
    shell=True,
    check=True,
    env=env,
)
sh("ls -lh {remote_wheels}")
"""
        subprocess.run(
            ["colab", "exec", "-s", session, "--timeout", "600"],
            input=build_py,
            text=True,
            check=True,
        )

        ls_res = subprocess.run(
            ["colab", "ls", "-s", session, remote_wheels],
            capture_output=True,
            text=True,
            check=True,
        )
        wheel_names = [
            tok
            for line in ls_res.stdout.splitlines()
            for tok in line.split()
            if tok.endswith(".whl")
        ]
        downloaded: list[Path] = []
        for name in wheel_names:
            dst = wheels_dir / name
            _run(
                [
                    "colab",
                    "cp",
                    "-s",
                    session,
                    f"{remote_wheels}/{name}",
                    str(dst),
                ]
            )
            downloaded.append(dst)
        return downloaded
    finally:
        if not keep_session:
            _stop_colab_session(session)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build precompiled wheels for rust_tetris (tetris_rs)."
    )
    parser.add_argument(
        "--target",
        choices=("local", "linux-zig", "colab-cpu"),
        required=True,
        help="Build target: local host wheel, manylinux via zig, or remote Colab CPU VM.",
    )
    parser.add_argument(
        "--wheels-dir",
        type=Path,
        default=DEFAULT_WHEELS_DIR,
        help=f"Output directory for built wheels (default: {DEFAULT_WHEELS_DIR}).",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="For --target local: build wheel without installing into current venv.",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="tetris-rust-build",
        help="Colab session name for --target colab-cpu.",
    )
    parser.add_argument(
        "--quota-project",
        type=str,
        default=os.environ.get("COLAB_QUOTA_PROJECT", DEFAULT_QUOTA_PROJECT),
        help="GCP quota project for Colab Public API (--target colab-cpu).",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Keep Colab CPU session alive after build (default: stop in finally).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _ensure_crate_exists()
    if args.target == "local":
        wheels = _build_local(args.wheels_dir, install=not args.no_install)
    elif args.target == "linux-zig":
        wheels = _build_linux_zig(args.wheels_dir)
    else:
        wheels = _build_colab_cpu(
            args.wheels_dir,
            session=args.session,
            quota_project=args.quota_project,
            keep_session=args.keep_session,
        )
    print(f"[build_rust_wheel] Built {len(wheels)} wheel(s):")
    for w in wheels:
        print(f"  - {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
