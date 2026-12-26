"""Allocate a Google Colab GPU runtime via the Public API and register it locally.

Intended to be executed with `google-colab-cli`'s Python interpreter:
    <colab_python> colab_runner/alloc.py --session <name> --gpu <gpu> --quota-project <proj>
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import UTC, datetime

from colab_cli.common import SessionState, state  # type: ignore[import-not-found]

COLAB_PUBLIC_API_BASE = "https://colaboratory.googleapis.com/v1beta"


def allocate_runtime(
    session_name: str,
    gpu: str,
    quota_project: str,
    timeout_s: int = 180,
) -> None:
    """Create a Colab GPU runtime via REST and save it in `colab_cli`'s local store."""
    http = state.client.session
    headers = {"X-Goog-User-Project": quota_project}
    body = {
        "runtimeSpec": {
            "variant": "VARIANT_GPU",
            "accelerator": gpu,
            "shape": "SHAPE_STANDARD",
        }
    }
    create_resp = http.post(
        f"{COLAB_PUBLIC_API_BASE}/runtimes",
        headers=headers,
        params={"requestId": str(uuid.uuid4())},
        json=body,
    )
    create_resp.raise_for_status()
    op = create_resp.json()

    deadline = time.monotonic() + timeout_s
    while not op.get("done", False):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for runtime operation: {op.get('name')}"
            )
        op_name = op["name"]
        time.sleep(2.0)
        poll_resp = http.get(f"{COLAB_PUBLIC_API_BASE}/{op_name}", headers=headers)
        poll_resp.raise_for_status()
        op = poll_resp.json()

    if "error" in op:
        raise RuntimeError(f"Colab runtime creation failed: {json.dumps(op['error'])}")

    resp = op.get("response", {})
    conn = resp["connectionInfo"]
    token = conn["token"]
    url = conn["url"]
    expire_raw = conn.get("expireTime")
    token_expires_at = (
        datetime.fromisoformat(expire_raw) if expire_raw else datetime.now(UTC)
    )

    tracked_endpoints = {s.endpoint for s in state.store.list().values()}
    endpoint: str | None = None
    try:
        assignments = state.client._list_assignments_tunnel()
        matching = [
            a for a in assignments if getattr(a.accelerator, "value", None) == gpu
        ]
        untracked = [a for a in matching if a.endpoint not in tracked_endpoints]
        candidates = untracked or matching
        if candidates:
            endpoint = candidates[-1].endpoint
    except Exception as exc:  # noqa: BLE001 — non-fatal fallback to runtime name
        print(
            f"[colab] Tunnel assignment lookup failed ({exc}); falling back to runtime name."
        )
        endpoint = None

    if not endpoint:
        endpoint = resp.get("name", "").removeprefix("runtimes/")
    if not endpoint:
        raise RuntimeError(f"Could not determine tunnel endpoint from response: {resp}")

    sess = SessionState(
        name=session_name,
        token=token,
        url=url,
        endpoint=endpoint,
        token_expires_at=token_expires_at,
        variant="GPU",
        accelerator=gpu,
        machine_shape="STANDARD",
    )
    state.store.add(sess)
    print(f"[colab] Created session '{session_name}' (gpu={gpu}, endpoint={endpoint}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Allocate a Colab GPU runtime.")
    parser.add_argument("--session", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--quota-project", required=True)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    allocate_runtime(args.session, args.gpu, args.quota_project, timeout_s=args.timeout)


if __name__ == "__main__":
    main()
