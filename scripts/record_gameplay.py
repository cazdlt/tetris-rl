"""Record a blog-ready MP4 video of a real NES Tetris rollout from any checkpoint and seed.

Captures every authentic 60 Hz NES frame headlessly (no GUI window required), upscales with
integer nearest-neighbor scaling for crisp pixel art, optionally renders a minimal telemetry
footer bar, and encodes H.264 (`yuv420p` + `+faststart`) via `ffmpeg`.

Example:
    uv run python scripts/record_gameplay.py \
        --checkpoint runs/Exp25b-AfterstatePPO-1M-lvl18-rust-l4-20261225T225305Z-final.pt \
        --seed 1253 --level 18 --max-lines 230 \
        --two-ply --top-k 16 --two-ply-prior-weight 1.0 \
        --output assets/exp25b_2ply_seed1253_maxout.mp4
"""

from __future__ import annotations

import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.agents.afterstate_ppo_agent import AfterstatePPOAgent
from rl.agents.vision import select_device
from rl.environments.placements import TetrisPlacementEnv

NES_H = 240
NES_W = 256
HUD_H = 68

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp monospace font if available, falling back to PIL's default."""
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class _RecordingTetrisPlacementEnv(TetrisPlacementEnv):
    """TetrisPlacementEnv subclass that emits every raw RGB frame via callback."""

    def __init__(self, *args: Any, on_frame: Any = None, **kwargs: Any) -> None:
        self._on_frame = on_frame
        super().__init__(*args, **kwargs)

    def _step_nes(self, action: int) -> tuple[bool, dict]:
        terminated, info = super()._step_nes(action)
        if self._on_frame is not None:
            self._on_frame(self._base.screen)
        return terminated, info


def _load_agent_from_checkpoint(
    checkpoint_path: Path, device: str | None
) -> tuple[AfterstatePPOAgent, dict[str, Any]]:
    """Auto-detect network architecture from checkpoint config and load weights."""
    resolved_device = select_device(device)
    payload = torch.load(
        checkpoint_path, map_location=resolved_device, weights_only=False
    )
    cfg = dict(payload.get("config", {}))
    algo = cfg.get("algo", "afterstate_ppo")
    if algo != "afterstate_ppo":
        raise ValueError(
            f"Unsupported checkpoint algo={algo!r}; expected 'afterstate_ppo'."
        )
    critic_mode = str(cfg.get("critic_mode", "smooth_l1"))
    agent = AfterstatePPOAgent(
        channels=int(cfg.get("channels", 64)),
        num_blocks=int(cfg.get("num_blocks", 4)),
        include_next_piece=bool(cfg.get("include_next_piece", True)),
        include_level_features=bool(cfg.get("include_level_features", False)),
        critic_mode=critic_mode,
        hl_num_bins=int(cfg.get("hl_num_bins", 61)),
        hl_v_min=float(cfg.get("hl_v_min", -10.0)),
        hl_v_max=float(cfg.get("hl_v_max", 300.0)),
        device=str(resolved_device),
    )
    meta = agent.load(checkpoint_path, load_optimizer=False)
    agent.net.eval()
    return agent, {"config": cfg, "metadata": meta}


def _open_ffmpeg_writer(
    output_path: Path,
    in_width: int,
    in_height: int,
    fps: int,
    crf: int,
    *,
    encoder: str = "libx264",
    preset: str = "veryfast",
    vf: str | None = None,
    hud_pipe_fd: int | None = None,
    hud_width: int = 0,
    hud_height: int = 0,
    game_out_height: int = 0,
) -> subprocess.Popen[bytes]:
    """Start an `ffmpeg` subprocess encoding raw RGB24 frames into blog-ready H.264 MP4.

    When `hud_pipe_fd` is provided, expects a second raw RGB24 stream carrying the
    telemetry footer bar and performs nearest-neighbor scaling + vertical stacking in C.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise FileNotFoundError(
            "`ffmpeg` not found in PATH. Install it (e.g. `brew install ffmpeg`)."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{in_width}x{in_height}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    pass_fds: tuple[int, ...] = ()
    if hud_pipe_fd is not None:
        cmd.extend(
            [
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{hud_width}x{hud_height}",
                "-r",
                str(fps),
                "-i",
                f"pipe:{hud_pipe_fd}",
                "-filter_complex",
                (
                    f"[0:v]scale={hud_width}:{game_out_height}:flags=neighbor[g];"
                    "[g][1:v]vstack=inputs=2[v]"
                ),
                "-map",
                "[v]",
            ]
        )
        pass_fds = (hud_pipe_fd,)
    elif vf:
        cmd.extend(["-vf", vf])
    if encoder == "h264_videotoolbox":
        codec_args = ["-c:v", "h264_videotoolbox", "-q:v", "65"]
    else:
        codec_args = ["-c:v", encoder, "-preset", preset, "-crf", str(crf)]
    cmd.extend(
        [
            "-an",
            *codec_args,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        pass_fds=pass_fds,
    )


def _render_hud_bar(
    width: int,
    height: int,
    *,
    label: str,
    seed: int,
    level: int,
    pieces: int,
    lines: int,
    score: int,
    tetris_rate: float,
    pts_per_line: float,
    font_lg: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_sm: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> np.ndarray:
    """Render a minimal high-contrast dark telemetry footer bar as an RGB uint8 array."""
    img = Image.new("RGB", (width, height), (14, 17, 23))
    draw = ImageDraw.Draw(img)
    draw.line([(0, 0), (width, 0)], fill=(48, 54, 61), width=2)

    pad_x = 18
    top_text = (
        f"SCORE {score:>7,}   LINES {lines:>3}   LVL {level:>2}   "
        f"TRT {100.0 * tetris_rate:>5.1f}%   PTS/L {pts_per_line:>5,.0f}"
    )
    bot_text = f"{label}   |   SEED {seed}   |   PIECES {pieces:>3}"
    draw.text((pad_x, 12), top_text, fill=(230, 237, 243), font=font_lg)
    draw.text((pad_x, 40), bot_text, fill=(139, 148, 158), font=font_sm)
    return np.asarray(img, dtype=np.uint8)


def _upscale_nearest(frame: np.ndarray, scale: int) -> np.ndarray:
    """Integer nearest-neighbor upscale keeping authentic sharp NES pixels."""
    if scale == 1:
        return frame
    return frame.repeat(scale, axis=0).repeat(scale, axis=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record a blog-ready MP4 rollout of an AfterstatePPOAgent on real NES Tetris."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1253)
    parser.add_argument("--level", type=int, default=18)
    parser.add_argument("--max-lines", type=int, default=230)
    parser.add_argument("--max-pieces", type=int, default=1000)
    parser.add_argument("--two-ply", action="store_true")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--two-ply-prior-weight", type=float, default=1.0)
    parser.add_argument(
        "--scale",
        type=int,
        default=3,
        help="Integer nearest-neighbor upscale factor (default: 3 -> 768x720).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Output video frame rate (default: 60, authentic NTSC NES).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (e.g. 2.0 skips every other NES frame for 2x speed).",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="x264 quality factor (lower is sharper, 18 is visually lossless for pixel art).",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="libx264",
        choices=["libx264", "h264_videotoolbox"],
        help="FFmpeg H.264 encoder (default: libx264; use h264_videotoolbox for Apple HW encode).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="veryfast",
        help="x264 encoding preset (default: veryfast; use 'slow' for smallest file size).",
    )
    parser.add_argument(
        "--reencode",
        action="store_true",
        help=(
            "When using `h264_videotoolbox`, capture fast to a temporary file, then "
            "re-encode to `--output` with `libx264 -preset slow -crf <crf>` and delete the temp file."
        ),
    )
    parser.add_argument(
        "--hold-end-s",
        type=float,
        default=2.5,
        help="Seconds to freeze on the final frame so the ending doesn't cut abruptly.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Omit the bottom telemetry bar and save only raw upscaled NES frames.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Custom label displayed in the HUD footer.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.scale < 1:
        raise ValueError("--scale must be >= 1")
    if args.speed <= 0:
        raise ValueError("--speed must be > 0")

    agent, ckpt_info = _load_agent_from_checkpoint(args.checkpoint, args.device)
    mode_tag = (
        f"2-PLY (k={args.top_k}, pw={args.two_ply_prior_weight:g})"
        if args.two_ply
        else "1-PLY"
    )
    label = args.label or f"{args.checkpoint.stem}  |  {mode_tag}"

    out_w = NES_W * args.scale
    out_h = NES_H * args.scale + (0 if args.no_hud else HUD_H)
    # H.264 yuv420p requires even dimensions.
    if out_w % 2 != 0:
        out_w += 1
    if out_h % 2 != 0:
        out_h += 1

    font_lg = _load_mono_font(18)
    font_sm = _load_mono_font(14)

    game_h = NES_H * args.scale
    hud_queue: queue.Queue[bytes | None] | None = None
    hud_thread: threading.Thread | None = None
    hud_r: int | None = None

    record_path = (
        args.output.with_name(f"{args.output.stem}.raw_tmp{args.output.suffix}")
        if args.reencode and args.encoder == "h264_videotoolbox"
        else args.output
    )

    if args.no_hud:
        writer = _open_ffmpeg_writer(
            record_path,
            NES_W,
            NES_H,
            fps=args.fps,
            crf=args.crf,
            encoder=args.encoder,
            preset=args.preset,
            vf=f"scale={out_w}:{out_h}:flags=neighbor",
        )
    else:
        hud_r, hud_w = os.pipe()
        hud_queue = queue.Queue(maxsize=64)

        def _hud_writer_loop(fd: int, q: queue.Queue[bytes | None]) -> None:
            with os.fdopen(fd, "wb") as hud_fh:
                while True:
                    item = q.get()
                    if item is None:
                        break
                    hud_fh.write(item)

        writer = _open_ffmpeg_writer(
            record_path,
            NES_W,
            NES_H,
            fps=args.fps,
            crf=args.crf,
            encoder=args.encoder,
            preset=args.preset,
            hud_pipe_fd=hud_r,
            hud_width=out_w,
            hud_height=HUD_H,
            game_out_height=game_h,
        )
        os.close(hud_r)
        hud_r = None
        hud_thread = threading.Thread(
            target=_hud_writer_loop, args=(hud_w, hud_queue), daemon=True
        )
        hud_thread.start()

    ffmpeg_stdin = writer.stdin
    assert ffmpeg_stdin is not None

    state: dict[str, Any] = {
        "level": args.level,
        "pieces": 0,
        "lines": 0,
        "score": 0,
        "n4": 0,
        "raw_frames": 0,
        "written_frames": 0,
        "last_raw_bytes": None,
        "last_hud_bytes": None,
        "hud_dirty": True,
        "t_scale": 0.0,
        "t_hud": 0.0,
        "t_write": 0.0,
        "t_agent": 0.0,
        "t_nes": 0.0,
    }

    def _emit_frame(raw_screen: np.ndarray) -> None:
        idx = state["raw_frames"]
        state["raw_frames"] = idx + 1
        # Deterministic frame sampling for `--speed` > 1.0 (e.g. 2.0 keeps every 2nd frame).
        if args.speed > 1.0:
            prev_bucket = int((idx - 1) / args.speed) if idx > 0 else -1
            cur_bucket = int(idx / args.speed)
            if cur_bucket == prev_bucket:
                return
        t_s0 = time.perf_counter()
        raw_bytes = np.ascontiguousarray(raw_screen).tobytes()
        t_s1 = time.perf_counter()
        state["t_scale"] += t_s1 - t_s0

        if hud_queue is not None:
            if state["hud_dirty"] or state["last_hud_bytes"] is None:
                total_lines = state["lines"]
                tr = (4.0 * state["n4"] / total_lines) if total_lines > 0 else 0.0
                ppl = (state["score"] / total_lines) if total_lines > 0 else 0.0
                hud_bar = _render_hud_bar(
                    out_w,
                    HUD_H,
                    label=label,
                    seed=args.seed,
                    level=state["level"],
                    pieces=state["pieces"],
                    lines=total_lines,
                    score=state["score"],
                    tetris_rate=tr,
                    pts_per_line=ppl,
                    font_lg=font_lg,
                    font_sm=font_sm,
                )
                state["last_hud_bytes"] = hud_bar.tobytes()
                state["hud_dirty"] = False
            state["t_hud"] += time.perf_counter() - t_s1

        t_w0 = time.perf_counter()
        ffmpeg_stdin.write(raw_bytes)
        if hud_queue is not None and state["last_hud_bytes"] is not None:
            hud_queue.put(state["last_hud_bytes"])
        state["t_write"] += time.perf_counter() - t_w0
        state["last_raw_bytes"] = raw_bytes
        state["written_frames"] += 1

    env = _RecordingTetrisPlacementEnv(
        level=args.level,
        max_pieces=args.max_pieces,
        max_lines=args.max_lines,
        on_frame=_emit_frame,
    )

    score_at_130: int | None = None
    score_at_230: int | None = None
    t0 = time.perf_counter()
    clears: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    try:
        _, next_type, placements = env.reset(seed=args.seed)
        while placements:
            t_a0 = time.perf_counter()
            if args.two_ply:
                chosen_p = agent.select_placement_2ply(
                    placements,
                    next_type,
                    top_k=args.top_k,
                    gravity_frames=env._gravity_frames,
                    current_level=state["level"],
                    prior_weight=args.two_ply_prior_weight,
                )
            else:
                chosen_p, _, _, _, _ = agent.select_placement(
                    placements,
                    next_type,
                    greedy=True,
                    current_level=state["level"],
                )
            t_a1 = time.perf_counter()
            state["t_agent"] += t_a1 - t_a0
            prev_vid = state["t_scale"] + state["t_hud"] + state["t_write"]
            _, next_type, placements, _, term, trunc, info = env.step(chosen_p)
            cur_vid = state["t_scale"] + state["t_hud"] + state["t_write"]
            state["t_nes"] += (time.perf_counter() - t_a1) - (cur_vid - prev_vid)
            d_lines = int(info.get("d_lines", 0))
            if 1 <= d_lines <= 4:
                clears[d_lines] += 1
                if d_lines == 4:
                    state["n4"] += 1
            prev_lines = state["lines"]
            state["lines"] = int(info.get("lines", state["lines"]))
            state["score"] = int(info.get("score", state["score"]))
            state["pieces"] = int(info.get("pieces", state["pieces"] + 1))
            state["level"] = int(info.get("current_level", state["level"]))
            state["hud_dirty"] = True

            if score_at_130 is None and prev_lines < 130 <= state["lines"]:
                score_at_130 = state["score"]
            if score_at_230 is None and prev_lines < 230 <= state["lines"]:
                score_at_230 = state["score"]

            if state["pieces"] % 50 == 0:
                tot = max(
                    1e-6,
                    state["t_agent"]
                    + state["t_nes"]
                    + state["t_scale"]
                    + state["t_hud"]
                    + state["t_write"],
                )
                print(
                    f"  [rec] pcs={state['pieces']:>4} lines={state['lines']:>3} "
                    f"score={state['score']:>7,} lvl={state['level']:>2} "
                    f"frames={state['written_frames']} ({time.perf_counter() - t0:.1f}s | "
                    f"agent={100 * state['t_agent'] / tot:.0f}% "
                    f"nes={100 * state['t_nes'] / tot:.0f}% "
                    f"scale={100 * state['t_scale'] / tot:.0f}% "
                    f"hud={100 * state['t_hud'] / tot:.0f}% "
                    f"write={100 * state['t_write'] / tot:.0f}%)",
                    flush=True,
                )

            if term or trunc:
                break

        # Ensure the final score/telemetry frame is flushed and held briefly.
        state["hud_dirty"] = True
        _emit_frame(env._base.screen)
        hold_frames = max(0, round(args.hold_end_s * args.fps))
        if hold_frames > 0 and state["last_raw_bytes"] is not None:
            raw_bytes = state["last_raw_bytes"]
            hud_bytes = state["last_hud_bytes"]
            for _ in range(hold_frames):
                ffmpeg_stdin.write(raw_bytes)
                if hud_queue is not None and hud_bytes is not None:
                    hud_queue.put(hud_bytes)
                state["written_frames"] += 1
    finally:
        env.close()
        ffmpeg_stdin.close()
        if hud_queue is not None:
            hud_queue.put(None)
        if hud_thread is not None:
            hud_thread.join(timeout=10.0)
        if hud_r is not None:
            os.close(hud_r)
        stderr_out = (
            writer.stderr.read().decode("utf-8", errors="replace")
            if writer.stderr
            else ""
        )
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{stderr_out}")

    if record_path != args.output:
        ffmpeg_bin = shutil.which("ffmpeg")
        assert ffmpeg_bin is not None
        print(f"Re-encoding {record_path.name} -> {args.output.name} (libx264 slow)...")
        reenc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(record_path),
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                str(args.crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(args.output),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if reenc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg re-encode failed (rc={reenc.returncode}):\n{reenc.stderr}"
            )
        record_path.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    size_mb = args.output.stat().st_size / (1024 * 1024)
    total_lines = state["lines"]
    tr = (4.0 * state["n4"] / total_lines) if total_lines > 0 else 0.0
    ppl = (state["score"] / total_lines) if total_lines > 0 else 0.0
    vid_s = state["written_frames"] / args.fps

    print(
        f"Saved video: {args.output} ({size_mb:.2f} MiB, {out_w}x{out_h}, "
        f"{vid_s:.1f}s @ {args.fps}fps, {state['written_frames']} frames)\n"
        f"  Checkpoint : {args.checkpoint.name} (total_pieces={ckpt_info['metadata'].get('total_pieces', '?')})\n"
        f"  Mode/Seed  : {mode_tag}, seed={args.seed}, lvl={args.level}->lvl{state['level']}\n"
        f"  Result     : score={state['score']:,}, lines={total_lines}, pieces={state['pieces']}, "
        f"TRT={100 * tr:.1f}%, pts/L={ppl:,.0f}\n"
        f"  Clears     : 1L={clears[1]} 2L={clears[2]} 3L={clears[3]} 4L={clears[4]}\n"
        f"  Transitions: s@130={score_at_130}, s@230={score_at_230}\n"
        f"  Wall time  : {elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
