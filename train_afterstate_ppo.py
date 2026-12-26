"""CLI trainer for on-policy AfterstatePPOAgent on TetrisPlacementEnv / SimTetrisPlacementEnv."""

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from rl.agents.afterstate_ppo_agent import AfterstatePPOAgent, RolloutStep
from rl.agents.runtime import (
    VALID_AMP_MODES,
    VALID_COMPILE_MODES,
    resolve_runtime_config,
)
from rl.environments.placements import (
    Placement,
    SimTetrisPlacementEnv,
    TetrisPlacementEnv,
    gravity_frames_for_level,
)
from rl.experiment import EpisodeResults


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train on-policy AfterstatePPOAgent (KataGo ResNet actor-critic)."
    )
    parser.add_argument("--level", type=int, default=9)
    parser.add_argument("--total-pieces", type=int, default=60_000)
    parser.add_argument("--rollout-pieces", type=int, default=1_024)
    parser.add_argument("--max-pieces", type=int, default=1_000)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument(
        "--ks-prob",
        type=float,
        default=0.0,
        help="Fraction of Sim training episodes starting at level 29 (killscreen).",
    )
    parser.add_argument("--ks-max-lines", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--test-episodes", type=int, default=15)
    parser.add_argument("--two-ply-episodes", type=int, default=5)
    parser.add_argument("--two-ply-prior-weight", type=float, default=0.0)
    parser.add_argument(
        "--best-metric",
        type=str,
        default="score",
        choices=["score", "reward", "lines"],
        help="Evaluation metric used to select best.pt.",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        default="nes",
        choices=["quadratic", "nes", "nes_score"],
    )
    parser.add_argument("--line-weight", type=float, default=2.0)
    parser.add_argument("--survival-bonus", type=float, default=0.01)
    parser.add_argument("--game-over-penalty", type=float, default=5.0)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument(
        "--lr-warmup-frac",
        type=float,
        default=0.0,
        help="Fraction of updates for linear LR warmup before cosine decay.",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--vf-loss-beta", type=float, default=10.0)
    parser.add_argument(
        "--critic-mode",
        type=str,
        default="smooth_l1",
        choices=["smooth_l1", "hl_gauss"],
    )
    parser.add_argument("--hl-num-bins", type=int, default=61)
    parser.add_argument("--hl-v-min", type=float, default=-10.0)
    parser.add_argument("--hl-v-max", type=float, default=300.0)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=16)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--no-next-piece", action="store_true")
    parser.add_argument(
        "--level-features",
        action="store_true",
        help="Concatenate observable HUD level features (min(lvl,29)/29, 1/gravity_frames) to heads.",
    )
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument(
        "--env-backend",
        type=str,
        default="inproc",
        choices=["inproc", "mp", "rust"],
    )
    parser.add_argument(
        "--amp",
        type=str,
        default="none",
        choices=list(VALID_AMP_MODES),
    )
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument(
        "--compile",
        type=str,
        default="none",
        choices=list(VALID_COMPILE_MODES),
    )
    parser.add_argument("--fused-adam", action="store_true")
    parser.add_argument("--fast-cuda", action="store_true")
    parser.add_argument("--two-ply-test", action="store_true")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to resume weights and optimizer state from.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", type=str, default=None)
    return parser.parse_args()


def _board_stack_metrics(b: np.ndarray) -> tuple[int, int, bool]:
    """Return `(holes, max_well_depth, is_right_well)` for a binary `(20, 10)` board."""
    heights = np.zeros(10, dtype=np.int32)
    holes = 0
    for c in range(10):
        col = b[:, c]
        nz = np.flatnonzero(col)
        if len(nz) > 0:
            top = int(nz[0])
            heights[c] = 20 - top
            holes += int((col[top:] == 0).sum())
    wells = np.zeros(10, dtype=np.int32)
    for c in range(10):
        left_h = heights[c - 1] if c > 0 else 20
        right_h = heights[c + 1] if c < 9 else 20
        wells[c] = max(0, int(min(left_h, right_h) - heights[c]))
    max_well = int(wells.max())
    is_right_well = bool(wells[9] >= 2 and wells[9] == max_well)
    return holes, max_well, is_right_well


def _save_jsonl(
    path: str | Path,
    experiment: str,
    phase: str,
    episodes: list[EpisodeResults],
    metadata: dict,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "meta",
        "experiment": experiment,
        "phase": phase,
        "timestamp": datetime.now(UTC).isoformat(),
        "total_episodes": len(episodes),
        **metadata,
    }
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for idx, ep in enumerate(episodes):
            f.write(
                json.dumps({"type": "episode", "episode": idx, **asdict(ep)}) + "\n"
            )
    return out


def _pack_placements(
    placements: list[Placement],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack legal placements into compact `(boards_uint8, lines_cleared_uint8)` arrays."""
    if not placements:
        return (
            np.empty((0, 20, 10), dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
        )
    boards = np.stack([p.board for p in placements], axis=0).astype(
        np.uint8, copy=False
    )
    lines = np.array([p.lines_cleared for p in placements], dtype=np.uint8)
    return boards, lines


class _SimEnvWorkerState:
    """Single SimTetrisPlacementEnv with cached placements for index-based stepping."""

    def __init__(self, env_kwargs: dict[str, Any]) -> None:
        self.env = SimTetrisPlacementEnv(**env_kwargs)
        self.last_placements: list[Placement] = []

    def reset(
        self, seed: int, level: int, max_lines: int | None
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Reset env and return packed `(cand_boards, lines_cleared, next_type)`."""
        _, next_type, self.last_placements = self.env.reset(
            seed=seed, level=level, max_lines=max_lines
        )
        cand_boards, lines_cleared = _pack_placements(self.last_placements)
        return cand_boards, lines_cleared, next_type

    def step(
        self, action_idx: int
    ) -> tuple[np.ndarray, np.ndarray, int, float, bool, bool, dict[str, Any]]:
        """Step env by cached placement index and return compact arrays + info."""
        chosen = self.last_placements[int(action_idx)]
        _, next_type, next_placements, reward, term, trunc, info = self.env.step(chosen)
        self.last_placements = next_placements
        cand_boards, lines_cleared = _pack_placements(next_placements)
        compact_info: dict[str, Any] = {
            "lines": int(info.get("lines", 0)),
            "d_lines": int(info.get("d_lines", 0)),
            "score": int(info.get("score", 0)),
            "pieces": int(info.get("pieces", 0)),
            "current_level": int(info.get("current_level", self.env.level)),
        }
        return (
            cand_boards,
            lines_cleared,
            next_type,
            float(reward),
            bool(term),
            bool(trunc),
            compact_info,
        )

    def close(self) -> None:
        """Close the underlying environment."""
        self.env.close()


def _mp_sim_worker(conn: Connection, env_kwargs: dict[str, Any]) -> None:
    """Worker process owning a SimTetrisPlacementEnv and caching its placements."""
    worker = _SimEnvWorkerState(env_kwargs)
    try:
        while True:
            cmd = conn.recv()
            op = cmd[0]
            if op == "reset":
                _, seed, level, max_lines = cmd
                conn.send(worker.reset(seed, level, max_lines))
            elif op == "step":
                _, action_idx = cmd
                conn.send(worker.step(action_idx))
            elif op == "close":
                break
            else:
                raise ValueError(f"Unknown worker command: {op!r}")
    finally:
        worker.close()
        conn.close()


class _InProcVectorSimEnv:
    """In-process vector wrapper over N SimTetrisPlacementEnv instances."""

    def __init__(self, num_envs: int, env_kwargs: dict[str, Any]) -> None:
        self.num_envs = num_envs
        self._workers = [_SimEnvWorkerState(env_kwargs) for _ in range(num_envs)]

    def reset_all(
        self, specs: list[tuple[int, int, int | None]]
    ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Reset all N environments with `(seed, level, max_lines)` specs."""
        return [
            w.reset(seed, level, max_lines)
            for w, (seed, level, max_lines) in zip(self._workers, specs, strict=True)
        ]

    def reset_many(
        self, resets: list[tuple[int, int, int, int | None]]
    ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Reset selected `(env_idx, seed, level, max_lines)` environments."""
        return [
            self._workers[idx].reset(seed, level, max_lines)
            for idx, seed, level, max_lines in resets
        ]

    def step_all(
        self, action_indices: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, int, float, bool, bool, dict[str, Any]]]:
        """Step all N environments with their chosen placement indices."""
        return [
            w.step(int(act_idx))
            for w, act_idx in zip(self._workers, action_indices, strict=True)
        ]

    def close(self) -> None:
        """Close all environments."""
        for w in self._workers:
            w.close()


class _MpVectorSimEnv:
    """Multiprocessing (spawn) vector wrapper over N SimTetrisPlacementEnv workers."""

    def __init__(self, num_envs: int, env_kwargs: dict[str, Any]) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[Any] = []
        for _ in range(num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_mp_sim_worker,
                args=(child_conn, env_kwargs),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)

    def reset_all(
        self, specs: list[tuple[int, int, int | None]]
    ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Reset all N workers in parallel."""
        for conn, (seed, level, max_lines) in zip(self._conns, specs, strict=True):
            conn.send(("reset", seed, level, max_lines))
        return [conn.recv() for conn in self._conns]

    def reset_many(
        self, resets: list[tuple[int, int, int, int | None]]
    ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Reset selected workers in parallel."""
        for idx, seed, level, max_lines in resets:
            self._conns[idx].send(("reset", seed, level, max_lines))
        return [self._conns[idx].recv() for idx, _, _, _ in resets]

    def step_all(
        self, action_indices: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, int, float, bool, bool, dict[str, Any]]]:
        """Step all N workers in parallel."""
        for conn, act_idx in zip(self._conns, action_indices, strict=True):
            conn.send(("step", int(act_idx)))
        return [conn.recv() for conn in self._conns]

    def close(self) -> None:
        """Shut down all worker processes and close pipes cleanly."""
        for conn in self._conns:
            try:
                conn.send(("close",))
            except (BrokenPipeError, EOFError, OSError):
                pass
            try:
                conn.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        self._conns.clear()
        self._procs.clear()


class _RustVectorSimEnv:
    """In-Rust vectorized simulator backed by `tetris_rs.RustVectorSimEnv` (GIL released during BFS)."""

    def __init__(self, num_envs: int, env_kwargs: dict[str, Any]) -> None:
        import importlib

        try:
            tetris_rs: Any = importlib.import_module("tetris_rs")
        except ImportError as exc:
            raise ImportError(
                "`--env-backend rust` requires the compiled `tetris_rs` extension. "
                "Build it with `uv run python scripts/build_rust_wheel.py --target local`."
            ) from exc
        self.num_envs = num_envs
        self._env = tetris_rs.RustVectorSimEnv(
            num_envs=num_envs,
            level=int(env_kwargs["level"]),
            line_weight=float(env_kwargs["line_weight"]),
            reward_mode=str(env_kwargs["reward_mode"]),
            survival_bonus=float(env_kwargs["survival_bonus"]),
            game_over_penalty=float(env_kwargs["game_over_penalty"]),
            max_pieces=int(env_kwargs["max_pieces"]),
            max_lines=env_kwargs.get("max_lines"),
        )
        self._prev_lines = [0] * num_envs

    def reset_all(
        self, specs: list[tuple[int, int, int | None]]
    ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Reset all N Rust environments with `(seed, level, max_lines)` specs."""
        out: list[tuple[np.ndarray, np.ndarray, int]] = []
        for idx, (seed, level, max_lines) in enumerate(specs):
            b, lc, nt, _lvl = self._env.reset_one(idx, int(seed), int(level), max_lines)
            self._prev_lines[idx] = 0
            out.append((b, lc, int(nt)))
        return out

    def reset_many(
        self, resets: list[tuple[int, int, int, int | None]]
    ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Reset selected `(env_idx, seed, level, max_lines)` Rust environments."""
        out: list[tuple[np.ndarray, np.ndarray, int]] = []
        for idx, seed, level, max_lines in resets:
            b, lc, nt, _lvl = self._env.reset_one(idx, int(seed), int(level), max_lines)
            self._prev_lines[idx] = 0
            out.append((b, lc, int(nt)))
        return out

    def step_all(
        self, action_indices: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, int, float, bool, bool, dict[str, Any]]]:
        """Step all N Rust environments in one GIL-free call."""
        (
            boards_flat,
            offsets,
            lc_flat,
            next_types,
            rewards,
            terms,
            truncs,
            levels,
            scores,
            lines,
            pieces,
        ) = self._env.step_all(np.asarray(action_indices, dtype=np.int64))
        out: list[
            tuple[np.ndarray, np.ndarray, int, float, bool, bool, dict[str, Any]]
        ] = []
        for i in range(self.num_envs):
            s = int(offsets[i])
            e = int(offsets[i + 1])
            cur_lines = int(lines[i])
            d_lines = max(0, cur_lines - self._prev_lines[i])
            self._prev_lines[i] = cur_lines
            info: dict[str, Any] = {
                "lines": cur_lines,
                "d_lines": d_lines,
                "score": int(scores[i]),
                "pieces": int(pieces[i]),
                "current_level": int(levels[i]),
            }
            out.append(
                (
                    boards_flat[s:e],
                    lc_flat[s:e],
                    int(next_types[i]),
                    float(rewards[i]),
                    bool(terms[i]),
                    bool(truncs[i]),
                    info,
                )
            )
        return out

    def close(self) -> None:
        """No-op cleanup for in-process Rust environments."""
        return


def _make_vector_sim_env(
    num_envs: int,
    backend: str,
    env_kwargs: dict[str, Any],
) -> _InProcVectorSimEnv | _MpVectorSimEnv | _RustVectorSimEnv:
    """Create a vector SimTetrisPlacementEnv using the requested backend."""
    if backend == "rust":
        return _RustVectorSimEnv(num_envs, env_kwargs)
    if backend == "mp":
        return _MpVectorSimEnv(num_envs, env_kwargs)
    return _InProcVectorSimEnv(num_envs, env_kwargs)


def _summarize_eval(
    eps: list[EpisodeResults],
    clear_counts: Counter,
    mid_holes: list[int],
    mid_wells: list[int],
    mid_right_well: list[bool],
    first_hole_pcs: list[int],
    scores_at_130: list[int],
    scores_at_230: list[int],
) -> dict[str, float]:
    """Aggregate evaluation metrics across completed episodes."""
    tot_lines = sum(r.lines or 0 for r in eps)
    tot_score = sum(r.score or 0 for r in eps)
    avg_lines = tot_lines / len(eps)
    avg_score = tot_score / len(eps)
    max_score = max(r.score or 0 for r in eps)
    avg_pcs = sum(r.length for r in eps) / len(eps)
    avg_ret = sum(r.total_reward for r in eps) / len(eps)
    max_lines = max(r.lines or 0 for r in eps)
    tetris_rate = (4.0 * clear_counts[4] / tot_lines) if tot_lines > 0 else 0.0
    pts_per_line = (tot_score / tot_lines) if tot_lines > 0 else 0.0
    return {
        "avg_lines": avg_lines,
        "max_lines": float(max_lines),
        "avg_score": avg_score,
        "max_score": float(max_score),
        "tetris_rate": tetris_rate,
        "pts_per_line": pts_per_line,
        "score_at_130": float(np.mean(scores_at_130)) if scores_at_130 else 0.0,
        "reached_130": float(len(scores_at_130)),
        "score_at_230": float(np.mean(scores_at_230)) if scores_at_230 else 0.0,
        "reached_230": float(len(scores_at_230)),
        "avg_pcs": avg_pcs,
        "avg_ret": avg_ret,
        "mid_holes": float(np.mean(mid_holes)) if mid_holes else 0.0,
        "first_hole_pc": float(np.mean(first_hole_pcs)) if first_hole_pcs else 0.0,
        "avg_well_depth": float(np.mean(mid_wells)) if mid_wells else 0.0,
        "right_well_rate": float(np.mean(mid_right_well)) if mid_right_well else 0.0,
    }


def _eval_sim_batched(
    env: SimTetrisPlacementEnv,
    agent: AfterstatePPOAgent,
    *,
    n_episodes: int,
    seed_start: int,
) -> tuple[list[EpisodeResults], dict[str, float], Counter]:
    """Run N greedy 1-ply SimTetrisPlacementEnv episodes in parallel in-process."""
    envs = [
        SimTetrisPlacementEnv(
            level=env.level,
            line_weight=env.line_weight,
            reward_mode=env.reward_mode,
            survival_bonus=env.survival_bonus,
            game_over_penalty=env.game_over_penalty,
            max_pieces=env.max_pieces,
            max_lines=env.max_lines,
        )
        for _ in range(n_episodes)
    ]
    clear_counts: Counter = Counter()
    placements_list: list[list[Placement]] = []
    next_types: list[int] = []
    cur_levels: list[int] = []
    active: list[bool] = []
    t0_list: list[float] = []
    elapsed_list: list[float] = [0.0] * n_episodes
    total_rewards: list[float] = [0.0] * n_episodes
    last_rewards: list[float] = [0.0] * n_episodes
    pieces_list: list[int] = [0] * n_episodes
    last_infos: list[dict[str, Any]] = [{} for _ in range(n_episodes)]
    ep_holes_list: list[list[int]] = [[] for _ in range(n_episodes)]
    ep_wells_list: list[list[int]] = [[] for _ in range(n_episodes)]
    ep_right_well_list: list[list[bool]] = [[] for _ in range(n_episodes)]
    fh_list: list[int | None] = [None] * n_episodes
    s130_list: list[int | None] = [None] * n_episodes
    s230_list: list[int | None] = [None] * n_episodes

    for i in range(n_episodes):
        _, next_type, placements = envs[i].reset(
            seed=seed_start + i, level=env.level, max_lines=env.max_lines
        )
        t0_list.append(time.perf_counter())
        placements_list.append(placements)
        next_types.append(next_type)
        cur_levels.append(env.level)
        active.append(bool(placements))

    while any(active):
        active_indices = [i for i, is_active in enumerate(active) if is_active]
        boards_batch: list[np.ndarray] = []
        lc_batch: list[np.ndarray] = []
        nt_batch: list[int] = []
        lvl_batch: list[int] = []
        for i in active_indices:
            boards_i, lc_i = _pack_placements(placements_list[i])
            boards_batch.append(boards_i)
            lc_batch.append(lc_i)
            nt_batch.append(next_types[i])
            lvl_batch.append(cur_levels[i])

        act_indices, _, _, _ = agent.select_placements_batch(
            boards_batch,
            lc_batch,
            nt_batch,
            greedy=True,
            current_levels=lvl_batch,
        )
        for pos, i in enumerate(active_indices):
            chosen_p = placements_list[i][int(act_indices[pos])]
            if chosen_p.lines_cleared > 0:
                clear_counts[chosen_p.lines_cleared] += 1
            board, next_type, placements, reward, term, trunc, info = envs[i].step(
                chosen_p
            )
            cur_levels[i] = int(info.get("current_level", cur_levels[i]))
            total_rewards[i] += reward
            last_rewards[i] = reward
            pieces_list[i] += 1
            last_infos[i] = info
            cur_lines = int(info.get("lines", 0))
            cur_score = int(info.get("score", 0))
            if s130_list[i] is None and cur_lines >= 130:
                s130_list[i] = cur_score
            if s230_list[i] is None and cur_lines >= 230:
                s230_list[i] = cur_score
            h, well_d, is_rw = _board_stack_metrics(board)
            ep_holes_list[i].append(h)
            ep_wells_list[i].append(well_d)
            ep_right_well_list[i].append(is_rw)
            if fh_list[i] is None and h > 0:
                fh_list[i] = pieces_list[i]
            next_types[i] = next_type
            placements_list[i] = placements
            if term or trunc or not placements:
                active[i] = False
                elapsed_list[i] = time.perf_counter() - t0_list[i]

    eps: list[EpisodeResults] = []
    mid_holes: list[int] = []
    mid_wells: list[int] = []
    mid_right_well: list[bool] = []
    first_hole_pcs: list[int] = []
    scores_at_130: list[int] = []
    scores_at_230: list[int] = []
    for i in range(n_episodes):
        fh_i = fh_list[i]
        if fh_i is not None:
            first_hole_pcs.append(fh_i)
        s130_i = s130_list[i]
        if s130_i is not None:
            scores_at_130.append(s130_i)
        s230_i = s230_list[i]
        if s230_i is not None:
            scores_at_230.append(s230_i)
        trim = slice(None, -5) if len(ep_holes_list[i]) > 5 else slice(None)
        mid_holes.extend(ep_holes_list[i][trim])
        mid_wells.extend(ep_wells_list[i][trim])
        mid_right_well.extend(ep_right_well_list[i][trim])
        eps.append(
            EpisodeResults(
                last_reward=last_rewards[i],
                total_reward=total_rewards[i],
                length=pieces_list[i],
                elapsed_time=elapsed_list[i],
                solved=False,
                score=last_infos[i].get("score"),
                lines=last_infos[i].get("lines"),
            )
        )

    diag = _summarize_eval(
        eps,
        clear_counts,
        mid_holes,
        mid_wells,
        mid_right_well,
        first_hole_pcs,
        scores_at_130,
        scores_at_230,
    )
    return eps, diag, clear_counts


def eval_episodes(
    env: SimTetrisPlacementEnv | TetrisPlacementEnv,
    agent: AfterstatePPOAgent,
    *,
    n_episodes: int,
    seed_start: int,
    two_ply: bool = False,
    top_k: int = 16,
    max_moves_per_drop: int = 16,
    prior_weight: float = 0.0,
) -> tuple[list[EpisodeResults], dict[str, float], Counter]:
    if isinstance(env, SimTetrisPlacementEnv) and not two_ply and n_episodes > 1:
        return _eval_sim_batched(
            env,
            agent,
            n_episodes=n_episodes,
            seed_start=seed_start,
        )

    eps: list[EpisodeResults] = []
    clear_counts: Counter = Counter()
    mid_holes: list[int] = []
    mid_wells: list[int] = []
    mid_right_well: list[bool] = []
    first_hole_pcs: list[int] = []
    scores_at_130: list[int] = []
    scores_at_230: list[int] = []

    for i in range(n_episodes):
        if isinstance(env, SimTetrisPlacementEnv):
            _, next_type, placements = env.reset(
                seed=seed_start + i, level=env.level, max_lines=env.max_lines
            )
        else:
            _, next_type, placements = env.reset(seed=seed_start + i)
        t0 = time.perf_counter()
        total_reward = 0.0
        last_reward = 0.0
        pieces = 0
        last_info: dict = {}
        ep_holes: list[int] = []
        ep_wells: list[int] = []
        ep_right_well: list[bool] = []
        fh: int | None = None
        s130: int | None = None
        s230: int | None = None
        cur_level = env.level
        cur_gravity = gravity_frames_for_level(cur_level)
        cur_max_moves = max_moves_per_drop
        while placements:
            if two_ply:
                chosen_p = agent.select_placement_2ply(
                    placements,
                    next_type,
                    max_moves_per_drop=cur_max_moves,
                    gravity_frames=cur_gravity,
                    top_k=top_k,
                    game_over_penalty=env.game_over_penalty,
                    current_level=cur_level,
                    prior_weight=prior_weight,
                )
            else:
                chosen_p, _, _, _, _ = agent.select_placement(
                    placements, next_type, greedy=True, current_level=cur_level
                )
            if chosen_p.lines_cleared > 0:
                clear_counts[chosen_p.lines_cleared] += 1
            board, next_type, placements, reward, term, trunc, info = env.step(chosen_p)
            cur_level = int(info.get("current_level", cur_level))
            cur_gravity = int(
                info.get("gravity_frames", gravity_frames_for_level(cur_level))
            )
            cur_max_moves = int(info.get("max_moves_per_drop", cur_max_moves))
            total_reward += reward
            last_reward = reward
            pieces += 1
            last_info = info
            cur_lines = int(info.get("lines", 0))
            cur_score = int(info.get("score", 0))
            if s130 is None and cur_lines >= 130:
                s130 = cur_score
            if s230 is None and cur_lines >= 230:
                s230 = cur_score
            h, well_d, is_rw = _board_stack_metrics(board)
            ep_holes.append(h)
            ep_wells.append(well_d)
            ep_right_well.append(is_rw)
            if fh is None and h > 0:
                fh = pieces
            if term or trunc:
                break
        if fh is not None:
            first_hole_pcs.append(fh)
        if s130 is not None:
            scores_at_130.append(s130)
        if s230 is not None:
            scores_at_230.append(s230)
        trim = slice(None, -5) if len(ep_holes) > 5 else slice(None)
        mid_holes.extend(ep_holes[trim])
        mid_wells.extend(ep_wells[trim])
        mid_right_well.extend(ep_right_well[trim])
        eps.append(
            EpisodeResults(
                last_reward=last_reward,
                total_reward=total_reward,
                length=pieces,
                elapsed_time=time.perf_counter() - t0,
                solved=False,
                score=last_info.get("score"),
                lines=last_info.get("lines"),
            )
        )

    diag = _summarize_eval(
        eps,
        clear_counts,
        mid_holes,
        mid_wells,
        mid_right_well,
        first_hole_pcs,
        scores_at_130,
        scores_at_230,
    )
    return eps, diag, clear_counts


def _format_eval(label: str, diag: dict[str, float], clears: Counter) -> str:
    c_str = f"1L={clears[1]} 2L={clears[2]} 3L={clears[3]} 4L={clears[4]}"
    extra = ""
    if diag.get("reached_130", 0.0) > 0:
        extra += f", s@130={diag['score_at_130']:,.0f} ({int(diag['reached_130'])})"
    if diag.get("reached_230", 0.0) > 0:
        extra += f", s@230={diag['score_at_230']:,.0f} ({int(diag['reached_230'])})"
    return (
        f"{label}: score={diag['avg_score']:,.0f} (max={diag['max_score']:,.0f}), "
        f"tr={diag['tetris_rate'] * 100:.1f}%, pts/L={diag['pts_per_line']:,.0f}, "
        f"ret={diag['avg_ret']:+.2f}, pcs={diag['avg_pcs']:.1f}, "
        f"lines={diag['avg_lines']:.2f} (max={int(diag['max_lines'])}), "
        f"holes={diag['mid_holes']:.1f} (1st@{diag['first_hole_pc']:.1f}), "
        f"well={diag['avg_well_depth']:.2f} (R={diag['right_well_rate'] * 100:.0f}%), "
        f"{c_str}{extra}"
    )


def main() -> None:
    args = parse_args()
    if args.num_envs < 1:
        raise ValueError(f"--num-envs must be >= 1, got {args.num_envs}.")
    if args.num_envs > 1 and not args.sim:
        raise ValueError(
            "--num-envs > 1 requires --sim (multi-env rollout is only supported for SimTetrisPlacementEnv)."
        )
    if args.env_backend == "rust" and not args.sim:
        raise ValueError("--env-backend rust requires --sim.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    import torch

    torch.manual_seed(args.seed)

    runtime_cfg = resolve_runtime_config(
        args.device,
        amp=args.amp,
        tf32=args.tf32,
        fused_adam=args.fused_adam,
        channels_last=args.channels_last,
        compile_mode=args.compile,
        fast_cuda=args.fast_cuda,
    )

    mode_tag = "sim-" if args.sim else ""
    exp_name = (
        args.name
        or f"Tetris-AfterstatePPO-resnet-{args.reward_mode}-{mode_tag}lvl{args.level}"
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    best_ckpt = f"runs/{exp_name}-{run_id}-best.pt"
    final_ckpt = f"runs/{exp_name}-{run_id}-final.pt"

    env_kwargs: dict[str, Any] = {
        "level": args.level,
        "line_weight": args.line_weight,
        "reward_mode": args.reward_mode,
        "survival_bonus": args.survival_bonus,
        "game_over_penalty": args.game_over_penalty,
        "max_pieces": args.max_pieces,
        "max_lines": args.max_lines,
    }
    env_cls = SimTetrisPlacementEnv if args.sim else TetrisPlacementEnv
    train_env = env_cls(**env_kwargs)
    vec_env: _InProcVectorSimEnv | _MpVectorSimEnv | _RustVectorSimEnv | None = (
        _make_vector_sim_env(args.num_envs, args.env_backend, env_kwargs)
        if args.num_envs > 1 or (args.sim and args.env_backend == "rust")
        else None
    )
    max_moves = max(1, gravity_frames_for_level(args.level) // 2)
    agent = AfterstatePPOAgent(
        channels=args.channels,
        num_blocks=args.num_blocks,
        learning_rate=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        vf_loss_beta=args.vf_loss_beta,
        critic_mode=args.critic_mode,
        hl_num_bins=args.hl_num_bins,
        hl_v_min=args.hl_v_min,
        hl_v_max=args.hl_v_max,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        max_grad_norm=args.max_grad_norm,
        include_next_piece=not args.no_next_piece,
        include_level_features=args.level_features,
        line_weight=args.line_weight,
        reward_mode=args.reward_mode,
        survival_bonus=args.survival_bonus,
        runtime=runtime_cfg,
    )
    resumed_meta: dict = {}
    if args.resume is not None:
        resumed_meta = agent.load(args.resume, load_optimizer=True)
    n_params = sum(p.numel() for p in agent._raw_net.parameters())
    total_updates = math.ceil(args.total_pieces / args.rollout_pieces)

    resume_line = (
        f"  Resume     : {args.resume} (prev_updates={agent.num_updates}, prev_pieces={resumed_meta.get('total_pieces', 0)})\n"
        if args.resume is not None
        else ""
    )
    critic_desc = (
        f"{args.critic_mode}({args.hl_num_bins} bins, [{args.hl_v_min:g}, {args.hl_v_max:g}])"
        if args.critic_mode == "hl_gauss"
        else args.critic_mode
    )
    mix_desc = (
        f" (mixed: {1 - args.ks_prob:.0%} lvl{args.level}/maxL={args.max_lines}, "
        f"{args.ks_prob:.0%} lvl29/maxL={args.ks_max_lines})"
        if args.ks_prob > 0 and args.sim
        else (f" (max_lines={args.max_lines})" if args.max_lines is not None else "")
    )
    runtime_dict = runtime_cfg.to_dict()
    print(
        f"=== Run Summary ===\n"
        f"  Experiment : {exp_name}\n"
        f"  Train Env  : {'SimTetrisPlacementEnv (1:1 NumPy)' if args.sim else 'TetrisPlacementEnv (real NES)'} "
        f"(num_envs={args.num_envs}, backend={args.env_backend})\n"
        f"  Level      : {args.level}{mix_desc}\n"
        f"  Reward     : mode={args.reward_mode}, line_weight={args.line_weight}, survival={args.survival_bonus}, game_over=-{args.game_over_penalty}\n"
        f"  Budget     : {args.total_pieces:,} pcs ({total_updates} updates x {args.rollout_pieces} pcs), best_metric={args.best_metric}\n"
        f"  Agent      : AfterstatePPOAgent (c={args.channels}, b={args.num_blocks}, lvl_feat={args.level_features}, critic={critic_desc}, params={n_params:,}, device={agent.device})\n"
        f"  Runtime    : {runtime_dict}\n"
        f"  PPO        : lr={args.lr}->{args.lr_end} (warmup={args.lr_warmup_frac:.0%}), ent={args.ent_coef}, clip={args.clip_coef}, epochs={args.update_epochs}, mb={args.minibatch_size}\n"
        f"{resume_line}"
        f"  Seed       : {args.seed}\n"
        f"==================="
    )

    episodes: list[EpisodeResults] = []
    stats_history: list[dict[str, float]] = []
    eval_history: list[dict[str, float]] = []
    best_metric: tuple[float, float] | None = None
    if (
        isinstance(resumed_meta.get("best_metric"), (list, tuple))
        and len(resumed_meta["best_metric"]) == 2
    ):
        best_metric = (
            float(resumed_meta["best_metric"][0]),
            float(resumed_meta["best_metric"][1]),
        )
    total_pieces = int(resumed_meta.get("total_pieces", 0))
    total_lines = 0
    ep_idx = 0
    eval_seed = args.seed + 5000

    def _sample_ep_spec(ep_number: int) -> tuple[int, int, int | None]:
        seed = args.seed + ep_number
        if args.sim and args.ks_prob > 0.0 and random.random() < args.ks_prob:
            return seed, 29, args.ks_max_lines
        return seed, args.level, args.max_lines

    def _reset_train_ep(ep_number: int) -> tuple[np.ndarray, int, list[Placement], int]:
        seed, lvl, max_l = _sample_ep_spec(ep_number)
        if isinstance(train_env, SimTetrisPlacementEnv):
            b, nt, pls = train_env.reset(seed=seed, level=lvl, max_lines=max_l)
            return b, nt, pls, lvl
        b, nt, pls = train_env.reset(seed=seed)
        return b, nt, pls, args.level

    next_type = 0
    placements: list[Placement] = []
    cur_level = args.level
    ep_t0 = time.perf_counter()
    ep_ret = 0.0
    ep_last_r = 0.0
    ep_len = 0

    env_boards: list[np.ndarray] = []
    env_lines_cleared: list[np.ndarray] = []
    env_next_types: list[int] = []
    env_cur_levels: list[int] = []
    env_ep_t0: list[float] = []
    env_ep_ret: list[float] = []
    env_ep_last_r: list[float] = []
    env_ep_len: list[int] = []

    t_train_start = time.perf_counter()
    run_pieces = 0
    warmup_updates = int(total_updates * args.lr_warmup_frac)

    try:
        if vec_env is not None:
            init_specs: list[tuple[int, int, int | None]] = []
            for _ in range(args.num_envs):
                init_specs.append(_sample_ep_spec(ep_idx))
                ep_idx += 1
            init_res = vec_env.reset_all(init_specs)
            now = time.perf_counter()
            for (_seed, lvl, _max_l), (b_i, lc_i, nt_i) in zip(
                init_specs, init_res, strict=True
            ):
                env_boards.append(b_i)
                env_lines_cleared.append(lc_i)
                env_next_types.append(nt_i)
                env_cur_levels.append(lvl)
                env_ep_t0.append(now)
                env_ep_ret.append(0.0)
                env_ep_last_r.append(0.0)
                env_ep_len.append(0)
        else:
            _, next_type, placements, cur_level = _reset_train_ep(ep_idx)
            ep_t0 = time.perf_counter()

        for upd in range(1, total_updates + 1):
            if warmup_updates > 0 and upd <= warmup_updates:
                cur_lr = args.lr * upd / warmup_updates
            else:
                decay_total = max(1, total_updates - warmup_updates - 1)
                decay_pos = min(1.0, (upd - warmup_updates - 1) / decay_total)
                cur_lr = args.lr_end + (args.lr - args.lr_end) * 0.5 * (
                    1.0 + math.cos(math.pi * decay_pos)
                )
            agent.optimizer.param_groups[0]["lr"] = cur_lr

            t_infer = 0.0
            t_env = 0.0
            t_upd_start = 0.0
            if vec_env is not None:
                per_env_rollout: list[list[RolloutStep]] = [
                    [] for _ in range(args.num_envs)
                ]
                collected = 0
                while collected < args.rollout_pieces:
                    t0 = time.perf_counter()
                    act_indices, log_probs, vals_before, vals_after = (
                        agent.select_placements_batch(
                            env_boards,
                            env_lines_cleared,
                            env_next_types,
                            greedy=False,
                            current_levels=env_cur_levels,
                        )
                    )
                    t1 = time.perf_counter()
                    step_results = vec_env.step_all(act_indices)
                    t2 = time.perf_counter()
                    t_infer += t1 - t0
                    t_env += t2 - t1
                    done_resets: list[tuple[int, int, int, int | None]] = []
                    for i in range(args.num_envs):
                        (
                            next_boards,
                            next_lc,
                            next_nt,
                            reward,
                            term,
                            trunc,
                            info,
                        ) = step_results[i]
                        done = term or trunc or len(next_boards) == 0
                        per_env_rollout[i].append(
                            RolloutStep(
                                cand_boards=env_boards[i],
                                next_piece=env_next_types[i],
                                action_idx=int(act_indices[i]),
                                old_log_prob=float(log_probs[i]),
                                value_before=float(vals_before[i]),
                                value_after=float(vals_after[i]),
                                reward=reward,
                                done=done,
                                level=env_cur_levels[i],
                            )
                        )
                        collected += 1
                        env_ep_ret[i] += reward
                        env_ep_last_r[i] = reward
                        env_ep_len[i] += 1
                        total_pieces += 1
                        run_pieces += 1

                        if done:
                            total_lines += int(info.get("lines", 0))
                            episodes.append(
                                EpisodeResults(
                                    last_reward=env_ep_last_r[i],
                                    total_reward=env_ep_ret[i],
                                    length=env_ep_len[i],
                                    elapsed_time=time.perf_counter() - env_ep_t0[i],
                                    solved=False,
                                    score=info.get("score"),
                                    lines=info.get("lines"),
                                )
                            )
                            seed_i, lvl_i, max_l_i = _sample_ep_spec(ep_idx)
                            ep_idx += 1
                            done_resets.append((i, seed_i, lvl_i, max_l_i))
                        else:
                            env_boards[i] = next_boards
                            env_lines_cleared[i] = next_lc
                            env_next_types[i] = next_nt
                            env_cur_levels[i] = int(
                                info.get("current_level", env_cur_levels[i])
                            )

                    if done_resets:
                        t_r0 = time.perf_counter()
                        reset_outputs = vec_env.reset_many(done_resets)
                        now = time.perf_counter()
                        t_env += now - t_r0
                        for (i, _seed, lvl_i, _max_l), (b_i, lc_i, nt_i) in zip(
                            done_resets, reset_outputs, strict=True
                        ):
                            env_boards[i] = b_i
                            env_lines_cleared[i] = lc_i
                            env_next_types[i] = nt_i
                            env_cur_levels[i] = lvl_i
                            env_ep_t0[i] = now
                            env_ep_ret[i] = 0.0
                            env_ep_last_r[i] = 0.0
                            env_ep_len[i] = 0

                last_values = [
                    0.0 if (not traj or traj[-1].done) else traj[-1].value_after
                    for traj in per_env_rollout
                ]
                t_upd_start = time.perf_counter()
                stats = agent.update(per_env_rollout, last_value=last_values)
                t_update = time.perf_counter() - t_upd_start
            else:
                rollout: list[RolloutStep] = []
                while len(rollout) < args.rollout_pieces:
                    cand_boards = np.stack([p.board for p in placements], axis=0)
                    t0 = time.perf_counter()
                    chosen_p, act_idx, log_prob, val_before, val_after = (
                        agent.select_placement(
                            placements,
                            next_type,
                            greedy=False,
                            current_level=cur_level,
                            cand_boards=cand_boards,
                        )
                    )
                    t1 = time.perf_counter()
                    step_level = cur_level
                    _, next_next_type, next_placements, reward, term, trunc, info = (
                        train_env.step(chosen_p)
                    )
                    t2 = time.perf_counter()
                    t_infer += t1 - t0
                    t_env += t2 - t1
                    cur_level = int(info.get("current_level", cur_level))
                    done = term or trunc
                    rollout.append(
                        RolloutStep(
                            cand_boards=cand_boards,
                            next_piece=next_type,
                            action_idx=act_idx,
                            old_log_prob=log_prob,
                            value_before=val_before,
                            value_after=val_after,
                            reward=reward,
                            done=done,
                            level=step_level,
                        )
                    )
                    ep_ret += reward
                    ep_last_r = reward
                    ep_len += 1
                    total_pieces += 1
                    run_pieces += 1

                    if done or not next_placements:
                        total_lines += info.get("lines", 0)
                        episodes.append(
                            EpisodeResults(
                                last_reward=ep_last_r,
                                total_reward=ep_ret,
                                length=ep_len,
                                elapsed_time=time.perf_counter() - ep_t0,
                                solved=False,
                                score=info.get("score"),
                                lines=info.get("lines"),
                            )
                        )
                        ep_idx += 1
                        _, next_type, placements, cur_level = _reset_train_ep(ep_idx)
                        ep_t0 = time.perf_counter()
                        ep_ret = 0.0
                        ep_last_r = 0.0
                        ep_len = 0
                    else:
                        next_type = next_next_type
                        placements = next_placements

                last_val = (
                    0.0
                    if (not rollout or rollout[-1].done)
                    else rollout[-1].value_after
                )
                t_upd_start = time.perf_counter()
                stats = agent.update(rollout, last_value=last_val)
                t_update = time.perf_counter() - t_upd_start
            t_step_total = max(1e-6, t_infer + t_env + t_update)
            stats["lr"] = cur_lr
            stats["infer_s"] = t_infer
            stats["env_s"] = t_env
            stats["update_s"] = t_update
            stats_history.append(stats)

            if (
                upd == 1
                or upd % max(1, total_updates // 10) == 0
                or upd == total_updates
            ):
                wall = max(1e-6, time.perf_counter() - t_train_start)
                recent = episodes[-50:] if episodes else []
                avg_ret = (
                    sum(r.total_reward for r in recent) / len(recent) if recent else 0.0
                )
                avg_pcs = sum(r.length for r in recent) / len(recent) if recent else 0.0
                avg_lines = (
                    sum(r.lines or 0 for r in recent) / len(recent) if recent else 0.0
                )
                print(
                    f"[upd {upd:>3}/{total_updates}] pcs={total_pieces:>6} eps={len(episodes):>4} "
                    f"lr={cur_lr:.1e} ret={avg_ret:>+5.2f} len={avg_pcs:>4.1f} "
                    f"lines={avg_lines:.2f} (tot={total_lines}) "
                    f"ent={stats['entropy']:.2f} kl={stats['kl']:.4f} "
                    f"vl={stats['v_loss']:.3f} v={stats['mean_v']:.2f}/{stats['max_ret']:.1f} "
                    f"gn={stats['grad_norm']:.2f} ({run_pieces / wall:.1f} pcs/s "
                    f"t={100 * t_infer / t_step_total:.0f}%/"
                    f"{100 * t_env / t_step_total:.0f}%/"
                    f"{100 * t_update / t_step_total:.0f}%)"
                )

            if args.eval_every > 0 and (
                upd % args.eval_every == 0 or upd == total_updates
            ):
                _, diag, clears = eval_episodes(
                    train_env,
                    agent,
                    n_episodes=args.eval_episodes,
                    seed_start=eval_seed,
                    two_ply=False,
                )
                diag["update"] = float(upd)
                eval_history.append(diag)
                print(f"  {_format_eval(f'Eval upd {upd}', diag, clears)}")
                if args.best_metric == "score":
                    metric = (diag["avg_score"], diag["avg_ret"])
                elif args.best_metric == "reward":
                    metric = (diag["avg_ret"], diag["avg_score"])
                else:
                    metric = (diag["avg_lines"], diag["avg_ret"])
                if best_metric is None or metric > best_metric:
                    best_metric = metric
                    agent.save(
                        best_ckpt,
                        metadata={
                            "update": upd,
                            "total_pieces": total_pieces,
                            **diag,
                        },
                        include_optimizer=False,
                    )

        train_duration_s = time.perf_counter() - t_train_start
        agent.save(
            final_ckpt,
            metadata={
                "total_pieces": total_pieces,
                "num_updates": agent.num_updates,
                "best_metric": best_metric,
            },
        )
        train_log = _save_jsonl(
            f"runs/{exp_name}-{run_id}-train.jsonl",
            exp_name,
            "train",
            episodes,
            metadata={
                "algo": "afterstate_ppo",
                "channels": args.channels,
                "num_blocks": args.num_blocks,
                "n_params": n_params,
                "sim_train": args.sim,
                "num_envs": args.num_envs,
                "env_backend": args.env_backend,
                "runtime": runtime_dict,
                "level": args.level,
                "reward_mode": args.reward_mode,
                "line_weight": args.line_weight,
                "survival_bonus": args.survival_bonus,
                "game_over_penalty": args.game_over_penalty,
                "lr": args.lr,
                "lr_end": args.lr_end,
                "critic_mode": args.critic_mode,
                "hl_num_bins": args.hl_num_bins,
                "hl_v_min": args.hl_v_min,
                "hl_v_max": args.hl_v_max,
                "best_metric_key": args.best_metric,
                "include_level_features": args.level_features,
                "max_pieces": args.max_pieces,
                "max_lines": args.max_lines,
                "ks_prob": args.ks_prob,
                "ks_max_lines": args.ks_max_lines,
                "gamma": args.gamma,
                "gae_lambda": args.gae_lambda,
                "ent_coef": args.ent_coef,
                "rollout_pieces": args.rollout_pieces,
                "total_pieces": total_pieces,
                "total_lines": total_lines,
                "train_duration_s": round(train_duration_s, 2),
                "device": str(agent.device),
                "seed": args.seed,
                "best_checkpoint": best_ckpt,
                "final_checkpoint": final_ckpt,
                "best_metric": best_metric,
                "stats_history": stats_history,
                "eval_history": eval_history,
            },
        )
        print(
            f"Train done in {train_duration_s:.1f}s ({train_duration_s / 60:.2f}m) | "
            f"eps={len(episodes)}, total_lines={total_lines}, total_pieces={total_pieces}, "
            f"log={train_log}"
        )

        if args.test_episodes <= 0:
            print("skipping real NES test (--test-episodes 0)")
            return

        print("testing (greedy on real NES)")
        t_test_start = time.perf_counter()
        test_seed = args.seed + 1000
        test_env = (
            TetrisPlacementEnv(
                level=args.level,
                line_weight=args.line_weight,
                reward_mode=args.reward_mode,
                survival_bonus=args.survival_bonus,
                game_over_penalty=args.game_over_penalty,
                max_pieces=args.max_pieces,
                max_lines=args.max_lines,
            )
            if args.sim
            else train_env
        )
        try:
            test_eps, test_diag, test_clears = eval_episodes(
                test_env, agent, n_episodes=args.test_episodes, seed_start=test_seed
            )
            print(_format_eval("Test 1-ply final.pt real NES", test_diag, test_clears))
            two_ply_eps: list[EpisodeResults] = []
            d2: dict[str, float] = {}
            if args.two_ply_test:
                two_ply_eps, d2, c2 = eval_episodes(
                    test_env,
                    agent,
                    n_episodes=args.two_ply_episodes,
                    seed_start=test_seed,
                    two_ply=True,
                    top_k=args.top_k,
                    max_moves_per_drop=max_moves,
                    prior_weight=args.two_ply_prior_weight,
                )
                print(
                    _format_eval(
                        f"Test 2-ply (k={args.top_k}, pw={args.two_ply_prior_weight:g}) final.pt real NES",
                        d2,
                        c2,
                    )
                )

            if Path(best_ckpt).exists():
                best_agent = AfterstatePPOAgent(
                    channels=args.channels,
                    num_blocks=args.num_blocks,
                    include_next_piece=not args.no_next_piece,
                    include_level_features=args.level_features,
                    critic_mode=args.critic_mode,
                    hl_num_bins=args.hl_num_bins,
                    hl_v_min=args.hl_v_min,
                    hl_v_max=args.hl_v_max,
                    line_weight=args.line_weight,
                    reward_mode=args.reward_mode,
                    survival_bonus=args.survival_bonus,
                    runtime=runtime_cfg,
                )
                best_agent.load(best_ckpt, load_optimizer=False)
                _, bd1, bc1 = eval_episodes(
                    test_env,
                    best_agent,
                    n_episodes=args.test_episodes,
                    seed_start=test_seed,
                )
                print(_format_eval("Test 1-ply best.pt real NES", bd1, bc1))
                if args.two_ply_test:
                    _, bd2, bc2 = eval_episodes(
                        test_env,
                        best_agent,
                        n_episodes=args.two_ply_episodes,
                        seed_start=test_seed,
                        two_ply=True,
                        top_k=args.top_k,
                        max_moves_per_drop=max_moves,
                        prior_weight=args.two_ply_prior_weight,
                    )
                    print(
                        _format_eval(
                            f"Test 2-ply (k={args.top_k}, pw={args.two_ply_prior_weight:g}) best.pt real NES",
                            bd2,
                            bc2,
                        )
                    )

            if args.ks_prob > 0.0:
                ks_env = TetrisPlacementEnv(
                    level=29,
                    line_weight=args.line_weight,
                    reward_mode=args.reward_mode,
                    survival_bonus=args.survival_bonus,
                    game_over_penalty=args.game_over_penalty,
                    max_pieces=args.max_pieces,
                    max_lines=args.ks_max_lines,
                )
                try:
                    _, kd1, kc1 = eval_episodes(
                        ks_env,
                        agent,
                        n_episodes=args.test_episodes,
                        seed_start=test_seed,
                    )
                    print(
                        _format_eval(
                            "Test 1-ply final.pt real NES (KS lvl29)", kd1, kc1
                        )
                    )
                finally:
                    ks_env.close()
        finally:
            if args.sim:
                test_env.close()

        test_duration_s = time.perf_counter() - t_test_start
        _save_jsonl(
            f"runs/{exp_name}-{run_id}-test.jsonl",
            exp_name,
            "test",
            test_eps,
            metadata={
                "algo": "afterstate_ppo",
                "eval_env": "real_nes",
                "eval_ply": 1,
                "level": args.level,
                "seed": test_seed,
                "device": str(agent.device),
                "test_duration_s": round(test_duration_s, 2),
                **test_diag,
            },
        )
        if two_ply_eps:
            _save_jsonl(
                f"runs/{exp_name}-{run_id}-test-2ply.jsonl",
                exp_name,
                "test_2ply",
                two_ply_eps,
                metadata={
                    "algo": "afterstate_ppo",
                    "eval_env": "real_nes",
                    "eval_ply": 2,
                    "level": args.level,
                    "seed": test_seed,
                    "device": str(agent.device),
                    "top_k": args.top_k,
                    **d2,
                },
            )
    finally:
        if vec_env is not None:
            vec_env.close()
        train_env.close()


if __name__ == "__main__":
    main()
