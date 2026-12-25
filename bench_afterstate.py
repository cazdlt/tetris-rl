"""Micro-benchmark harness for Fases 0, 1, and 2 of AfterstatePPOAgent + SimTetrisPlacementEnv."""

import argparse
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.agents.afterstate_ppo_agent import AfterstatePPOAgent, RolloutStep
from rl.agents.runtime import RuntimeConfig, resolve_runtime_config
from rl.environments.placements import (
    Placement,
    SimTetrisPlacementEnv,
    gravity_frames_for_level,
)

_ACTIVE_OUTPUT_PATH: Path | None = None


# Output row schema written as JSONL and printed as a compact table.
@dataclass(slots=True)
class BenchResult:
    """Single benchmark measurement row matching the bench JSONL contract."""

    name: str
    device: str
    gpu_name: str
    cpus: int
    channels: int
    num_blocks: int
    num_envs: int
    env_backend: str
    rollout_pieces: int
    minibatch_size: int
    amp: str
    tf32: bool
    fused_adam: bool
    channels_last: bool
    compile_mode: str
    bfs_ms_per_pc: float
    rollout_pcs_per_s: float
    update_ms_per_upd: float
    total_pcs_per_s: float
    eval_2ply_ms_per_pc: float
    gpu_mem_mb: float
    rss_mb: float


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _reset_gpu_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _gpu_peak_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return 0.0


def _rss_mb() -> float:
    """Return process peak RSS in MiB (bytes on macOS, KiB on Linux)."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024**2)
    return raw / 1024.0


def _gpu_name(device: torch.device) -> str:
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(device))
    return device.type


def _pack_placements(
    placements: list[Placement],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a placement list into compact `(boards_uint8, lines_cleared_uint8)` arrays."""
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


def _make_agent(
    args: argparse.Namespace,
    runtime: RuntimeConfig,
    *,
    channels: int,
    num_blocks: int,
    minibatch_size: int,
) -> AfterstatePPOAgent:
    return AfterstatePPOAgent(
        channels=channels,
        num_blocks=num_blocks,
        minibatch_size=minibatch_size,
        critic_mode=args.critic_mode,
        reward_mode=args.reward_mode,
        include_level_features=not args.no_level_features,
        runtime=runtime,
    )


def _make_env(args: argparse.Namespace) -> SimTetrisPlacementEnv:
    return SimTetrisPlacementEnv(
        level=args.level,
        reward_mode=args.reward_mode,
        max_pieces=1_000,
    )


def _sim_worker_loop(
    conn: Connection,
    level: int,
    reward_mode: str,
    max_pieces: int,
) -> None:
    """Subprocess loop holding a SimTetrisPlacementEnv and its last_placements."""
    env = SimTetrisPlacementEnv(
        level=level,
        reward_mode=reward_mode,
        max_pieces=max_pieces,
    )
    last_placements: list[Placement] = []
    try:
        while True:
            cmd = conn.recv()
            op = cmd[0]
            if op == "reset":
                _, seed, ep_level = cmd
                t0 = time.perf_counter()
                _, next_type, last_placements = env.reset(seed=seed, level=ep_level)
                bfs_ms = (time.perf_counter() - t0) * 1000.0
                boards, lines = _pack_placements(last_placements)
                conn.send((boards, lines, next_type, int(ep_level), bfs_ms))
            elif op == "step":
                _, action_idx = cmd
                chosen = last_placements[int(action_idx)]
                t0 = time.perf_counter()
                _, next_type, last_placements, reward, term, trunc, info = env.step(
                    chosen
                )
                bfs_ms = (time.perf_counter() - t0) * 1000.0
                done = bool(term or trunc or not last_placements)
                boards, lines = _pack_placements([] if done else last_placements)
                compact_info = {
                    "lines": int(info.get("lines", 0)),
                    "score": int(info.get("score", 0)),
                    "pieces": int(info.get("pieces", 0)),
                    "current_level": int(info.get("current_level", level)),
                    "gravity_frames": int(
                        info.get("gravity_frames", gravity_frames_for_level(level))
                    ),
                    "bfs_ms": bfs_ms,
                }
                conn.send((boards, lines, next_type, float(reward), done, compact_info))
            elif op == "close":
                break
            else:
                raise ValueError(f"Unknown worker command: {op!r}")
    finally:
        env.close()
        conn.close()


class _InProcVecEnv:
    """In-process vectorized wrapper over SimTetrisPlacementEnv."""

    def __init__(self, n_envs: int, args: argparse.Namespace):
        self.n_envs = n_envs
        self.level = args.level
        self.envs = [_make_env(args) for _ in range(n_envs)]
        self.last_placements: list[list[Placement]] = [[] for _ in range(n_envs)]
        self.cur_levels: list[int] = [args.level] * n_envs

    def reset_all(
        self, seed_base: int
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[int], float]:
        boards_b: list[np.ndarray] = []
        lines_b: list[np.ndarray] = []
        next_types: list[int] = []
        levels: list[int] = []
        bfs_ms = 0.0
        for i, env in enumerate(self.envs):
            t0 = time.perf_counter()
            _, next_type, placements = env.reset(seed=seed_base + i, level=self.level)
            bfs_ms += (time.perf_counter() - t0) * 1000.0
            self.last_placements[i] = placements
            self.cur_levels[i] = self.level
            b, lc = _pack_placements(placements)
            boards_b.append(b)
            lines_b.append(lc)
            next_types.append(next_type)
            levels.append(self.level)
        return boards_b, lines_b, next_types, levels, bfs_ms

    def reset_one(
        self, idx: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray, int, int, float]:
        t0 = time.perf_counter()
        _, next_type, placements = self.envs[idx].reset(seed=seed, level=self.level)
        bfs_ms = (time.perf_counter() - t0) * 1000.0
        self.last_placements[idx] = placements
        self.cur_levels[idx] = self.level
        b, lc = _pack_placements(placements)
        return b, lc, next_type, self.level, bfs_ms

    def step_all(
        self, action_indices: np.ndarray
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray],
        list[int],
        list[float],
        list[bool],
        list[int],
        float,
    ]:
        boards_b: list[np.ndarray] = []
        lines_b: list[np.ndarray] = []
        next_types: list[int] = []
        rewards: list[float] = []
        dones: list[bool] = []
        levels: list[int] = []
        bfs_ms = 0.0
        for i, env in enumerate(self.envs):
            chosen = self.last_placements[i][int(action_indices[i])]
            t0 = time.perf_counter()
            _, next_type, placements, reward, term, trunc, info = env.step(chosen)
            bfs_ms += (time.perf_counter() - t0) * 1000.0
            done = bool(term or trunc or not placements)
            self.last_placements[i] = [] if done else placements
            lvl = int(info.get("current_level", self.cur_levels[i]))
            self.cur_levels[i] = lvl
            b, lc = _pack_placements(self.last_placements[i])
            boards_b.append(b)
            lines_b.append(lc)
            next_types.append(next_type)
            rewards.append(float(reward))
            dones.append(done)
            levels.append(lvl)
        return boards_b, lines_b, next_types, rewards, dones, levels, bfs_ms

    def close(self) -> None:
        for env in self.envs:
            env.close()


class _MpVecEnv:
    """Spawn-based multiprocessing wrapper keeping Placement objects inside workers."""

    def __init__(self, n_envs: int, args: argparse.Namespace):
        self.n_envs = n_envs
        self.level = args.level
        ctx = mp.get_context("spawn")
        self.conns: list[Connection] = []
        self.procs: list[Any] = []
        for _ in range(n_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_sim_worker_loop,
                args=(child_conn, args.level, args.reward_mode, 1_000),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(proc)

    def reset_all(
        self, seed_base: int
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[int], float]:
        for i, conn in enumerate(self.conns):
            conn.send(("reset", seed_base + i, self.level))
        boards_b: list[np.ndarray] = []
        lines_b: list[np.ndarray] = []
        next_types: list[int] = []
        levels: list[int] = []
        bfs_ms = 0.0
        for conn in self.conns:
            b, lc, nt, lvl, w_bfs = conn.recv()
            boards_b.append(b)
            lines_b.append(lc)
            next_types.append(nt)
            levels.append(lvl)
            bfs_ms += w_bfs
        return boards_b, lines_b, next_types, levels, bfs_ms

    def reset_one(
        self, idx: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray, int, int, float]:
        self.conns[idx].send(("reset", seed, self.level))
        return self.conns[idx].recv()

    def step_all(
        self, action_indices: np.ndarray
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray],
        list[int],
        list[float],
        list[bool],
        list[int],
        float,
    ]:
        for i, conn in enumerate(self.conns):
            conn.send(("step", int(action_indices[i])))
        boards_b: list[np.ndarray] = []
        lines_b: list[np.ndarray] = []
        next_types: list[int] = []
        rewards: list[float] = []
        dones: list[bool] = []
        levels: list[int] = []
        bfs_ms = 0.0
        for conn in self.conns:
            b, lc, nt, reward, done, info = conn.recv()
            boards_b.append(b)
            lines_b.append(lc)
            next_types.append(nt)
            rewards.append(reward)
            dones.append(done)
            levels.append(int(info["current_level"]))
            bfs_ms += float(info["bfs_ms"])
        return boards_b, lines_b, next_types, rewards, dones, levels, bfs_ms

    def close(self) -> None:
        for conn in self.conns:
            conn.send(("close",))
        for proc in self.procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
        for conn in self.conns:
            conn.close()


def _collect_single_rollout(
    env: SimTetrisPlacementEnv,
    agent: AfterstatePPOAgent,
    rollout_pieces: int,
    seed_counter: int,
) -> tuple[list[RolloutStep], float, float, float, int]:
    """Collect a single-env rollout and return `(steps, last_value, elapsed_s, bfs_ms, next_seed)`."""
    steps: list[RolloutStep] = []
    bfs_ms = 0.0
    t_start = time.perf_counter()
    _, next_type, placements = env.reset(seed=seed_counter, level=env.level)
    seed_counter += 1
    cur_level = env.level

    while len(steps) < rollout_pieces:
        if not placements:
            _, next_type, placements = env.reset(seed=seed_counter, level=env.level)
            seed_counter += 1
            cur_level = env.level
            continue
        cand_boards = np.stack([p.board for p in placements], axis=0).astype(
            np.uint8, copy=False
        )
        chosen_p, action_idx, log_prob, value_before, value_after = (
            agent.select_placement(
                placements,
                next_type,
                greedy=False,
                current_level=cur_level,
                cand_boards=cand_boards,
            )
        )
        t_bfs = time.perf_counter()
        _, next_next_type, next_placements, reward, term, trunc, info = env.step(
            chosen_p
        )
        bfs_ms += (time.perf_counter() - t_bfs) * 1000.0
        done = bool(term or trunc or not next_placements)
        steps.append(
            RolloutStep(
                cand_boards=cand_boards,
                next_piece=next_type,
                action_idx=action_idx,
                old_log_prob=log_prob,
                value_before=value_before,
                value_after=value_after,
                reward=float(reward),
                done=done,
                level=cur_level,
            )
        )
        next_type = next_next_type
        placements = [] if done else next_placements
        cur_level = int(info.get("current_level", cur_level))

    last_value = 0.0 if steps[-1].done else steps[-1].value_after
    _sync_device(agent.runtime.device)
    elapsed_s = time.perf_counter() - t_start
    return steps, last_value, elapsed_s, bfs_ms, seed_counter


def _collect_vec_rollout(
    vec_env: _InProcVecEnv | _MpVecEnv,
    agent: AfterstatePPOAgent,
    rollout_pieces: int,
    seed_counter: int,
) -> tuple[list[list[RolloutStep]], list[float], float, float, int]:
    """Collect a multi-env rollout using `select_placements_batch`."""
    n = vec_env.n_envs
    trajs: list[list[RolloutStep]] = [[] for _ in range(n)]
    t_start = time.perf_counter()
    boards_b, lines_b, next_types, levels, bfs_ms = vec_env.reset_all(seed_counter)
    seed_counter += n
    collected = 0

    while collected < rollout_pieces:
        act_idx, log_probs, v_before, v_after = agent.select_placements_batch(
            boards_b,
            lines_b,
            next_types,
            greedy=False,
            current_levels=levels,
        )
        (
            next_boards_b,
            next_lines_b,
            next_next_types,
            rewards,
            dones,
            next_levels,
            s_bfs,
        ) = vec_env.step_all(act_idx)
        bfs_ms += s_bfs

        for i in range(n):
            trajs[i].append(
                RolloutStep(
                    cand_boards=boards_b[i],
                    next_piece=next_types[i],
                    action_idx=int(act_idx[i]),
                    old_log_prob=float(log_probs[i]),
                    value_before=float(v_before[i]),
                    value_after=float(v_after[i]),
                    reward=rewards[i],
                    done=dones[i],
                    level=levels[i],
                )
            )
            collected += 1
            if dones[i]:
                nb, nl, nnt, nlvl, r_bfs = vec_env.reset_one(i, seed_counter)
                seed_counter += 1
                bfs_ms += r_bfs
                next_boards_b[i] = nb
                next_lines_b[i] = nl
                next_next_types[i] = nnt
                next_levels[i] = nlvl

        boards_b = next_boards_b
        lines_b = next_lines_b
        next_types = next_next_types
        levels = next_levels

    last_values = [0.0 if (not t or t[-1].done) else t[-1].value_after for t in trajs]
    _sync_device(agent.runtime.device)
    elapsed_s = time.perf_counter() - t_start
    return trajs, last_values, elapsed_s, bfs_ms, seed_counter


def _bench_2ply_eval(
    env: SimTetrisPlacementEnv,
    agent: AfterstatePPOAgent,
    n_pieces: int,
    seed: int,
) -> float:
    """Measure average ms/piece for 2-ply lookahead eval (0.0 if skipped)."""
    if n_pieces <= 0:
        return 0.0
    _, next_type, placements = env.reset(seed=seed, level=env.level)
    cur_level = env.level
    cur_gravity = gravity_frames_for_level(cur_level)
    cur_max_moves = 16

    # 2 warmup pieces to stabilize kernels / caches.
    for _ in range(2):
        if not placements:
            _, next_type, placements = env.reset(seed=seed + 1, level=env.level)
            cur_level = env.level
            cur_gravity = gravity_frames_for_level(cur_level)
        p = agent.select_placement_2ply(
            placements,
            next_type,
            max_moves_per_drop=cur_max_moves,
            gravity_frames=cur_gravity,
            top_k=16,
            game_over_penalty=env.game_over_penalty,
            current_level=cur_level,
        )
        _, next_type, placements, _, term, trunc, info = env.step(p)
        cur_level = int(info.get("current_level", cur_level))
        cur_gravity = int(
            info.get("gravity_frames", gravity_frames_for_level(cur_level))
        )
        if term or trunc or not placements:
            _, next_type, placements = env.reset(seed=seed + 2, level=env.level)
            cur_level = env.level
            cur_gravity = gravity_frames_for_level(cur_level)

    _sync_device(agent.runtime.device)
    t0 = time.perf_counter()
    ep_seed = seed + 10
    for _ in range(n_pieces):
        if not placements:
            _, next_type, placements = env.reset(seed=ep_seed, level=env.level)
            ep_seed += 1
            cur_level = env.level
            cur_gravity = gravity_frames_for_level(cur_level)
        p = agent.select_placement_2ply(
            placements,
            next_type,
            max_moves_per_drop=cur_max_moves,
            gravity_frames=cur_gravity,
            top_k=16,
            game_over_penalty=env.game_over_penalty,
            current_level=cur_level,
        )
        _, next_type, placements, _, term, trunc, info = env.step(p)
        cur_level = int(info.get("current_level", cur_level))
        cur_gravity = int(
            info.get("gravity_frames", gravity_frames_for_level(cur_level))
        )
        if term or trunc or not placements:
            _, next_type, placements = env.reset(seed=ep_seed, level=env.level)
            ep_seed += 1
            cur_level = env.level
            cur_gravity = gravity_frames_for_level(cur_level)

    _sync_device(agent.runtime.device)
    return (time.perf_counter() - t0) * 1000.0 / n_pieces


def _bench_batched_1ply_eval(
    args: argparse.Namespace,
    agent: AfterstatePPOAgent,
    n_episodes: int = 15,
    seed_start: int = 50_000,
) -> tuple[float, float]:
    """Run `n_episodes` in parallel using greedy `select_placements_batch`; return `(pcs_per_s, total_pcs)`."""
    envs = [_make_env(args) for _ in range(n_episodes)]
    active = [True] * n_episodes
    last_placements: list[list[Placement]] = [[] for _ in range(n_episodes)]
    boards_b: list[np.ndarray] = []
    lines_b: list[np.ndarray] = []
    next_types: list[int] = []
    levels: list[int] = []
    for i, env in enumerate(envs):
        _, nt, pls = env.reset(seed=seed_start + i, level=args.level)
        last_placements[i] = pls
        b, lc = _pack_placements(pls)
        boards_b.append(b)
        lines_b.append(lc)
        next_types.append(nt)
        levels.append(args.level)

    total_pcs = 0
    _sync_device(agent.runtime.device)
    t0 = time.perf_counter()
    while any(active):
        idxs = [i for i, a in enumerate(active) if a]
        act_idx, _, _, _ = agent.select_placements_batch(
            [boards_b[i] for i in idxs],
            [lines_b[i] for i in idxs],
            [next_types[i] for i in idxs],
            greedy=True,
            current_levels=[levels[i] for i in idxs],
        )
        for pos, i in enumerate(idxs):
            chosen = last_placements[i][int(act_idx[pos])]
            _, nt, pls, _, term, trunc, info = envs[i].step(chosen)
            total_pcs += 1
            if term or trunc or not pls:
                active[i] = False
                last_placements[i] = []
            else:
                last_placements[i] = pls
                b, lc = _pack_placements(pls)
                boards_b[i] = b
                lines_b[i] = lc
                next_types[i] = nt
                levels[i] = int(info.get("current_level", levels[i]))

    _sync_device(agent.runtime.device)
    elapsed = time.perf_counter() - t0
    for env in envs:
        env.close()
    return total_pcs / max(elapsed, 1e-9), float(total_pcs)


def _record_result(
    name: str,
    runtime: RuntimeConfig,
    *,
    channels: int,
    num_blocks: int,
    num_envs: int,
    env_backend: str,
    rollout_pieces: int,
    minibatch_size: int,
    bfs_ms_per_pc: float,
    rollout_pcs_per_s: float,
    update_ms_per_upd: float,
    total_pcs_per_s: float,
    eval_2ply_ms_per_pc: float = 0.0,
) -> BenchResult:
    res = BenchResult(
        name=name,
        device=str(runtime.device),
        gpu_name=_gpu_name(runtime.device),
        cpus=os.cpu_count() or 1,
        channels=channels,
        num_blocks=num_blocks,
        num_envs=num_envs,
        env_backend=env_backend,
        rollout_pieces=rollout_pieces,
        minibatch_size=minibatch_size,
        amp=runtime.amp,
        tf32=runtime.tf32,
        fused_adam=runtime.fused_adam,
        channels_last=runtime.channels_last,
        compile_mode=runtime.compile_mode,
        bfs_ms_per_pc=round(bfs_ms_per_pc, 4),
        rollout_pcs_per_s=round(rollout_pcs_per_s, 2),
        update_ms_per_upd=round(update_ms_per_upd, 2),
        total_pcs_per_s=round(total_pcs_per_s, 2),
        eval_2ply_ms_per_pc=round(eval_2ply_ms_per_pc, 3),
        gpu_mem_mb=round(_gpu_peak_mb(runtime.device), 2),
        rss_mb=round(_rss_mb(), 2),
    )
    cl = "Y" if res.channels_last else "N"
    print(
        f"[bench] {res.name:<34} N={res.num_envs:<2} {res.env_backend:<11} "
        f"mb={res.minibatch_size:<3} amp={res.amp:<4} cl={cl} "
        f"compile={res.compile_mode:<10} bfs={res.bfs_ms_per_pc:.3f}ms "
        f"roll={res.rollout_pcs_per_s:.1f}/s upd={res.update_ms_per_upd:.1f}ms "
        f"tot={res.total_pcs_per_s:.1f}/s gpu={res.gpu_mem_mb:.1f}MB",
        flush=True,
    )
    if _ACTIVE_OUTPUT_PATH is not None:
        with _ACTIVE_OUTPUT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(res)) + "\n")
    return res


def run_phase0(args: argparse.Namespace) -> list[BenchResult]:
    """Single-env fp32 baseline (N=1, rollout=1024, mb=32)."""
    rollout_pieces = 1024
    mb = 32
    runtime = resolve_runtime_config(args.device)
    _reset_gpu_peak(runtime.device)
    agent = _make_agent(
        args,
        runtime,
        channels=args.channels,
        num_blocks=args.num_blocks,
        minibatch_size=mb,
    )
    env = _make_env(args)
    seed = 1000

    for _ in range(args.warmup_updates):
        steps, last_v, _, _, seed = _collect_single_rollout(
            env, agent, rollout_pieces, seed
        )
        agent.update(steps, last_value=last_v)
        _sync_device(runtime.device)

    total_pcs = 0
    total_rollout_s = 0.0
    total_bfs_ms = 0.0
    total_update_s = 0.0
    for _ in range(args.measure_updates):
        steps, last_v, r_s, bfs_ms, seed = _collect_single_rollout(
            env, agent, rollout_pieces, seed
        )
        _sync_device(runtime.device)
        t_u = time.perf_counter()
        agent.update(steps, last_value=last_v)
        _sync_device(runtime.device)
        u_s = time.perf_counter() - t_u
        total_pcs += len(steps)
        total_rollout_s += r_s
        total_bfs_ms += bfs_ms
        total_update_s += u_s

    eval_2ply_ms = _bench_2ply_eval(env, agent, args.two_ply_pieces, seed=90_000)
    env.close()

    bfs_ms_per_pc = total_bfs_ms / max(total_pcs, 1)
    rollout_pcs_per_s = total_pcs / max(total_rollout_s, 1e-9)
    update_ms_per_upd = (total_update_s * 1000.0) / max(args.measure_updates, 1)
    total_pcs_per_s = total_pcs / max(total_rollout_s + total_update_s, 1e-9)
    return [
        _record_result(
            "phase0_baseline_n1",
            runtime,
            channels=args.channels,
            num_blocks=args.num_blocks,
            num_envs=1,
            env_backend="inproc",
            rollout_pieces=rollout_pieces,
            minibatch_size=mb,
            bfs_ms_per_pc=bfs_ms_per_pc,
            rollout_pcs_per_s=rollout_pcs_per_s,
            update_ms_per_upd=update_ms_per_upd,
            total_pcs_per_s=total_pcs_per_s,
            eval_2ply_ms_per_pc=eval_2ply_ms,
        )
    ]


def run_phase1(args: argparse.Namespace) -> list[BenchResult]:
    """Update() runtime-flag matrix on a fixed rollout (rollout=2048)."""
    rollout_pieces = 2048
    base_rt = resolve_runtime_config(args.device)
    data_agent = _make_agent(
        args,
        base_rt,
        channels=args.channels,
        num_blocks=args.num_blocks,
        minibatch_size=64,
    )
    env = _make_env(args)
    fixed_steps, fixed_last_v, fixed_r_s, fixed_bfs_ms, _ = _collect_single_rollout(
        env, data_agent, rollout_pieces, seed_counter=2000
    )
    env.close()
    del data_agent

    bfs_ms_per_pc = fixed_bfs_ms / max(len(fixed_steps), 1)
    rollout_pcs_per_s = len(fixed_steps) / max(fixed_r_s, 1e-9)

    full_matrix: list[tuple[str, dict[str, Any]]] = [
        (
            "fp32",
            {
                "amp": "none",
                "tf32": False,
                "fused_adam": False,
                "channels_last": False,
                "compile_mode": "none",
            },
        ),
        (
            "fused_adam",
            {
                "amp": "none",
                "tf32": False,
                "fused_adam": True,
                "channels_last": False,
                "compile_mode": "none",
            },
        ),
        (
            "tf32",
            {
                "amp": "none",
                "tf32": True,
                "fused_adam": True,
                "channels_last": False,
                "compile_mode": "none",
            },
        ),
        (
            "bf16",
            {
                "amp": "bf16",
                "tf32": True,
                "fused_adam": True,
                "channels_last": False,
                "compile_mode": "none",
            },
        ),
        (
            "channels_last",
            {
                "amp": "bf16",
                "tf32": True,
                "fused_adam": True,
                "channels_last": True,
                "compile_mode": "none",
            },
        ),
        (
            "compile_default",
            {
                "amp": "bf16",
                "tf32": True,
                "fused_adam": True,
                "channels_last": True,
                "compile_mode": "default",
            },
        ),
        (
            "compile_max_autotune",
            {
                "amp": "bf16",
                "tf32": True,
                "fused_adam": True,
                "channels_last": True,
                "compile_mode": "max-autotune-no-cudagraphs",
            },
        ),
    ]
    compact_matrix: list[tuple[str, dict[str, Any]]] = [
        (
            "fp32",
            {
                "amp": "none",
                "tf32": False,
                "fused_adam": False,
                "channels_last": False,
                "compile_mode": "none",
            },
        ),
        (
            "tf32_fused",
            {
                "amp": "none",
                "tf32": True,
                "fused_adam": True,
                "channels_last": False,
                "compile_mode": "none",
            },
        ),
        (
            "bf16",
            {
                "amp": "bf16",
                "tf32": True,
                "fused_adam": True,
                "channels_last": False,
                "compile_mode": "none",
            },
        ),
        (
            "bf16_channels_last",
            {
                "amp": "bf16",
                "tf32": True,
                "fused_adam": True,
                "channels_last": True,
                "compile_mode": "none",
            },
        ),
        (
            "compile_default",
            {
                "amp": "bf16",
                "tf32": True,
                "fused_adam": True,
                "channels_last": True,
                "compile_mode": "default",
            },
        ),
    ]

    results: list[BenchResult] = []
    specs: list[tuple[int, int, int, list[tuple[str, dict[str, Any]]]]] = [
        (args.channels, args.num_blocks, mb, full_matrix) for mb in (32, 64, 128)
    ]
    specs.append((128, 6, 64, compact_matrix))

    for ch, nb, mb, matrix in specs:
        seen_effective: set[tuple[Any, ...]] = set()
        for label, kw in matrix:
            rt = resolve_runtime_config(args.device, **kw)
            eff_key = (
                str(rt.device),
                rt.amp,
                rt.tf32,
                rt.fused_adam,
                rt.channels_last,
                rt.compile_mode,
            )
            if rt.device.type != "cuda" and eff_key in seen_effective:
                continue
            seen_effective.add(eff_key)

            _reset_gpu_peak(rt.device)
            agent = _make_agent(args, rt, channels=ch, num_blocks=nb, minibatch_size=mb)
            for _ in range(args.warmup_updates):
                agent.update(fixed_steps, last_value=fixed_last_v)
                _sync_device(rt.device)

            t0 = time.perf_counter()
            for _ in range(args.measure_updates):
                agent.update(fixed_steps, last_value=fixed_last_v)
                _sync_device(rt.device)
            upd_s = (time.perf_counter() - t0) / max(args.measure_updates, 1)
            total_s = fixed_r_s + upd_s
            results.append(
                _record_result(
                    f"phase1_c{ch}b{nb}_mb{mb}_{label}",
                    rt,
                    channels=ch,
                    num_blocks=nb,
                    num_envs=1,
                    env_backend="fixed",
                    rollout_pieces=rollout_pieces,
                    minibatch_size=mb,
                    bfs_ms_per_pc=bfs_ms_per_pc,
                    rollout_pcs_per_s=rollout_pcs_per_s,
                    update_ms_per_upd=upd_s * 1000.0,
                    total_pcs_per_s=len(fixed_steps) / max(total_s, 1e-9),
                )
            )
            del agent
            if rt.device.type == "cuda":
                torch.cuda.empty_cache()

    return results


def run_phase2(args: argparse.Namespace) -> list[BenchResult]:
    """Multi-env rollout scaling (N in {1,4,8,16,32}) across inproc and mp backends."""
    rollout_pieces = 2048
    mb = 64
    runtime = resolve_runtime_config(
        args.device, fast_cuda=True, compile_mode=args.phase2_compile
    )
    results: list[BenchResult] = []
    seed = 10_000

    for backend in ("inproc", "mp"):
        for n_envs in (1, 4, 8, 16, 32):
            _reset_gpu_peak(runtime.device)
            agent = _make_agent(
                args,
                runtime,
                channels=args.channels,
                num_blocks=args.num_blocks,
                minibatch_size=mb,
            )
            vec_env: _InProcVecEnv | _MpVecEnv = (
                _InProcVecEnv(n_envs, args)
                if backend == "inproc"
                else _MpVecEnv(n_envs, args)
            )
            try:
                for _ in range(args.warmup_updates):
                    trajs, last_vs, _, _, seed = _collect_vec_rollout(
                        vec_env, agent, rollout_pieces, seed
                    )
                    agent.update(trajs, last_value=last_vs)
                    _sync_device(runtime.device)

                total_pcs = 0
                total_rollout_s = 0.0
                total_bfs_ms = 0.0
                total_update_s = 0.0
                for _ in range(args.measure_updates):
                    trajs, last_vs, r_s, bfs_ms, seed = _collect_vec_rollout(
                        vec_env, agent, rollout_pieces, seed
                    )
                    _sync_device(runtime.device)
                    t_u = time.perf_counter()
                    agent.update(trajs, last_value=last_vs)
                    _sync_device(runtime.device)
                    u_s = time.perf_counter() - t_u
                    total_pcs += sum(len(t) for t in trajs)
                    total_rollout_s += r_s
                    total_bfs_ms += bfs_ms
                    total_update_s += u_s

                results.append(
                    _record_result(
                        f"phase2_{backend}_n{n_envs}",
                        runtime,
                        channels=args.channels,
                        num_blocks=args.num_blocks,
                        num_envs=n_envs,
                        env_backend=backend,
                        rollout_pieces=rollout_pieces,
                        minibatch_size=mb,
                        bfs_ms_per_pc=total_bfs_ms / max(total_pcs, 1),
                        rollout_pcs_per_s=total_pcs / max(total_rollout_s, 1e-9),
                        update_ms_per_upd=(total_update_s * 1000.0)
                        / max(args.measure_updates, 1),
                        total_pcs_per_s=total_pcs
                        / max(total_rollout_s + total_update_s, 1e-9),
                    )
                )
            finally:
                vec_env.close()
                del agent
                if runtime.device.type == "cuda":
                    torch.cuda.empty_cache()

    # Batched 1-ply evaluation (15 episodes in parallel).
    eval_agent = _make_agent(
        args,
        runtime,
        channels=args.channels,
        num_blocks=args.num_blocks,
        minibatch_size=mb,
    )
    eval_pcs_per_s, eval_total_pcs = _bench_batched_1ply_eval(
        args, eval_agent, n_episodes=15
    )
    results.append(
        _record_result(
            "phase2_eval1ply_batch15",
            runtime,
            channels=args.channels,
            num_blocks=args.num_blocks,
            num_envs=15,
            env_backend="inproc_eval",
            rollout_pieces=int(eval_total_pcs),
            minibatch_size=0,
            bfs_ms_per_pc=0.0,
            rollout_pcs_per_s=eval_pcs_per_s,
            update_ms_per_upd=0.0,
            total_pcs_per_s=eval_pcs_per_s,
        )
    )
    return results


def _print_table(results: list[BenchResult]) -> None:
    if not results:
        return
    header = (
        f"{'name':<36} {'N':>3} {'backend':<11} {'mb':>3} {'amp':<4} {'cl':<2} "
        f"{'compile':<10} {'bfs_ms':>7} {'roll/s':>8} {'upd_ms':>8} {'tot/s':>8} "
        f"{'2ply_ms':>7} {'gpuMB':>7} {'rssMB':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        cl = "Y" if r.channels_last else "N"
        comp = r.compile_mode[:10]
        print(
            f"{r.name:<36} {r.num_envs:>3} {r.env_backend:<11} {r.minibatch_size:>3} "
            f"{r.amp:<4} {cl:<2} {comp:<10} {r.bfs_ms_per_pc:>7.3f} "
            f"{r.rollout_pcs_per_s:>8.1f} {r.update_ms_per_upd:>8.1f} "
            f"{r.total_pcs_per_s:>8.1f} {r.eval_2ply_ms_per_pc:>7.2f} "
            f"{r.gpu_mem_mb:>7.1f} {r.rss_mb:>7.1f}"
        )


def _write_jsonl(path: Path, results: list[BenchResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")


def parse_args() -> argparse.Namespace:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(
        description="Micro-benchmark AfterstatePPOAgent + SimTetrisPlacementEnv (Fases 0-2)."
    )
    parser.add_argument(
        "--suite",
        choices=("phase0", "phase1", "phase2", "all"),
        default="all",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--level", type=int, default=18)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument(
        "--critic-mode",
        choices=("smooth_l1", "hl_gauss"),
        default="hl_gauss",
    )
    parser.add_argument("--reward-mode", type=str, default="nes_score")
    parser.add_argument("--no-level-features", action="store_true")
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--measure-updates", type=int, default=3)
    parser.add_argument("--two-ply-pieces", type=int, default=32)
    parser.add_argument(
        "--phase2-compile",
        choices=("none", "default", "max-autotune-no-cudagraphs"),
        default="none",
        help="Optional torch.compile mode for phase2 scaling sweep.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=f"runs/bench-{stamp}.jsonl",
    )
    return parser.parse_args()


def main() -> None:
    global _ACTIVE_OUTPUT_PATH
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("", encoding="utf-8")
    _ACTIVE_OUTPUT_PATH = out_path

    results: list[BenchResult] = []
    if args.suite in ("phase0", "all"):
        print("[bench] === Starting phase0 ===", flush=True)
        results.extend(run_phase0(args))
    if args.suite in ("phase1", "all"):
        print("[bench] === Starting phase1 ===", flush=True)
        results.extend(run_phase1(args))
    if args.suite in ("phase2", "all"):
        print("[bench] === Starting phase2 ===", flush=True)
        results.extend(run_phase2(args))

    _write_jsonl(out_path, results)
    _print_table(results)
    print(f"\nSaved {len(results)} benchmark rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
