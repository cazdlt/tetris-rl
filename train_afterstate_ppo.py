"""CLI trainer for on-policy AfterstatePPOAgent on TetrisPlacementEnv / SimTetrisPlacementEnv."""

import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from rl.agents.afterstate_ppo_agent import AfterstatePPOAgent, RolloutStep
from rl.environments.placements import (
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
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--test-episodes", type=int, default=15)
    parser.add_argument(
        "--reward-mode",
        type=str,
        default="nes",
        choices=["quadratic", "nes"],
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
    parser.add_argument("--sim", action="store_true")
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


def _board_holes(b: np.ndarray) -> int:
    holes = 0
    for c in range(10):
        col = b[:, c]
        nz = np.flatnonzero(col)
        if len(nz) > 0:
            holes += int((col[int(nz[0]) :] == 0).sum())
    return holes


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


def eval_episodes(
    env: SimTetrisPlacementEnv | TetrisPlacementEnv,
    agent: AfterstatePPOAgent,
    *,
    n_episodes: int,
    seed_start: int,
    two_ply: bool = False,
    top_k: int = 16,
    max_moves_per_drop: int = 16,
) -> tuple[list[EpisodeResults], dict[str, float], Counter]:
    eps: list[EpisodeResults] = []
    clear_counts: Counter = Counter()
    mid_holes: list[int] = []
    first_hole_pcs: list[int] = []

    for i in range(n_episodes):
        _, next_type, placements = env.reset(seed=seed_start + i)
        t0 = time.perf_counter()
        total_reward = 0.0
        last_reward = 0.0
        pieces = 0
        last_info: dict = {}
        ep_holes: list[int] = []
        fh: int | None = None
        cur_max_moves = max_moves_per_drop
        while placements:
            if two_ply:
                chosen_p = agent.select_placement_2ply(
                    placements,
                    next_type,
                    max_moves_per_drop=cur_max_moves,
                    top_k=top_k,
                    game_over_penalty=env.game_over_penalty,
                )
            else:
                chosen_p, _, _, _, _ = agent.select_placement(
                    placements, next_type, greedy=True
                )
            if chosen_p.lines_cleared > 0:
                clear_counts[chosen_p.lines_cleared] += 1
            board, next_type, placements, reward, term, trunc, info = env.step(chosen_p)
            cur_max_moves = int(info.get("max_moves_per_drop", cur_max_moves))
            total_reward += reward
            last_reward = reward
            pieces += 1
            last_info = info
            h = _board_holes(board)
            ep_holes.append(h)
            if fh is None and h > 0:
                fh = pieces
            if term or trunc:
                break
        if fh is not None:
            first_hole_pcs.append(fh)
        mid_holes.extend(ep_holes[:-5] if len(ep_holes) > 5 else ep_holes)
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

    avg_lines = sum(r.lines or 0 for r in eps) / len(eps)
    avg_pcs = sum(r.length for r in eps) / len(eps)
    avg_ret = sum(r.total_reward for r in eps) / len(eps)
    max_lines = max(r.lines or 0 for r in eps)
    diag = {
        "avg_lines": avg_lines,
        "max_lines": float(max_lines),
        "avg_pcs": avg_pcs,
        "avg_ret": avg_ret,
        "mid_holes": float(np.mean(mid_holes)) if mid_holes else 0.0,
        "first_hole_pc": float(np.mean(first_hole_pcs)) if first_hole_pcs else 0.0,
    }
    return eps, diag, clear_counts


def _format_eval(label: str, diag: dict[str, float], clears: Counter) -> str:
    c_str = f"1L={clears[1]} 2L={clears[2]} 3L={clears[3]} 4L={clears[4]}"
    return (
        f"{label}: ret={diag['avg_ret']:+.2f}, pcs={diag['avg_pcs']:.1f}, "
        f"lines={diag['avg_lines']:.2f} (max={int(diag['max_lines'])}), "
        f"holes={diag['mid_holes']:.1f} (1st@{diag['first_hole_pc']:.1f}), {c_str}"
    )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    import torch

    torch.manual_seed(args.seed)

    mode_tag = "sim-" if args.sim else ""
    exp_name = (
        args.name
        or f"Tetris-AfterstatePPO-resnet-{args.reward_mode}-{mode_tag}lvl{args.level}"
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    best_ckpt = f"runs/{exp_name}-{run_id}-best.pt"
    final_ckpt = f"runs/{exp_name}-{run_id}-final.pt"

    env_cls = SimTetrisPlacementEnv if args.sim else TetrisPlacementEnv
    train_env = env_cls(
        level=args.level,
        line_weight=args.line_weight,
        reward_mode=args.reward_mode,
        survival_bonus=args.survival_bonus,
        game_over_penalty=args.game_over_penalty,
        max_pieces=args.max_pieces,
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
        line_weight=args.line_weight,
        reward_mode=args.reward_mode,
        survival_bonus=args.survival_bonus,
        device=args.device,
    )
    resumed_meta: dict = {}
    if args.resume is not None:
        resumed_meta = agent.load(args.resume, load_optimizer=True)
    n_params = sum(p.numel() for p in agent.net.parameters())
    total_updates = math.ceil(args.total_pieces / args.rollout_pieces)

    resume_line = (
        f"  Resume     : {args.resume} (prev_updates={agent.num_updates}, prev_pieces={resumed_meta.get('total_pieces', 0)})\n"
        if args.resume is not None
        else ""
    )
    print(
        f"=== Run Summary ===\n"
        f"  Experiment : {exp_name}\n"
        f"  Train Env  : {'SimTetrisPlacementEnv (1:1 NumPy)' if args.sim else 'TetrisPlacementEnv (real NES)'}\n"
        f"  Level      : {args.level}\n"
        f"  Reward     : mode={args.reward_mode}, line_weight={args.line_weight}, survival={args.survival_bonus}, game_over=-{args.game_over_penalty}\n"
        f"  Budget     : {args.total_pieces:,} pcs ({total_updates} updates x {args.rollout_pieces} pcs)\n"
        f"  Agent      : AfterstatePPOAgent (c={args.channels}, b={args.num_blocks}, critic={args.critic_mode}, params={n_params:,}, device={agent.device})\n"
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

    _, next_type, placements = train_env.reset(seed=args.seed + ep_idx)
    ep_t0 = time.perf_counter()
    ep_ret = 0.0
    ep_last_r = 0.0
    ep_len = 0
    t_train_start = time.perf_counter()
    run_pieces = 0
    warmup_updates = int(total_updates * args.lr_warmup_frac)

    try:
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

            rollout: list[RolloutStep] = []
            while len(rollout) < args.rollout_pieces:
                cand_boards = np.stack([p.board for p in placements], axis=0)
                chosen_p, act_idx, log_prob, val_before, val_after = (
                    agent.select_placement(placements, next_type, greedy=False)
                )
                _, next_next_type, next_placements, reward, term, trunc, info = (
                    train_env.step(chosen_p)
                )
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
                    _, next_type, placements = train_env.reset(seed=args.seed + ep_idx)
                    ep_t0 = time.perf_counter()
                    ep_ret = 0.0
                    ep_last_r = 0.0
                    ep_len = 0
                else:
                    next_type = next_next_type
                    placements = next_placements

            stats = agent.update(rollout, last_value=rollout[-1].value_after)
            stats["lr"] = cur_lr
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
                    f"gn={stats['grad_norm']:.2f} ({run_pieces / wall:.1f} pcs/s)"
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
                "level": args.level,
                "reward_mode": args.reward_mode,
                "line_weight": args.line_weight,
                "survival_bonus": args.survival_bonus,
                "game_over_penalty": args.game_over_penalty,
                "lr": args.lr,
                "lr_end": args.lr_end,
                "critic_mode": args.critic_mode,
                "max_pieces": args.max_pieces,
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
            if args.two_ply_test:
                two_ply_eps, d2, c2 = eval_episodes(
                    test_env,
                    agent,
                    n_episodes=args.test_episodes,
                    seed_start=test_seed,
                    two_ply=True,
                    top_k=args.top_k,
                    max_moves_per_drop=max_moves,
                )
                print(
                    _format_eval(
                        f"Test 2-ply (k={args.top_k}) final.pt real NES", d2, c2
                    )
                )

            if Path(best_ckpt).exists():
                best_agent = AfterstatePPOAgent(
                    channels=args.channels,
                    num_blocks=args.num_blocks,
                    include_next_piece=not args.no_next_piece,
                    critic_mode=args.critic_mode,
                    hl_num_bins=args.hl_num_bins,
                    hl_v_min=args.hl_v_min,
                    hl_v_max=args.hl_v_max,
                    line_weight=args.line_weight,
                    reward_mode=args.reward_mode,
                    survival_bonus=args.survival_bonus,
                    device=args.device,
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
                        n_episodes=args.test_episodes,
                        seed_start=test_seed,
                        two_ply=True,
                        top_k=args.top_k,
                        max_moves_per_drop=max_moves,
                    )
                    print(
                        _format_eval(
                            f"Test 2-ply (k={args.top_k}) best.pt real NES", bd2, bc2
                        )
                    )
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
                },
            )
    finally:
        train_env.close()


if __name__ == "__main__":
    main()
