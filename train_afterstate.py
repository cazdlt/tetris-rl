"""Train and evaluate AfterstateAgent on placement-level NES Tetris (BFS with tucks)."""

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from rl.agents import AfterstateAgent
from rl.environments.placements import (
    BOARD_COLS,
    BOARD_ROWS,
    PlacementEnv,
    SimTetrisPlacementEnv,
    TetrisPlacementEnv,
    gravity_frames_for_level,
)
from rl.experiment import EpisodeResults


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate AfterstateAgent on placement-level NES Tetris."
    )
    parser.add_argument("--arch", type=str, default="resnet", choices=("resnet", "cnn"))
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--level", type=int, default=9)
    parser.add_argument("--episodes", type=int, default=1_500)
    parser.add_argument("--test-episodes", type=int, default=10)
    parser.add_argument("--max-pieces", type=int, default=500)
    parser.add_argument(
        "--reward-mode", type=str, default="nes", choices=("nes", "quadratic")
    )
    parser.add_argument("--line-weight", type=float, default=2.0)
    parser.add_argument("--survival-bonus", type=float, default=0.01)
    parser.add_argument("--game-over-penalty", type=float, default=5.0)
    parser.add_argument("--loss-beta", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument(
        "--lr-warmup-frac",
        type=float,
        default=0.05,
        help="Fraction of episodes for linear LR warmup before cosine decay.",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument(
        "--n-step",
        type=int,
        default=1,
        help="N-step TD return horizon (1 = standard TD(0)).",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--min-buffer-size", type=int, default=1_000)
    parser.add_argument("--target-update-freq", type=int, default=500)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--train-every", type=int, default=2)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=100,
        help="Run greedy periodic evaluation every N episodes to select best.pt (0 disables).",
    )
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.02)
    parser.add_argument("--eps-decay-frac", type=float, default=0.3)
    parser.add_argument("--no-next-piece", action="store_true")
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Train on SimTetrisPlacementEnv (1:1 NumPy NES physics) and evaluate on real NES.",
    )
    parser.add_argument(
        "--two-ply-test",
        action="store_true",
        help="Also run StackRabbit-style 2-ply lookahead evaluation on real NES.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=16,
        help="Pre-filter top-K 1-ply candidates for 2-ply lookahead evaluation.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to resume weights/optimizer from.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _save_jsonl(
    path: str | Path,
    experiment_name: str,
    phase: str,
    episodes: list[EpisodeResults],
    metadata: dict,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "type": "meta",
        "experiment": experiment_name,
        "phase": phase,
        "timestamp": datetime.now(UTC).isoformat(),
        "total_episodes": len(episodes),
        **metadata,
    }
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")
        for idx, ep in enumerate(episodes):
            f.write(
                json.dumps({"type": "episode", "episode": idx, **asdict(ep)}) + "\n"
            )
    return out


def run_episode(
    env: PlacementEnv,
    agent: AfterstateAgent,
    *,
    eps: float = 0.0,
    train: bool = False,
    seed: int | None = None,
    two_ply: bool = False,
    top_k: int = 16,
    max_moves_per_drop: int = 3,
) -> EpisodeResults:
    """Run one placement-level Tetris episode, optionally pushing afterstate TD transitions."""
    t0 = time.perf_counter()
    _, next_type, placements = env.reset(seed=seed)
    total_reward = 0.0
    last_reward = 0.0
    pieces = 0
    last_info: dict = {}

    prev_board: np.ndarray | None = None
    prev_next_type: int = 0
    zero_board = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=np.uint8)

    while placements:
        if two_ply and not train:
            chosen_p = agent.select_placement_2ply(
                placements,
                next_type,
                max_moves_per_drop=max_moves_per_drop,
                top_k=top_k,
                game_over_penalty=env.game_over_penalty,
            )
            greedy_p = chosen_p
            greedy_r = 0.0
        else:
            chosen_p, greedy_p, greedy_r = agent.select_placement(
                placements, next_type, exploration_factor=eps
            )
            if train and prev_board is not None:
                agent.push_and_train(
                    prev_board,
                    prev_next_type,
                    greedy_r,
                    greedy_p.board,
                    next_type,
                    done=False,
                )

        actual_board, next_next_type, next_placements, reward, term, trunc, info = (
            env.step(chosen_p)
        )
        total_reward += reward
        last_reward = reward
        pieces += 1
        last_info = info

        if term:
            if train:
                agent.push_and_train(
                    actual_board,
                    next_type,
                    reward,
                    zero_board,
                    0,
                    done=True,
                )
            break

        prev_board = actual_board
        prev_next_type = next_type
        next_type = next_next_type
        placements = next_placements

        if trunc:
            if train and agent.n_step > 1:
                agent.flush_nstep()
            break

    return EpisodeResults(
        last_reward=last_reward,
        total_reward=total_reward,
        length=pieces,
        elapsed_time=time.perf_counter() - t0,
        score=last_info.get("score", 0),
        lines=last_info.get("lines", 0),
    )


def _format_eval(label: str, eps: list[EpisodeResults]) -> str:
    avg_ret = sum(r.total_reward for r in eps) / len(eps)
    avg_pcs = sum(r.length for r in eps) / len(eps)
    avg_lines = sum(r.lines or 0 for r in eps) / len(eps)
    max_lines = max(r.lines or 0 for r in eps)
    return (
        f"[{label} ({len(eps)} eps)] "
        f"ret={avg_ret:+.2f} pcs={avg_pcs:.1f} lines={avg_lines:.2f} (max={max_lines})"
    )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sim_suffix = "-sim" if args.sim else ""
    exp_name = (
        f"Tetris-Afterstate-{args.arch}-{args.reward_mode}{sim_suffix}-lvl{args.level}"
    )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    best_ckpt = f"runs/{exp_name}-{run_id}-best.pt"
    final_ckpt = f"runs/{exp_name}-{run_id}-final.pt"
    max_moves = max(1, gravity_frames_for_level(args.level) // 2)

    train_env: PlacementEnv
    if args.sim:
        train_env = SimTetrisPlacementEnv(
            level=args.level,
            line_weight=args.line_weight,
            reward_mode=args.reward_mode,
            survival_bonus=args.survival_bonus,
            game_over_penalty=args.game_over_penalty,
            max_pieces=args.max_pieces,
        )
    else:
        train_env = TetrisPlacementEnv(
            level=args.level,
            line_weight=args.line_weight,
            reward_mode=args.reward_mode,
            survival_bonus=args.survival_bonus,
            game_over_penalty=args.game_over_penalty,
            max_pieces=args.max_pieces,
        )
    agent = AfterstateAgent(
        arch=args.arch,
        channels=args.channels,
        num_blocks=args.num_blocks,
        learning_rate=args.lr,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        min_buffer_size=args.min_buffer_size,
        target_update_freq=args.target_update_freq,
        tau=args.tau,
        train_every=args.train_every,
        include_next_piece=not args.no_next_piece,
        line_weight=args.line_weight,
        reward_mode=args.reward_mode,
        survival_bonus=args.survival_bonus,
        loss_beta=args.loss_beta,
        n_step=args.n_step,
        device=args.device,
    )
    if args.resume is not None:
        agent.load(args.resume, load_optimizer=True)

    n_params = sum(p.numel() for p in agent.online_net.parameters())
    print(
        f"=== Run Summary ===\n"
        f"  Experiment : {exp_name}\n"
        f"  Train Env  : {'SimTetrisPlacementEnv (1:1 NumPy)' if args.sim else 'TetrisPlacementEnv (real NES)'}\n"
        f"  Test Env   : TetrisPlacementEnv (real NES)\n"
        f"  Level      : {args.level}\n"
        f"  Reward     : mode={args.reward_mode}, line_weight={args.line_weight}, survival={args.survival_bonus}, game_over=-{args.game_over_penalty}\n"
        f"  Episodes   : train={args.episodes}, test={args.test_episodes}, max_pieces={args.max_pieces}\n"
        f"  Exploration: linear {args.eps_start:.2f} -> {args.eps_end:.2f} over {args.eps_decay_frac:.0%}\n"
        f"  Agent      : AfterstateAgent (arch={agent.arch}, params={n_params:,}, next_piece={agent.include_next_piece}, device={agent.device})\n"
        f"  Replay/Opt : lr={args.lr}->{args.lr_end}, tau={args.tau}, batch={args.batch_size}, buffer={args.buffer_size}, train_every={args.train_every}\n"
        f"  Checkpoints: best={best_ckpt}\n"
        f"  Seed       : {args.seed}\n"
        f"==================="
    )

    episodes: list[EpisodeResults] = []
    best_metric: tuple[float, float] | None = None
    decay_eps = max(1, int(args.episodes * args.eps_decay_frac))
    log_every = max(1, args.episodes // 10)
    eval_seed = args.seed + 5000
    total_lines = 0
    total_pieces = 0
    t_train_start = time.perf_counter()

    try:
        warmup_eps = int(args.episodes * args.lr_warmup_frac)
        for ep in range(args.episodes):
            # Linear warmup followed by cosine LR decay across training episodes.
            if warmup_eps > 0 and ep < warmup_eps:
                cur_lr = args.lr * (ep + 1) / warmup_eps
            else:
                decay_total = max(1, args.episodes - warmup_eps - 1)
                decay_pos = min(1.0, (ep - warmup_eps) / decay_total)
                cosine = 0.5 * (1.0 + math.cos(math.pi * decay_pos))
                cur_lr = args.lr_end + (args.lr - args.lr_end) * cosine
            agent.optimizer.param_groups[0]["lr"] = cur_lr

            progress = min(1.0, ep / decay_eps)
            eps = args.eps_start + (args.eps_end - args.eps_start) * progress
            ep_seed = args.seed + ep
            res = run_episode(train_env, agent, eps=eps, train=True, seed=ep_seed)
            episodes.append(res)
            total_lines += res.lines or 0
            total_pieces += res.length

            if args.eval_every <= 0:
                metric = (float(res.lines or 0), res.total_reward)
                if best_metric is None or metric > best_metric:
                    best_metric = metric
                    agent.save(
                        best_ckpt,
                        metadata={
                            "episode": ep,
                            "lines": res.lines,
                            "score": res.score,
                            "total_reward": res.total_reward,
                            "pieces": res.length,
                        },
                        include_optimizer=False,
                    )

            if ep % log_every == 0 or ep == args.episodes - 1:
                recent = episodes[-log_every:]
                avg_ret = sum(r.total_reward for r in recent) / len(recent)
                avg_len = sum(r.length for r in recent) / len(recent)
                avg_lines = sum(r.lines or 0 for r in recent) / len(recent)
                wall = max(1e-6, time.perf_counter() - t_train_start)
                loss_str = (
                    f"{agent.last_loss:.4f}" if agent.last_loss is not None else "n/a"
                )
                q_str = (
                    f"{agent.last_mean_q:.2f}/{agent.last_max_q:.2f}"
                    if agent.last_mean_q is not None and agent.last_max_q is not None
                    else "n/a"
                )
                gn_str = (
                    f"{agent.last_grad_norm:.2f}"
                    if agent.last_grad_norm is not None
                    else "n/a"
                )
                print(
                    f"[ep {ep + 1:>4}/{args.episodes}] "
                    f"eps={eps:.2f} lr={cur_lr:.1e} "
                    f"ret={res.total_reward:>6.2f} (avg={avg_ret:>6.2f}) "
                    f"pcs={avg_len:>5.1f} "
                    f"lines={res.lines} (avg={avg_lines:.2f}, tot={total_lines}) "
                    f"loss={loss_str} q={q_str} gn={gn_str} "
                    f"wall={wall:.0f}s ({total_pieces / wall:.1f} pcs/s)"
                )

            if args.eval_every > 0 and (
                (ep + 1) % args.eval_every == 0 or ep == args.episodes - 1
            ):
                eval_eps = [
                    run_episode(
                        train_env,
                        agent,
                        eps=0.0,
                        train=False,
                        seed=eval_seed + i,
                    )
                    for i in range(args.eval_episodes)
                ]
                avg_eval_lines = sum(r.lines or 0 for r in eval_eps) / len(eval_eps)
                avg_eval_ret = sum(r.total_reward for r in eval_eps) / len(eval_eps)
                print(f"  {_format_eval(f'Eval ep {ep + 1}', eval_eps)}")
                metric = (avg_eval_lines, avg_eval_ret)
                if best_metric is None or metric > best_metric:
                    best_metric = metric
                    agent.save(
                        best_ckpt,
                        metadata={
                            "episode": ep,
                            "avg_lines": avg_eval_lines,
                            "avg_reward": avg_eval_ret,
                            "eval_episodes": args.eval_episodes,
                            "eval_seed": eval_seed,
                        },
                        include_optimizer=False,
                    )

        train_duration_s = time.perf_counter() - t_train_start
        agent.save(
            final_ckpt,
            metadata={
                "episodes": args.episodes,
                "num_updates": agent.num_updates,
                "mean_loss": agent.mean_loss,
                "best_metric": best_metric,
            },
        )

        train_log = _save_jsonl(
            f"runs/{exp_name}-{run_id}-train.jsonl",
            exp_name,
            "train",
            episodes,
            metadata={
                "algo": "afterstate_td",
                "arch": agent.arch,
                "n_params": n_params,
                "sim_train": args.sim,
                "level": args.level,
                "reward_mode": args.reward_mode,
                "line_weight": args.line_weight,
                "survival_bonus": args.survival_bonus,
                "game_over_penalty": args.game_over_penalty,
                "max_pieces": args.max_pieces,
                "lr": args.lr,
                "lr_end": args.lr_end,
                "tau": args.tau,
                "gamma": args.gamma,
                "batch_size": args.batch_size,
                "train_every": args.train_every,
                "buffer_size": len(agent.replay_buffer),
                "num_updates": agent.num_updates,
                "mean_loss": agent.mean_loss,
                "total_lines": total_lines,
                "total_pieces": total_pieces,
                "train_duration_s": round(train_duration_s, 2),
                "device": str(agent.device),
                "seed": args.seed,
                "best_checkpoint": best_ckpt,
                "final_checkpoint": final_ckpt,
                "best_metric": best_metric,
            },
        )
        print(
            f"Train done in {train_duration_s:.1f}s ({train_duration_s / 60:.2f}m) | "
            f"total_lines={total_lines}, total_pieces={total_pieces}, "
            f"updates={agent.num_updates}, log={train_log}"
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
            test_eps = [
                run_episode(test_env, agent, eps=0.0, train=False, seed=test_seed + i)
                for i in range(args.test_episodes)
            ]
            print(_format_eval("Test 1-ply final.pt real NES", test_eps))

            two_ply_eps: list[EpisodeResults] = []
            if args.two_ply_test:
                two_ply_eps = [
                    run_episode(
                        test_env,
                        agent,
                        eps=0.0,
                        train=False,
                        seed=test_seed + i,
                        two_ply=True,
                        top_k=args.top_k,
                        max_moves_per_drop=max_moves,
                    )
                    for i in range(args.test_episodes)
                ]
                print(
                    _format_eval(
                        f"Test 2-ply (k={args.top_k}) final.pt real NES", two_ply_eps
                    )
                )

            if Path(best_ckpt).exists():
                best_agent = AfterstateAgent(
                    arch=args.arch,
                    channels=args.channels,
                    num_blocks=args.num_blocks,
                    include_next_piece=not args.no_next_piece,
                    line_weight=args.line_weight,
                    reward_mode=args.reward_mode,
                    survival_bonus=args.survival_bonus,
                    loss_beta=args.loss_beta,
                    n_step=args.n_step,
                    device=args.device,
                )
                best_agent.load(best_ckpt, load_optimizer=False)
                best_test_eps = [
                    run_episode(
                        test_env, best_agent, eps=0.0, train=False, seed=test_seed + i
                    )
                    for i in range(args.test_episodes)
                ]
                print(_format_eval("Test 1-ply best.pt real NES", best_test_eps))
                if args.two_ply_test:
                    best_2ply_eps = [
                        run_episode(
                            test_env,
                            best_agent,
                            eps=0.0,
                            train=False,
                            seed=test_seed + i,
                            two_ply=True,
                            top_k=args.top_k,
                            max_moves_per_drop=max_moves,
                        )
                        for i in range(args.test_episodes)
                    ]
                    print(
                        _format_eval(
                            f"Test 2-ply (k={args.top_k}) best.pt real NES",
                            best_2ply_eps,
                        )
                    )
        finally:
            if args.sim:
                test_env.close()
        test_duration_s = time.perf_counter() - t_test_start
        test_log = _save_jsonl(
            f"runs/{exp_name}-{run_id}-test.jsonl",
            exp_name,
            "test",
            test_eps,
            metadata={
                "algo": "afterstate_td",
                "arch": agent.arch,
                "sim_train": args.sim,
                "eval_env": "real_nes",
                "eval_ply": 1,
                "level": args.level,
                "seed": test_seed,
                "max_pieces": args.max_pieces,
                "device": str(agent.device),
                "test_duration_s": round(test_duration_s, 2),
            },
        )
        if two_ply_eps:
            _save_jsonl(
                f"runs/{exp_name}-{run_id}-test-2ply.jsonl",
                exp_name,
                "test_2ply",
                two_ply_eps,
                metadata={
                    "algo": "afterstate_td",
                    "arch": agent.arch,
                    "sim_train": args.sim,
                    "eval_env": "real_nes",
                    "eval_ply": 2,
                    "level": args.level,
                    "seed": test_seed,
                    "max_pieces": args.max_pieces,
                    "device": str(agent.device),
                },
            )
        print(f"Test duration: {test_duration_s:.1f}s | log={test_log}")
    finally:
        train_env.close()


if __name__ == "__main__":
    main()
