"""Train and evaluate AfterstateAgent on placement-level NES Tetris (BFS with tucks)."""

import argparse
import json
import random
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from rl.agents import AfterstateAgent
from rl.environments.placements import BOARD_COLS, BOARD_ROWS, TetrisPlacementEnv
from rl.experiment import EpisodeResults


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate AfterstateAgent on placement-level NES Tetris."
    )
    parser.add_argument("--level", type=int, default=9)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--test-episodes", type=int, default=5)
    parser.add_argument("--max-pieces", type=int, default=500)
    parser.add_argument("--line-weight", type=float, default=1.0)
    parser.add_argument("--survival-bonus", type=float, default=0.1)
    parser.add_argument("--game-over-penalty", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--min-buffer-size", type=int, default=500)
    parser.add_argument("--target-update-freq", type=int, default=500)
    parser.add_argument("--train-every", type=int, default=1)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.02)
    parser.add_argument("--eps-decay-frac", type=float, default=0.5)
    parser.add_argument("--no-next-piece", action="store_true")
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
    env: TetrisPlacementEnv,
    agent: AfterstateAgent,
    *,
    eps: float = 0.0,
    train: bool = False,
    seed: int | None = None,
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
        chosen_p, greedy_p, greedy_r = agent.select_placement(
            placements, next_type, exploration_factor=eps
        )
        # Off-policy Bellman backup for the previous afterstate using the greedy next placement.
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
            # Terminal transition: record game-over reward against the chosen afterstate's predecessor
            # (or against the chosen afterstate if the next piece topped out at spawn).
            if train:
                agent.push_and_train(
                    actual_board,
                    next_type,
                    -env.game_over_penalty,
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
            break

    return EpisodeResults(
        last_reward=last_reward,
        total_reward=total_reward,
        length=pieces,
        elapsed_time=time.perf_counter() - t0,
        score=last_info.get("score", 0),
        lines=last_info.get("lines", 0),
    )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    exp_name = f"Tetris-Afterstate-CNN-lvl{args.level}"
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    best_ckpt = f"runs/{exp_name}-{run_id}-best.pt"
    final_ckpt = f"runs/{exp_name}-{run_id}-final.pt"

    env = TetrisPlacementEnv(
        level=args.level,
        line_weight=args.line_weight,
        survival_bonus=args.survival_bonus,
        game_over_penalty=args.game_over_penalty,
        max_pieces=args.max_pieces,
    )
    agent = AfterstateAgent(
        learning_rate=args.lr,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        min_buffer_size=args.min_buffer_size,
        target_update_freq=args.target_update_freq,
        train_every=args.train_every,
        include_next_piece=not args.no_next_piece,
        line_weight=args.line_weight,
        survival_bonus=args.survival_bonus,
        device=args.device,
    )

    print(
        f"=== Run Summary ===\n"
        f"  Experiment : {exp_name}\n"
        f"  Level      : {args.level}\n"
        f"  Reward     : survival={args.survival_bonus}, line_weight={args.line_weight}, game_over=-{args.game_over_penalty}\n"
        f"  Episodes   : train={args.episodes}, test={args.test_episodes}, max_pieces={args.max_pieces}\n"
        f"  Exploration: linear {args.eps_start:.2f} -> {args.eps_end:.2f} over {args.eps_decay_frac:.0%}\n"
        f"  Agent      : AfterstateAgent (CNN 20x10, next_piece={agent.include_next_piece}, device={agent.device})\n"
        f"  Replay/Opt : lr={args.lr}, batch={args.batch_size}, buffer={args.buffer_size}, min_buffer={args.min_buffer_size}, target_sync={args.target_update_freq}\n"
        f"  Checkpoints: best={best_ckpt}\n"
        f"  Seed       : {args.seed}\n"
        f"==================="
    )

    episodes: list[EpisodeResults] = []
    best_metric: tuple[int, float] | None = None
    decay_eps = max(1, int(args.episodes * args.eps_decay_frac))
    log_every = max(1, args.episodes // 10)
    total_lines = 0
    total_pieces = 0
    t_train_start = time.perf_counter()

    try:
        for ep in range(args.episodes):
            progress = min(1.0, ep / decay_eps)
            eps = args.eps_start + (args.eps_end - args.eps_start) * progress
            ep_seed = args.seed + ep
            res = run_episode(env, agent, eps=eps, train=True, seed=ep_seed)
            episodes.append(res)
            total_lines += res.lines or 0
            total_pieces += res.length

            metric = (res.lines or 0, res.total_reward)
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
                print(
                    f"[ep {ep + 1:>3}/{args.episodes}] "
                    f"eps={eps:.2f} "
                    f"ret={res.total_reward:>6.2f} (avg={avg_ret:>6.2f}) "
                    f"pcs={avg_len:>5.1f} "
                    f"lines={res.lines} (avg={avg_lines:.2f}, tot={total_lines}) "
                    f"loss={loss_str} "
                    f"wall={wall:.0f}s ({total_pieces / wall:.1f} pcs/s)"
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
                "level": args.level,
                "line_weight": args.line_weight,
                "survival_bonus": args.survival_bonus,
                "game_over_penalty": args.game_over_penalty,
                "max_pieces": args.max_pieces,
                "lr": args.lr,
                "gamma": args.gamma,
                "batch_size": args.batch_size,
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

        print("testing (greedy)")
        t_test_start = time.perf_counter()
        test_seed = args.seed + 1000
        test_eps = [
            run_episode(env, agent, eps=0.0, train=False, seed=test_seed + i)
            for i in range(args.test_episodes)
        ]
        test_duration_s = time.perf_counter() - t_test_start
        test_log = _save_jsonl(
            f"runs/{exp_name}-{run_id}-test.jsonl",
            exp_name,
            "test",
            test_eps,
            metadata={
                "algo": "afterstate_td",
                "level": args.level,
                "seed": test_seed,
                "max_pieces": args.max_pieces,
                "device": str(agent.device),
                "test_duration_s": round(test_duration_s, 2),
            },
        )
        avg_t_ret = sum(r.total_reward for r in test_eps) / len(test_eps)
        avg_t_pcs = sum(r.length for r in test_eps) / len(test_eps)
        avg_t_lines = sum(r.lines or 0 for r in test_eps) / len(test_eps)
        print(
            f"[Test greedy ({args.test_episodes} eps)] "
            f"ret={avg_t_ret:+.2f} pcs={avg_t_pcs:.1f} lines={avg_t_lines:.2f} "
            f"(max={max(r.lines or 0 for r in test_eps)}) | log={test_log}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
