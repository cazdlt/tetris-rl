import argparse
from datetime import UTC, datetime

from rl.agents import DeepQAgent
from rl.environments import Tetris
from rl.experiment import EpisodeResults, Experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate DeepQAgent on Tetris."
    )
    parser.add_argument("--level", type=int, default=9)
    parser.add_argument("--reward-mode", type=str, default="survival_v1")
    parser.add_argument(
        "--arch", type=str, default="dueling", choices=("nature", "dueling", "impala")
    )
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--test-episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--min-buffer-size", type=int, default=2_000)
    parser.add_argument("--target-update-freq", type=int, default=2_000)
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-frac", type=float, default=0.7)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    EXPERIMENT_NAME = f"Tetris-DQN-{args.arch}-{args.reward_mode}-lvl{args.level}-skip{args.frame_skip}"
    RUN_ID = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    BEST_CKPT = f"runs/{EXPERIMENT_NAME}-{RUN_ID}-best.pt"
    FINAL_CKPT = f"runs/{EXPERIMENT_NAME}-{RUN_ID}-final.pt"

    env = Tetris.make_env(
        level=args.level,
        reward_mode=args.reward_mode,
        frame_skip=args.frame_skip,
        render_mode=None,
    )
    experiment = Experiment(
        EXPERIMENT_NAME, env, seed=args.seed, solve_condition=Tetris.solve_condition
    )
    agent = DeepQAgent(
        env,
        arch=args.arch,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        min_buffer_size=args.min_buffer_size,
        target_update_freq=args.target_update_freq,
        train_every=args.train_every,
        device=args.device,
    )

    print(
        f"=== Run Summary ===\n"
        f"  Experiment : {EXPERIMENT_NAME}\n"
        f"  Level      : {args.level}\n"
        f"  Reward     : {args.reward_mode}\n"
        f"  Frame skip : {args.frame_skip}\n"
        f"  Episodes   : train={args.episodes}, test={args.test_episodes}, max_steps={args.max_steps}\n"
        f"  Exploration: linear {args.eps_start:.2f} -> {args.eps_end:.2f} over {args.eps_decay_frac:.0%}\n"
        f"  Agent      : DeepQAgent (arch={agent.arch}, device={agent.device}, double_dqn={agent.double_dqn})\n"
        f"  Input      : frame_stack={agent.frame_stack}, use_roi={agent.use_roi}, include_next_piece={agent.include_next_piece}\n"
        f"  Replay/Opt : batch={args.batch_size}, buffer={args.buffer_size}, min_buffer={args.min_buffer_size}, target_sync={args.target_update_freq}, train_every={args.train_every}\n"
        f"  Checkpoints: best={BEST_CKPT}\n"
        f"  Seed       : {args.seed}\n"
        f"==================="
    )

    best_metric: tuple[int, float] | None = None

    def save_best(ep: int, res: EpisodeResults) -> None:
        nonlocal best_metric
        metric = (res.lines or 0, res.total_reward)
        if best_metric is None or metric > best_metric:
            best_metric = metric
            agent.save(
                BEST_CKPT,
                metadata={
                    "episode": ep,
                    "lines": res.lines,
                    "score": res.score,
                    "total_reward": res.total_reward,
                    "length": res.length,
                },
                include_optimizer=False,
            )

    results = experiment.train(
        agent,
        args.episodes,
        args.max_steps,
        render=False,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_decay_frac=args.eps_decay_frac,
        on_episode_end=save_best,
    )
    print(results.summary())
    mean_loss = (
        sum(agent.loss_history) / len(agent.loss_history)
        if agent.loss_history
        else None
    )
    agent.save(
        FINAL_CKPT,
        metadata={
            "episode": args.episodes - 1,
            "mean_loss": mean_loss,
            "best_metric": best_metric,
        },
    )
    print(f"Saved checkpoints: {BEST_CKPT}, {FINAL_CKPT}")

    train_log = results.save_jsonl(
        f"runs/{EXPERIMENT_NAME}-{RUN_ID}-train.jsonl",
        phase="train",
        metadata={
            "level": args.level,
            "reward_mode": args.reward_mode,
            "frame_skip": args.frame_skip,
            "seed": args.seed,
            "max_steps": args.max_steps,
            "eps_start": args.eps_start,
            "eps_end": args.eps_end,
            "eps_decay_frac": args.eps_decay_frac,
            "device": str(agent.device),
            "arch": agent.arch,
            "dueling": agent.dueling,
            "double_dqn": agent.double_dqn,
            "frame_stack": agent.frame_stack,
            "use_roi": agent.use_roi,
            "include_next_piece": agent.include_next_piece,
            "batch_size": args.batch_size,
            "buffer_size_max": args.buffer_size,
            "min_buffer_size": args.min_buffer_size,
            "target_update_freq": args.target_update_freq,
            "train_every": args.train_every,
            "num_updates": agent.num_updates,
            "buffer_size": len(agent.replay_buffer),
            "mean_loss": mean_loss,
            "best_checkpoint": BEST_CKPT,
            "final_checkpoint": FINAL_CKPT,
            "best_metric": best_metric,
        },
    )
    print(f"Saved train log to {train_log}")
    print(
        f"Updates: {agent.num_updates}, "
        f"Buffer: {len(agent.replay_buffer)}, "
        f"Mean loss: {mean_loss:.4f}"
        if mean_loss is not None
        else f"Updates: {agent.num_updates}, Buffer: {len(agent.replay_buffer)}"
    )

    print("testing")
    result = experiment.test(agent, args.test_episodes, args.max_steps, render=False)
    test_log = result.save_jsonl(
        f"runs/{EXPERIMENT_NAME}-{RUN_ID}-test.jsonl",
        phase="test",
        metadata={
            "level": args.level,
            "reward_mode": args.reward_mode,
            "frame_skip": args.frame_skip,
            "arch": agent.arch,
            "seed": args.seed,
            "max_steps": args.max_steps,
            "device": str(agent.device),
        },
    )
    print(result.summary())
    print(f"Saved test log to {test_log}")

    env.close()


if __name__ == "__main__":
    main()
