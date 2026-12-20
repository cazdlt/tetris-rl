import argparse
import time
from datetime import UTC, datetime

import numpy as np

from rl.agents import PPOAgent
from rl.agents.vision import OBS_SIZE
from rl.environments import Tetris
from rl.experiment import (
    EpisodeResults,
    Experiment,
    ExperimentResults,
    VectorEpisodeTracker,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate PPOAgent on Tetris."
    )
    parser.add_argument("--level", type=int, default=9)
    parser.add_argument("--reward-mode", type=str, default="survival_v3")
    parser.add_argument(
        "--arch", type=str, default="nature", choices=("nature", "impala")
    )
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument(
        "--tap-release",
        action="store_true",
        help="Release non-down buttons after frame 1 inside FrameSkip to avoid NES DAS/edge-trigger stalls.",
    )
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--total-timesteps", type=int, default=102_400)
    parser.add_argument("--max-steps", type=int, default=1_500)
    parser.add_argument("--test-episodes", type=int, default=5)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.02)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    tap_suffix = "-tap" if args.tap_release else ""
    exp_name = f"Tetris-PPO-{args.arch}-{args.reward_mode}-lvl{args.level}-skip{args.frame_skip}{tap_suffix}-e{args.num_envs}"
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    best_ckpt = f"runs/{exp_name}-{run_id}-best.pt"
    final_ckpt = f"runs/{exp_name}-{run_id}-final.pt"

    batch_size = args.num_envs * args.num_steps
    num_updates = max(1, args.total_timesteps // batch_size)
    actual_timesteps = num_updates * batch_size

    single_env = Tetris.make_env(
        level=args.level,
        reward_mode=args.reward_mode,
        frame_skip=args.frame_skip,
        tap_release=args.tap_release,
        render_mode=None,
    )
    experiment = Experiment(
        exp_name, single_env, seed=args.seed, solve_condition=Tetris.solve_condition
    )
    agent = PPOAgent(
        single_env,
        arch=args.arch,
        learning_rate=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        clip_coef=args.clip_coef,
        max_grad_norm=args.max_grad_norm,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        num_envs=args.num_envs,
        device=args.device,
    )
    single_env.close()
    vec_env = Tetris.make_vector_env(
        num_envs=args.num_envs,
        level=args.level,
        reward_mode=args.reward_mode,
        frame_skip=args.frame_skip,
        tap_release=args.tap_release,
        max_steps=args.max_steps,
    )

    print(
        f"=== Run Summary ===\n"
        f"  Experiment : {exp_name}\n"
        f"  Level      : {args.level}\n"
        f"  Reward     : {args.reward_mode}\n"
        f"  Frame skip : {args.frame_skip} (tap_release={args.tap_release})\n"
        f"  Vector     : num_envs={args.num_envs}, num_steps={args.num_steps}, rollout_batch={batch_size}\n"
        f"  Updates    : {num_updates} ({actual_timesteps} timesteps), epochs={args.update_epochs}, minibatch={args.minibatch_size}\n"
        f"  Agent      : PPOAgent (arch={agent.arch}, device={agent.device}, lr={args.lr}, ent={args.ent_coef}, clip={args.clip_coef})\n"
        f"  Input      : frame_stack={agent.frame_stack}, use_roi={agent.use_roi}, include_next_piece={agent.include_next_piece}\n"
        f"  Checkpoints: best={best_ckpt}\n"
        f"  Seed       : {args.seed}\n"
        f"==================="
    )

    obs_buf = np.empty(
        (args.num_steps, args.num_envs, agent.frame_stack, OBS_SIZE, OBS_SIZE),
        dtype=np.uint8,
    )
    actions_buf = np.empty((args.num_steps, args.num_envs), dtype=np.int64)
    logprobs_buf = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
    rewards_buf = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
    dones_buf = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
    values_buf = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
    valid_buf = np.ones((args.num_steps, args.num_envs), dtype=np.bool_)

    episodes: list[EpisodeResults] = []
    best_metric: tuple[int, float] | None = None
    total_lines = 0

    t_train_start = time.perf_counter()
    try:
        next_obs, _ = vec_env.reset(seed=args.seed)
        agent.reset_episode()
        next_done = np.zeros(args.num_envs, dtype=np.float32)
        tracker = VectorEpisodeTracker(args.num_envs, experiment.solve_condition)

        log_every = max(1, num_updates // 10)
        global_steps = 0

        for update_idx in range(1, num_updates + 1):
            frac = 1.0 - (update_idx - 1.0) / num_updates
            agent.optimizer.param_groups[0]["lr"] = frac * args.lr

            for step in range(args.num_steps):
                active_mask = tracker.active_mask
                valid_buf[step] = active_mask
                dones_buf[step] = next_done

                stacked = agent.push_obs_batch(next_obs, active_mask=active_mask)
                obs_buf[step] = stacked

                actions = np.zeros(args.num_envs, dtype=np.int64)
                logprobs_buf[step] = 0.0
                values_buf[step] = 0.0
                if np.any(active_mask):
                    act_a, logp_a, val_a = agent.act_batch(stacked[active_mask])
                    actions[active_mask] = act_a
                    logprobs_buf[step, active_mask] = logp_a
                    values_buf[step, active_mask] = val_a
                actions_buf[step] = actions

                next_obs, rewards, terminateds, truncateds, infos = vec_env.step(
                    actions
                )
                global_steps += int(active_mask.sum())

                rewards_buf[step] = np.where(active_mask, rewards, 0.0)
                completed, trunc_mask = tracker.step(
                    rewards,
                    terminateds,
                    truncateds,
                    infos,
                    on_autoreset=agent.reset_env,
                )
                for res in completed:
                    episodes.append(res)
                    total_lines += res.lines or 0
                    metric = (res.lines or 0, res.total_reward)
                    if best_metric is None or metric > best_metric:
                        best_metric = metric
                        agent.save(
                            best_ckpt,
                            metadata={
                                "update": update_idx,
                                "lines": res.lines,
                                "score": res.score,
                                "total_reward": res.total_reward,
                                "length": res.length,
                            },
                            include_optimizer=False,
                        )

                if np.any(trunc_mask):
                    # Bootstrap value of the final observation on TimeLimit truncation.
                    trunc_values = agent.bootstrap_values(
                        next_obs, active_mask=trunc_mask
                    )
                    rewards_buf[step, trunc_mask] += (
                        agent.gamma * trunc_values[trunc_mask]
                    )

                next_done = (
                    np.logical_or(terminateds, truncateds) & active_mask
                ).astype(np.float32)

            next_value = agent.bootstrap_values(
                next_obs, active_mask=tracker.active_mask
            )

            stats = agent.update(
                obs_buf,
                actions_buf,
                logprobs_buf,
                rewards_buf,
                dones_buf,
                values_buf,
                next_value,
                next_done,
                valid_mask=valid_buf,
            )

            if (
                update_idx == 1
                or update_idx % log_every == 0
                or update_idx == num_updates
            ):
                elapsed = max(1e-6, time.perf_counter() - t_train_start)
                recent = episodes[-20:] if episodes else []
                avg_ret = (
                    sum(r.total_reward for r in recent) / len(recent)
                    if recent
                    else float("nan")
                )
                avg_len = sum(r.length for r in recent) / len(recent) if recent else 0.0
                print(
                    f"[upd {update_idx:>3}/{num_updates}] "
                    f"steps={global_steps:>6} "
                    f"eps={len(episodes):>3} "
                    f"ret={avg_ret:>6.2f} len={avg_len:>5.1f} lines={total_lines} "
                    f"ent={stats['entropy']:.2f} kl={stats['approx_kl']:.4f} "
                    f"pg={stats['pg_loss']:.3f} vf={stats['v_loss']:.3f} "
                    f"wall={elapsed:.0f}s ({global_steps / elapsed:.0f} steps/s)"
                )
    finally:
        vec_env.close()

    train_duration_s = time.perf_counter() - t_train_start
    results = ExperimentResults(experiment, episodes)
    print(results.summary())
    print(f"Train duration: {train_duration_s:.1f}s ({train_duration_s / 60:.2f}m)")

    agent.save(
        final_ckpt,
        metadata={
            "num_updates": agent.num_updates,
            "best_metric": best_metric,
            "last_stats": agent.last_stats,
        },
    )
    print(f"Saved checkpoints: {best_ckpt}, {final_ckpt}")

    train_log = results.save_jsonl(
        f"runs/{exp_name}-{run_id}-train.jsonl",
        phase="train",
        metadata={
            "algo": "ppo",
            "level": args.level,
            "reward_mode": args.reward_mode,
            "frame_skip": args.frame_skip,
            "tap_release": args.tap_release,
            "num_envs": args.num_envs,
            "num_steps": args.num_steps,
            "total_timesteps": actual_timesteps,
            "active_timesteps": global_steps,
            "update_epochs": args.update_epochs,
            "minibatch_size": args.minibatch_size,
            "lr": args.lr,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "clip_coef": args.clip_coef,
            "max_grad_norm": args.max_grad_norm,
            "arch": agent.arch,
            "frame_stack": agent.frame_stack,
            "use_roi": agent.use_roi,
            "include_next_piece": agent.include_next_piece,
            "device": str(agent.device),
            "seed": args.seed,
            "train_duration_s": round(train_duration_s, 2),
            "num_updates": agent.num_updates,
            "last_stats": agent.last_stats,
            "stats_history": agent.stats_history,
            "best_checkpoint": best_ckpt,
            "final_checkpoint": final_ckpt,
            "best_metric": best_metric,
        },
    )
    print(f"Saved train log to {train_log}")

    print("testing (greedy & stochastic)")
    single_env = Tetris.make_env(
        level=args.level,
        reward_mode=args.reward_mode,
        frame_skip=args.frame_skip,
        tap_release=args.tap_release,
        render_mode=None,
    )
    experiment.env = single_env
    t_test_start = time.perf_counter()
    test_seed = args.seed + 1000
    test_results = experiment.test(
        agent,
        args.test_episodes,
        args.max_steps,
        render=False,
        seed=test_seed,
        exploration_factor=0.0,
    )
    stoch_results = experiment.test(
        agent,
        args.test_episodes,
        args.max_steps,
        render=False,
        seed=test_seed,
        exploration_factor=1.0,
    )
    test_duration_s = time.perf_counter() - t_test_start
    total_duration_s = train_duration_s + test_duration_s
    test_log = test_results.save_jsonl(
        f"runs/{exp_name}-{run_id}-test.jsonl",
        phase="test",
        metadata={
            "algo": "ppo",
            "eval_mode": "greedy",
            "level": args.level,
            "reward_mode": args.reward_mode,
            "frame_skip": args.frame_skip,
            "tap_release": args.tap_release,
            "arch": agent.arch,
            "seed": test_seed,
            "max_steps": args.max_steps,
            "device": str(agent.device),
            "test_duration_s": round(test_duration_s, 2),
            "total_duration_s": round(total_duration_s, 2),
        },
    )
    stoch_log = stoch_results.save_jsonl(
        f"runs/{exp_name}-{run_id}-test-stoch.jsonl",
        phase="test_stoch",
        metadata={
            "algo": "ppo",
            "eval_mode": "stochastic",
            "level": args.level,
            "reward_mode": args.reward_mode,
            "frame_skip": args.frame_skip,
            "tap_release": args.tap_release,
            "arch": agent.arch,
            "seed": test_seed,
            "max_steps": args.max_steps,
            "device": str(agent.device),
        },
    )
    print("[Test greedy]")
    print(test_results.summary())
    print("[Test stochastic]")
    print(stoch_results.summary())
    print(
        f"Test duration: {test_duration_s:.1f}s | "
        f"Total duration: {total_duration_s:.1f}s ({total_duration_s / 60:.2f}m)"
    )
    print(f"Saved test logs to {test_log}, {stoch_log}")
    single_env.close()


if __name__ == "__main__":
    main()
