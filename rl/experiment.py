import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .agents import Agent

SolveCondition = Callable[["EpisodeResults"], bool | None]


class VectorEpisodeTracker:
    """Track per-env episode stats and Gymnasium NEXT_STEP autoreset state."""

    def __init__(self, num_envs: int, solve_condition: SolveCondition) -> None:
        self.num_envs = num_envs
        self.solve_condition = solve_condition
        self.needs_autoreset = np.zeros(num_envs, dtype=np.bool_)
        self.ep_returns = np.zeros(num_envs, dtype=np.float64)
        self.ep_lengths = np.zeros(num_envs, dtype=np.int64)
        self.ep_starts = np.full(num_envs, time.perf_counter(), dtype=np.float64)

    @property
    def active_mask(self) -> np.ndarray:
        """Boolean mask of envs currently inside an active episode (not autoresetting)."""
        return ~self.needs_autoreset

    def step(
        self,
        rewards: np.ndarray,
        terminateds: np.ndarray,
        truncateds: np.ndarray,
        infos: dict,
        on_autoreset: Callable[[int], None] | None = None,
    ) -> tuple[list["EpisodeResults"], np.ndarray]:
        """Advance episode trackers by one vectorized step, returning completed episodes and trunc_mask."""
        now = time.perf_counter()
        completed: list[EpisodeResults] = []
        next_autoreset = np.zeros(self.num_envs, dtype=np.bool_)
        trunc_mask = np.zeros(self.num_envs, dtype=np.bool_)
        scores = infos.get("score")
        lines_arr = infos.get("number_of_lines")

        for i in range(self.num_envs):
            if self.needs_autoreset[i]:
                # Gymnasium NEXT_STEP autoreset just returned a fresh episode obs.
                self.ep_returns[i] = 0.0
                self.ep_lengths[i] = 0
                self.ep_starts[i] = now
                if on_autoreset is not None:
                    on_autoreset(i)
                continue

            r = float(rewards[i])
            self.ep_returns[i] += r
            self.ep_lengths[i] += 1
            if terminateds[i] or truncateds[i]:
                if truncateds[i] and not terminateds[i]:
                    trunc_mask[i] = True
                ep_score = int(scores[i]) if scores is not None else None
                ep_lines = int(lines_arr[i]) if lines_arr is not None else None
                res = EpisodeResults(
                    last_reward=r,
                    total_reward=float(self.ep_returns[i]),
                    length=int(self.ep_lengths[i]),
                    elapsed_time=now - float(self.ep_starts[i]),
                    score=ep_score,
                    lines=ep_lines,
                )
                res.solved = self.solve_condition(res)
                completed.append(res)
                next_autoreset[i] = True

        self.needs_autoreset = next_autoreset
        return completed, trunc_mask


class Experiment:
    def __init__(
        self,
        name: str,
        env: gym.Env,
        solve_condition: SolveCondition,
        seed=42,
    ):
        self.name = name
        self.env = env
        self.solve_condition = solve_condition
        self.seed = seed

        self._reset_seeds(seed)

    def _reset_seeds(self, seed):
        self.env.reset(seed=seed)
        self.env.action_space.seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def render_environment(self, do_render: bool):
        if do_render:
            self.env.render()

    def solve_episode(
        self,
        agent: Agent,
        max_steps: int,
        exploration_factor=0,
        train=False,
        render=False,
        seed: int | None = None,
    ) -> "EpisodeResults":
        current_state, _ = self.env.reset(seed=seed)
        agent.reset_episode()
        total_reward = 0.0
        total_steps = 0
        reward = 0.0
        last_info: dict = {}
        start = time.perf_counter()
        self.render_environment(render)
        for step in range(max_steps):
            action = agent.pick_action(current_state, exploration_factor)
            new_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            episode_truncated = truncated or (step == max_steps - 1 and not terminated)
            last_info = info
            self.render_environment(render)
            total_reward += float(reward)
            total_steps += 1

            if train:
                agent.update_policy(
                    current_state,
                    action,
                    new_state,
                    reward,
                    done=terminated,
                    truncated=episode_truncated,
                )

            current_state = new_state
            if done:
                break
        end = time.perf_counter()
        results = EpisodeResults(
            last_reward=float(reward),
            total_reward=total_reward,
            length=total_steps,
            elapsed_time=end - start,
            score=last_info.get("score"),
            lines=last_info.get("number_of_lines"),
        )
        results.solved = self.solve_condition(results)
        return results

    def train(
        self,
        agent: Agent,
        total_episodes: int,
        max_steps: int,
        render=False,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_frac: float = 0.7,
        on_episode_end: Callable[[int, "EpisodeResults"], None] | None = None,
    ) -> "ExperimentResults":

        results: list[EpisodeResults] = []
        log_every = max(1, total_episodes // 10)
        decay_episodes = max(1, int(total_episodes * eps_decay_frac))
        total_lines = 0
        for episode in range(total_episodes):
            verbose = episode % log_every == 0 or episode == total_episodes - 1
            progress = min(1.0, episode / decay_episodes)
            exploration_factor = eps_start + (eps_end - eps_start) * progress
            result = self.solve_episode(
                agent, max_steps, exploration_factor, train=True, render=render
            )
            results.append(result)
            total_lines += result.lines or 0
            if on_episode_end is not None:
                on_episode_end(episode, result)
            if verbose:
                sps = (
                    result.length / result.elapsed_time
                    if result.elapsed_time > 0
                    else 0.0
                )
                recent = results[-log_every:]
                avg_ret = sum(r.total_reward for r in recent) / len(recent)
                print(
                    f"[ep {episode + 1:>3}/{total_episodes}] "
                    f"eps={exploration_factor:.2f} "
                    f"ret={result.total_reward:>6.2f} (avg={avg_ret:>6.2f}) "
                    f"steps={result.length:>4} "
                    f"score={result.score} "
                    f"lines={result.lines} (tot={total_lines}) "
                    f"{result.elapsed_time:.1f}s ({sps:.0f} steps/s)"
                )

        return ExperimentResults(self, results)

    def train_vectorized(
        self,
        agent,
        vec_env: gym.vector.VectorEnv,
        total_episodes: int,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_frac: float = 0.7,
        seed: int | None = None,
        on_episode_end: Callable[[int, "EpisodeResults"], None] | None = None,
    ) -> "ExperimentResults":
        """Train an agent across parallel environments using batched action selection."""
        obs, _ = vec_env.reset(seed=seed)
        agent.reset_episode()
        tracker = VectorEpisodeTracker(vec_env.num_envs, self.solve_condition)

        results: list[EpisodeResults] = []
        log_every = max(1, total_episodes // 10)
        decay_episodes = max(1, int(total_episodes * eps_decay_frac))
        total_lines = 0
        wall_start = time.perf_counter()
        total_env_steps = 0

        while len(results) < total_episodes:
            progress = min(1.0, len(results) / decay_episodes)
            eps = eps_start + (eps_end - eps_start) * progress
            active_mask = tracker.active_mask
            actions = agent.pick_actions(
                obs, exploration_factor=eps, active_mask=active_mask
            )
            next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)
            total_env_steps += int(active_mask.sum())

            agent.update_policy_batch(
                obs,
                actions,
                rewards,
                terminateds,
                truncateds,
                active_mask=active_mask,
            )

            completed, _ = tracker.step(
                rewards,
                terminateds,
                truncateds,
                infos,
                on_autoreset=agent.reset_env,
            )
            for result in completed:
                ep_idx = len(results)
                results.append(result)
                total_lines += result.lines or 0
                if on_episode_end is not None:
                    on_episode_end(ep_idx, result)
                if ep_idx % log_every == 0 or len(results) == total_episodes:
                    recent = results[-log_every:]
                    avg_ret = sum(r.total_reward for r in recent) / len(recent)
                    wall_dt = max(1e-6, time.perf_counter() - wall_start)
                    print(
                        f"[ep {len(results):>3}/{total_episodes}] "
                        f"eps={eps:.2f} "
                        f"ret={result.total_reward:>6.2f} (avg={avg_ret:>6.2f}) "
                        f"steps={result.length:>4} "
                        f"score={result.score} "
                        f"lines={result.lines} (tot={total_lines}) "
                        f"wall={wall_dt:.0f}s ({total_env_steps / wall_dt:.0f} steps/s)"
                    )
                if len(results) >= total_episodes:
                    break

            obs = next_obs

        return ExperimentResults(self, results)

    def test(
        self,
        agent: Agent,
        total_episodes: int,
        max_steps: int,
        render=False,
        seed: int | None = None,
        exploration_factor: float = 0.0,
    ) -> "ExperimentResults":
        results: list[EpisodeResults] = []
        for episode in range(total_episodes):
            ep_seed = None if seed is None else seed + episode
            result = self.solve_episode(
                agent,
                max_steps,
                exploration_factor=exploration_factor,
                render=render,
                seed=ep_seed,
            )
            results.append(result)
        return ExperimentResults(self, results)


@dataclass
class EpisodeResults:
    last_reward: float
    total_reward: float
    length: int
    elapsed_time: float
    score: int | None = None
    lines: int | None = None
    solved: bool | None = None


class ExperimentResults:
    def __init__(self, experiment: Experiment, results: list[EpisodeResults]) -> None:
        self.experiment = experiment
        self.results = results
        self.total_episodes = len(results)
        self.solvable = bool(self.results) and self.results[0].solved is not None

    def save_jsonl(
        self,
        path: str | Path,
        phase: str = "train",
        metadata: dict | None = None,
    ) -> Path:
        """Write run metadata and per-episode results as JSONL."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        meta_record = {
            "type": "meta",
            "experiment": self.experiment.name,
            "phase": phase,
            "timestamp": datetime.now(UTC).isoformat(),
            "total_episodes": self.total_episodes,
            **(metadata or {}),
        }
        with output_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(meta_record) + "\n")
            for idx, result in enumerate(self.results):
                record = {"type": "episode", "episode": idx, **asdict(result)}
                f.write(json.dumps(record) + "\n")
        return output_path

    def summary(self):
        ret = f"Resultados del experimento {self.experiment.name}:\n"
        ret += f"\tTotal de episodios: {self.total_episodes}\n"
        ret += f"\tTiempo promedio: {self.average_elapsed_time}\n"
        ret += f"\tRetorno promedio: {self.average_reward}\n"
        ret += f"\tPasos promedio: {self.average_length}\n"
        if self.solvable:
            ret += f"\tSolve rate: {self.solve_rate:.1%}\n"

        return ret

    def plot_metric_evolution(self, metric: str, rolling_window: int):
        """
        metrics:
            total_reward
            length
            elapsed_time
            solved
        """
        import matplotlib.pyplot as plt
        import seaborn as sns

        returns = self._metric_results(metric)
        averages = self._rolling_average(returns, rolling_window)
        steps = range(len(averages))
        sns.lineplot(x=steps, y=averages)
        plt.show()

    def _rolling_average(self, arr: list, window: int):
        ret = np.cumsum(arr)
        ret[window:] = ret[window:] - ret[:-window]
        return ret[window - 1 :] / window

    def _metric_results(self, attr_name: str) -> list:
        return [getattr(r, attr_name) for r in self.results]

    def _metric_average(self, metric: str):
        values = self._metric_results(metric)
        if not values:
            return float("nan")
        return np.mean(values)

    @property
    def average_reward(self):
        return self._metric_average("total_reward")

    @property
    def average_elapsed_time(self):
        return self._metric_average("elapsed_time")

    @property
    def average_length(self):
        return self._metric_average("length")

    @property
    def solve_rate(self):
        if not self.solvable:
            return None
        return self._metric_average("solved")
