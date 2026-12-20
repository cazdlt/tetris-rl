import random
import time
from dataclasses import dataclass
from typing import Callable, Optional

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .agents import Agent

SolveCondition = Callable[["EpisodeResults"], Optional[bool]]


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

        self._reset_seeds(seed)

    def _reset_seeds(self, seed):
        self.env.reset(seed=seed)
        self.env.action_space.seed(seed)
        random.seed(seed)
        np.random.seed(seed)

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
    ) -> "EpisodeResults":
        current_state, _ = self.env.reset()
        total_reward = 0.0
        total_steps = 0
        reward = 0.0
        start = time.time()
        self.render_environment(render)
        for step in range(max_steps):
            action = agent.pick_action(current_state, exploration_factor)
            new_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            self.render_environment(render)
            total_reward += float(reward)
            total_steps += 1

            if train:
                agent.update_policy(current_state, action, new_state, reward)

            current_state = new_state
            if done:
                break
        end = time.time()
        results = EpisodeResults(
            last_reward= reward,
            total_reward=total_reward,
            length=total_steps,
            elapsed_time=end - start,
        )
        results.solved = self.solve_condition(results)
        return results

    def train(
        self, agent: Agent, total_episodes: int, max_steps: int, render=False
    ) -> "ExperimentResults":

        results: list[EpisodeResults] = []
        for episode in range(total_episodes):
            verbose = episode % (1 * 10 ** round(np.log10(total_episodes / 10))) == 0
            if verbose:
                print("\nCurrent episode:", episode)
            exploration_factor = (1 - episode / total_episodes) ** 0.5
            result = self.solve_episode(
                agent, max_steps, exploration_factor, train=True, render=render
            )
            results.append(result)
            if verbose:
                print("Finished episode. Return:", result.total_reward)

        return ExperimentResults(self, results)

    def test(
        self, agent: Agent, total_episodes: int, max_steps: int, render=False
    ) -> "ExperimentResults":
        results: list[EpisodeResults] = []
        for episode in range(total_episodes):
            result = self.solve_episode(agent, max_steps, render=render)
            results.append(result)
        return ExperimentResults(self, results)


@dataclass
class EpisodeResults:
    last_reward: float
    total_reward: float
    length: int
    elapsed_time: float
    solved: Optional[bool] = None


class ExperimentResults:
    def __init__(self, experiment: Experiment, results: list[EpisodeResults]) -> None:
        self.experiment = experiment
        self.results = results
        self.total_episodes = len(results)
        self.solvable = self.results[0].solved is not None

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
        return np.mean(self._metric_results(metric))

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
