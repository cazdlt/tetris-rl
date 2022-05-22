import time
import random
from dataclasses import dataclass
from typing import Callable, Optional

import gym
import numpy as np

from .agents import Agent

SolveCondition = Callable[["EpisodeResults"], Optional[bool]]


class Experiment:
    def __init__(
        self,
        name: str,
        env: gym.Env,
        solve_condition: Optional[SolveCondition] = None,
        seed = 42,
    ):
        self.name = name
        self.env = env

        if solve_condition is None:
            solve_condition = lambda r: None
        self.solve_condition: SolveCondition = solve_condition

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
        current_state = self.env.reset()
        total_reward = 0.0
        total_steps = 0
        start = time.time()
        self.render_environment(render)
        for step in range(max_steps):
            action = agent.pick_action(current_state, exploration_factor)
            new_state, reward, done, info = self.env.step(action)
            self.render_environment(render)
            total_reward += reward
            total_steps += 1

            if train:
                agent.update_policy(current_state, action, new_state, reward)

            current_state = new_state
            if done:
                break
        end = time.time()
        results = EpisodeResults(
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
            verbose = episode % (1 * 10 ** round(np.log10(total_episodes) / 2)) == 0
            if verbose:
                print("\nCurrent episode:", episode)
            exploration_factor = (1 - episode / total_episodes) ** 0.5
            result = self.solve_episode(
                agent, max_steps, exploration_factor, train=True, render=render
            )
            results.append(result)
            if verbose:
                print("Finished episode. Return:", result.total_reward)

        return ExperimentResults(results)

    def test(
        self, agent: Agent, total_episodes: int, max_steps: int, render=False
    ) -> "ExperimentResults":
        results: list[EpisodeResults] = []
        for episode in range(total_episodes):
            result = self.solve_episode(agent, max_steps, render=render)
            results.append(result)
        return ExperimentResults(results)


@dataclass
class EpisodeResults:
    total_reward: float
    length: int
    elapsed_time: float
    solved: Optional[bool] = None


class ExperimentResults:
    def __init__(self, results: list[EpisodeResults]) -> None:
        self.results = results
        self.total_episodes = len(results)
        self.solvable = self.results[0].solved is not None

    def _rolling_average(self, arr: list, window: int):
        ret = np.cumsum(arr)
        ret[window:] = ret[window:] - ret[:-window]
        return ret[window - 1 :] / window
    
    def _attr_results(self, attr_name: str) -> list:
        return [getattr(r, attr_name) for r in self.results]

    def average_return(self):
        return np.mean(self._attr_results("total_reward"))

    def solve_rate(self):
        if not self.solvable:
            return None
        return np.mean(self._attr_results("solved"))

    def rolling_average_return(self, window=3):

        returns = self._attr_results("total_reward")
        return self._rolling_average(returns, window)

    def rolling_solve_rate(self, window=3):
        if not self.solvable:
            return None
        solves = self._attr_results("solved")
        return self._rolling_average(solves, window)
