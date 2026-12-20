import random

import gymnasium as gym
import numpy as np

from .agent import Agent, find_dimension


class QAgent(Agent):
    def __init__(self, env: gym.Env, learning_rate: float, discount_factor: float):
        self.n_states = find_dimension(env.observation_space)
        self.action_space = env.action_space
        n_actions = find_dimension(self.action_space)
        self.alpha = learning_rate
        self.gamma = discount_factor

        # this only works for Discrete spaces, generalize?
        self.Q = np.zeros([*self.n_states, *n_actions])

    def reset_episode(self) -> None:
        pass

    def pick_action(self, state, exploration_factor=0):
        p = random.uniform(0, 1)
        if (p < exploration_factor) or np.sum(self.Q[state, :]) == 0:
            action = self.action_space.sample()
        else:
            action = np.argmax(self.Q[state, :])
        return int(action)

    def update_policy(
        self,
        old_state,
        action,
        new_state,
        reward,
        done: bool = False,
        truncated: bool = False,
    ):
        target = reward if done else reward + self.gamma * np.max(self.Q[new_state, :])
        self.Q[old_state, action] = (1 - self.alpha) * self.Q[
            old_state, action
        ] + self.alpha * target
