import gymnasium as gym

from .agent import Agent


class RandomAgent(Agent):
    def __init__(self, env: gym.Env):
        self.action_space = env.action_space

    def reset_episode(self) -> None:
        pass

    def pick_action(self, current_state, exploration_factor=0):
        action = self.action_space.sample()
        return action

    def update_policy(
        self,
        old_state,
        action,
        new_state,
        reward,
        done: bool = False,
        truncated: bool = False,
    ):
        pass
