import gym

from ..experiment import EpisodeResults
from .environment import Environment


class FrozenLake(Environment):
    @staticmethod
    def solve_condition(result: EpisodeResults) -> bool:
        return result.total_reward > 0

    @staticmethod
    def make_env(is_slippery=False):
        return gym.make("FrozenLake8x8-v1", is_slippery=is_slippery)
