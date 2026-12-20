import gymnasium as gym

from ..experiment import EpisodeResults
from .environment import Environment


class FrozenLake(Environment):
    @staticmethod
    def solve_condition(result: EpisodeResults) -> bool:
        return result.last_reward > 0

    @staticmethod
    def make_env(is_slippery=False):
        return gym.make("FrozenLake-v1", is_slippery=is_slippery, map_name="8x8")
