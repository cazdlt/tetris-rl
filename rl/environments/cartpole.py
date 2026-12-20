import gymnasium as gym

from ..experiment import EpisodeResults
from .environment import Environment


class Cartpole(Environment):
    @staticmethod
    def solve_condition(result: EpisodeResults) -> bool:
        return result.last_reward ==  20

    @staticmethod
    def make_env():
        return gym.make('CartPole-v1')


