from typing import Optional, Protocol

import gymnasium as gym

from ..experiment import EpisodeResults


class Environment(Protocol):
    @staticmethod
    def make_env(**kwargs) -> gym.Env:
        ...

    @staticmethod
    def solve_condition(result: EpisodeResults) -> Optional[bool]:
        ...
