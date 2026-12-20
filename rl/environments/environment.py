from typing import Optional, Protocol

import gymnasium as gym

from ..experiment import EpisodeResults


class Environment(Protocol):
    @staticmethod
    def make_env(*, render_mode: Optional[str] = None, **kwargs) -> gym.Env:
        ...

    @staticmethod
    def solve_condition(result: EpisodeResults) -> Optional[bool]:
        ...
