from typing import TYPE_CHECKING, Protocol

import gymnasium as gym

if TYPE_CHECKING:
    from ..experiment import EpisodeResults


class Environment(Protocol):
    @staticmethod
    def make_env(*, render_mode: str | None = None, **kwargs) -> gym.Env: ...

    @staticmethod
    def solve_condition(result: "EpisodeResults") -> bool | None: ...
