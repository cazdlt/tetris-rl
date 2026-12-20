from typing import Any, Protocol

import gymnasium as gym
from gymnasium.spaces import Box, Discrete


def find_dimension(space: gym.Space) -> tuple[int, ...]:
    if isinstance(space, Discrete):
        return (int(space.n),)
    elif isinstance(space, Box):
        return space.shape
    else:
        raise TypeError(f"Could not find dimensions for space of type {type(space)}")


class Agent(Protocol):
    def reset_episode(self) -> None: ...

    def pick_action(self, state, exploration_factor=0) -> Any: ...

    def update_policy(
        self,
        old_state,
        action,
        new_state,
        reward,
        done: bool = False,
        truncated: bool = False,
    ) -> None: ...
