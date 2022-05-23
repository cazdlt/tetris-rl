from typing import Any, Protocol

import gym
from gym.spaces import Box, Discrete


def find_dimension(space: gym.Space) -> tuple[int, ...]:
    if isinstance(space, Discrete):
        return (space.n,)
    elif isinstance(space, Box):
        return space.shape
    else:
        raise TypeError(f"Could not find dimensions for space of type {type(space)}")


class Agent(Protocol):
    def pick_action(self, state, exploration_factor=0) -> Any:
        ...

    def update_policy(self, old_state, action, new_state, reward) -> None:
        ...
