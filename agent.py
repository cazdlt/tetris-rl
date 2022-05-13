from typing import Protocol, Optional


class Agent(Protocol):
    def pick_action(self, state, exploration_factor = 0):
        ...
    def update_policy(self, old_state, action, new_state, reward):
        ...