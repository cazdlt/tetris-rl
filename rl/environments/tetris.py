from typing import Optional

import gymnasium as gym
from gym_tetris import TetrisEnv as BaseTetrisEnv
from gym_tetris import actions
from nes_py.wrappers import JoypadSpace
from rl.experiment import EpisodeResults

from .environment import Environment


class TetrisGymEnv(BaseTetrisEnv):
    def __init__(
        self,
        *args,
        copy_screen: bool = True,
        render_mode: Optional[str] = None,
        **kwargs,
    ):
        self._copy_screen = copy_screen
        super().__init__(*args, render_mode=render_mode, **kwargs)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        if self._copy_screen:
            obs = obs.copy()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if self._copy_screen:
            obs = obs.copy()
        return obs, reward, terminated, truncated, info

    def render(self):
        frame = super().render()
        if self.render_mode == "rgb_array" and self._copy_screen and frame is not None:
            return frame.copy()
        return frame

    def _get_reward(self):
        """Return the reward after a step occurs."""
        reward = 0
        # reward the change in score
        if self._reward_score:
            reward += self._score - self._current_score
        # reward a line being cleared
        if self._reward_lines:
            reward += self._number_of_lines - self._current_lines
        # penalize a change in height
        if self._penalize_height:
            penalty = self._board_height - self._current_height
            # only apply the penalty for an increase in height (not a decrease)
            if penalty > 0:
                reward -= penalty
        # update the locals
        self._current_score = self._score
        self._current_lines = self._number_of_lines
        self._current_height = self._board_height

        return 420


gym.envs.registration.register(
    id="TetrisA-v4",
    entry_point="rl.environments.tetris:TetrisGymEnv",
    nondeterministic=True,
)


class Tetris(Environment):
    @staticmethod
    def make_env(
        level: int = 18,
        copy_screen: bool = True,
        render_mode: Optional[str] = None,
    ):
        env = gym.make(
            "TetrisA-v4",
            level=level,
            copy_screen=copy_screen,
            render_mode=render_mode,
        )
        env = JoypadSpace(env, actions.SIMPLE_MOVEMENT)
        return env

    @staticmethod
    def solve_condition(_: EpisodeResults):
        return None
