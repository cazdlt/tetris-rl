import gymnasium as gym
from gym_tetris import TetrisEnv as BaseTetrisEnv
from gym_tetris import actions
from nes_py.wrappers import JoypadSpace
from rl.experiment import EpisodeResults

from .environment import Environment


class TetrisGymEnv(BaseTetrisEnv):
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
    def make_env(level=18):
        env = gym.make("TetrisA-v4", level=level)
        env = JoypadSpace(env, actions.SIMPLE_MOVEMENT)
        return env

    @staticmethod
    def solve_condition(_: EpisodeResults):
        return None
