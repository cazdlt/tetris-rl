import gymnasium as gym
import numpy as np
from gym_tetris import TetrisEnv as BaseTetrisEnv
from gym_tetris import actions
from nes_py.wrappers import JoypadSpace

from rl.experiment import EpisodeResults

from .environment import Environment

_JOYPAD_BUTTON_MAP = {
    "right": 0b10000000,
    "left": 0b01000000,
    "down": 0b00100000,
    "up": 0b00010000,
    "start": 0b00001000,
    "select": 0b00000100,
    "B": 0b00000010,
    "A": 0b00000001,
    "NOOP": 0b00000000,
}


REWARD_MODES: dict[str, dict[str, bool]] = {
    "lines": {
        "reward_score": False,
        "reward_lines": True,
        "penalize_height": False,
    },
    "score": {
        "reward_score": True,
        "reward_lines": False,
        "penalize_height": False,
    },
    "lines_height": {
        "reward_score": False,
        "reward_lines": True,
        "penalize_height": True,
    },
    "score_height": {
        "reward_score": True,
        "reward_lines": False,
        "penalize_height": True,
    },
    "all": {
        "reward_score": True,
        "reward_lines": True,
        "penalize_height": True,
    },
    "survival_v1": {
        "reward_score": False,
        "reward_lines": False,
        "penalize_height": False,
    },
    "survival_v2": {
        "reward_score": False,
        "reward_lines": False,
        "penalize_height": False,
    },
    "survival_v3": {
        "reward_score": False,
        "reward_lines": False,
        "penalize_height": False,
    },
    "survival_v4": {
        "reward_score": False,
        "reward_lines": False,
        "penalize_height": False,
    },
    "custom": {
        "reward_score": False,
        "reward_lines": False,
        "penalize_height": False,
    },
}


def _board_metrics(board: np.ndarray) -> tuple[int, int, int]:
    """Return (aggregate_height, holes, bumpiness) for a 20x10 Tetris board."""
    occupied = board != 239
    rows, cols = occupied.shape
    heights = np.zeros(cols, dtype=np.int32)
    holes = 0
    for c in range(cols):
        col = occupied[:, c]
        if col.any():
            top = int(np.argmax(col))
            heights[c] = rows - top
            holes += int((~col[top:]).sum())
    aggregate_height = int(heights.sum())
    bumpiness = int(np.abs(np.diff(heights)).sum())
    return aggregate_height, holes, bumpiness


def _row_completion_potential(board: np.ndarray) -> float:
    """Return sum of squared row fill ratios to reward concentrating blocks in the same rows."""
    counts = (board != 239).sum(axis=1).astype(np.float32)
    return float(np.sum((counts / 10.0) ** 2))


class TetrisGymEnv(BaseTetrisEnv):
    def __init__(
        self,
        *args,
        level: int = 0,
        reward_mode: str = "lines_height",
        copy_screen: bool = True,
        render_mode: str | None = None,
        **kwargs,
    ):
        self._copy_screen = copy_screen
        self._reward_mode = reward_mode
        self.level = level
        self._seed = (0, 0)
        self._current_agg_height = 0
        self._current_holes = 0
        self._current_bumpiness = 0
        self._current_row_potential = 0.0
        self._prev_board: np.ndarray | None = None
        super().__init__(*args, render_mode=render_mode, **kwargs)

    @property
    def _game_mode(self):
        return self.ram[0x00C0]

    def _sample_seed(self) -> tuple[int, int]:
        if self.deterministic:
            return (0, 0)
        return (
            int(self.np_random.integers(0, 256)),
            int(self.np_random.integers(0, 256)),
        )

    def _set_level(self) -> None:
        self.ram[0x0047] = self.level
        self.ram[0x0047 + 0x0020] = self.level

    def _set_seed(self) -> None:
        self.ram[0x0017:0x0019] = self._seed

    def _skip_start_screen(self) -> None:
        """Press and release start to skip the start screen and set starting level."""
        self._seed = self._sample_seed()
        while self._game_mode in (0, 1, 5):
            self._set_seed()
            self._frame_advance(_JOYPAD_BUTTON_MAP["start"])
            self._frame_advance(_JOYPAD_BUTTON_MAP["NOOP"])

        while self._game_mode == 2:
            self._set_seed()
            if self._b_type:
                self._frame_advance(_JOYPAD_BUTTON_MAP["right"])
            self._frame_advance(_JOYPAD_BUTTON_MAP["start"])
            self._frame_advance(_JOYPAD_BUTTON_MAP["NOOP"])

        while self._game_mode == 3:
            self._set_seed()
            self._frame_advance(_JOYPAD_BUTTON_MAP["start"])
            self._set_level()
            self._frame_advance(_JOYPAD_BUTTON_MAP["NOOP"])

    def _did_reset(self) -> None:
        """Refresh Tetris RNG seed and advance past start transition after reset."""
        self._seed = self._sample_seed()
        for _ in range(14):
            self._set_seed()
            self._frame_advance(_JOYPAD_BUTTON_MAP["start"])

        self._current_score = 0
        self._current_lines = 0
        self._current_height = 0
        self._current_agg_height = 0
        self._current_holes = 0
        self._current_bumpiness = 0
        self._current_row_potential = 0.0
        self._prev_board = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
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

    def _get_reward_survival_v1(self) -> float:
        """Shape reward using board deltas (holes, bumpiness, height), lines, and time pressure."""
        score = int(self._score)
        lines = int(self._number_of_lines)
        height = int(self._board_height)
        board = self._board

        if self._prev_board is not None and np.array_equal(board, self._prev_board):
            agg_height = self._current_agg_height
            holes = self._current_holes
            bumpiness = self._current_bumpiness
        else:
            agg_height, holes, bumpiness = _board_metrics(board)
            self._prev_board = board

        d_lines = lines - self._current_lines
        d_score = score - self._current_score
        d_agg_height = agg_height - self._current_agg_height
        d_holes = holes - self._current_holes
        d_bumpiness = bumpiness - self._current_bumpiness

        reward = -0.001
        if d_lines > 0:
            reward += float(d_lines**2) * 5.0
        if d_score > 0:
            reward += min(d_score * 0.01, 1.0)
        if d_agg_height != 0 or d_holes != 0 or d_bumpiness != 0:
            reward -= 0.05 * d_agg_height
            reward -= 0.5 * d_holes
            reward -= 0.1 * d_bumpiness
        if self._is_game_over:
            reward -= 5.0

        self._current_score = score
        self._current_lines = lines
        self._current_height = height
        self._current_agg_height = agg_height
        self._current_holes = holes
        self._current_bumpiness = bumpiness
        return reward

    def _get_reward_survival_v2(self) -> float:
        """Reward safe piece locks and lines while avoiding both stalling and fast suicide."""
        score = int(self._score)
        lines = int(self._number_of_lines)
        height = int(self._board_height)
        board = self._board
        is_init = self._prev_board is None
        board_changed = is_init or not np.array_equal(board, self._prev_board)

        reward = 0.0
        d_lines = lines - self._current_lines
        if board_changed:
            agg_height, holes, bumpiness = _board_metrics(board)
            if not is_init:
                d_agg_height = agg_height - self._current_agg_height
                d_holes = holes - self._current_holes
                d_bumpiness = bumpiness - self._current_bumpiness
                reward += 0.5
                reward -= 0.05 * d_agg_height
                reward -= 0.5 * d_holes
                reward -= 0.05 * d_bumpiness

            self._prev_board = board
            self._current_agg_height = agg_height
            self._current_holes = holes
            self._current_bumpiness = bumpiness

        if d_lines > 0:
            reward += float(d_lines**2) * 10.0
        if self._is_game_over:
            reward -= 10.0

        self._current_score = score
        self._current_lines = lines
        self._current_height = height
        return reward

    def _get_reward_survival_v3(self) -> float:
        """Reward horizontal row completion and safe locks so filling rows beats vertical stacking."""
        score = int(self._score)
        lines = int(self._number_of_lines)
        height = int(self._board_height)
        board = self._board
        is_init = self._prev_board is None
        board_changed = is_init or not np.array_equal(board, self._prev_board)

        reward = 0.0
        d_lines = lines - self._current_lines
        if board_changed:
            agg_height, holes, bumpiness = _board_metrics(board)
            row_potential = _row_completion_potential(board)
            if not is_init:
                d_row_potential = row_potential - self._current_row_potential
                d_holes = holes - self._current_holes
                d_bumpiness = bumpiness - self._current_bumpiness
                reward += 0.2
                reward += 4.0 * d_row_potential
                reward -= 0.3 * d_holes
                reward -= 0.03 * d_bumpiness

            self._prev_board = board
            self._current_agg_height = agg_height
            self._current_holes = holes
            self._current_bumpiness = bumpiness
            self._current_row_potential = row_potential

        if d_lines > 0:
            reward += float(d_lines**2) * 10.0
        if self._is_game_over:
            reward -= 5.0

        self._current_score = score
        self._current_lines = lines
        self._current_height = height
        return reward

    def _get_reward_survival_v4(self) -> float:
        """Balance horizontal row completion with stronger hole avoidance and bigger line bonuses."""
        score = int(self._score)
        lines = int(self._number_of_lines)
        height = int(self._board_height)
        board = self._board
        is_init = self._prev_board is None
        board_changed = is_init or not np.array_equal(board, self._prev_board)

        reward = 0.0
        d_lines = lines - self._current_lines
        if board_changed:
            agg_height, holes, bumpiness = _board_metrics(board)
            row_potential = _row_completion_potential(board)
            if not is_init:
                d_row_potential = row_potential - self._current_row_potential
                d_holes = holes - self._current_holes
                d_bumpiness = bumpiness - self._current_bumpiness
                reward += 0.3
                reward += 2.0 * d_row_potential
                reward -= 0.5 * d_holes
                reward -= 0.05 * d_bumpiness

            self._prev_board = board
            self._current_agg_height = agg_height
            self._current_holes = holes
            self._current_bumpiness = bumpiness
            self._current_row_potential = row_potential

        if d_lines > 0:
            reward += float(d_lines**2) * 15.0
        if self._is_game_over:
            reward -= 5.0

        self._current_score = score
        self._current_lines = lines
        self._current_height = height
        return reward

    def _get_custom_reward(self) -> float:
        """Placeholder hook for experimental custom reward shaping."""
        self._current_score = self._score
        self._current_lines = self._number_of_lines
        self._current_height = self._board_height
        return 0.0

    def _get_reward(self) -> float:
        """Return the reward for the current step according to reward_mode."""
        custom_rewards = {
            "survival_v1": self._get_reward_survival_v1,
            "survival_v2": self._get_reward_survival_v2,
            "survival_v3": self._get_reward_survival_v3,
            "survival_v4": self._get_reward_survival_v4,
            "custom": self._get_custom_reward,
        }
        if self._reward_mode in custom_rewards:
            return custom_rewards[self._reward_mode]()
        return super()._get_reward()


gym.envs.registration.register(
    id="TetrisA-v4",
    entry_point="rl.environments.tetris:TetrisGymEnv",
    nondeterministic=True,
)


class FrameSkip(gym.Wrapper):
    """Repeat each action for `skip` steps, summing rewards and stopping early on done."""

    def __init__(self, env: gym.Env, skip: int = 4, copy_obs: bool = False):
        if skip < 1:
            raise ValueError(f"skip must be >= 1, got {skip}")
        super().__init__(env)
        self.skip = skip
        self._copy_obs = copy_obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self._copy_obs:
            obs = obs.copy()
        return obs, info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        obs = None
        info = {}
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        if self._copy_obs and obs is not None:
            obs = obs.copy()
        return obs, total_reward, terminated, truncated, info


class Tetris(Environment):
    @staticmethod
    def make_env(
        level: int = 18,
        reward_mode: str = "lines_height",
        frame_skip: int = 1,
        copy_screen: bool = True,
        render_mode: str | None = None,
    ):
        if reward_mode not in REWARD_MODES:
            valid = ", ".join(sorted(REWARD_MODES))
            raise ValueError(f"Unknown reward_mode {reward_mode!r}. Valid: {valid}")
        env = gym.make(
            "TetrisA-v4",
            level=level,
            reward_mode=reward_mode,
            copy_screen=copy_screen and frame_skip == 1,
            render_mode=render_mode,
            disable_env_checker=copy_screen and frame_skip > 1,
            **REWARD_MODES[reward_mode],
        )
        env = JoypadSpace(env, actions.SIMPLE_MOVEMENT)
        if frame_skip > 1:
            env = FrameSkip(env, skip=frame_skip, copy_obs=copy_screen)
        return env

    @staticmethod
    def make_vector_env(
        num_envs: int,
        level: int = 18,
        reward_mode: str = "lines_height",
        frame_skip: int = 1,
        max_steps: int | None = None,
        shared_memory: bool = True,
    ) -> gym.vector.AsyncVectorEnv:
        """Create an AsyncVectorEnv running `num_envs` independent Tetris instances."""
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")

        def _make_one():
            env = Tetris.make_env(
                level=level,
                reward_mode=reward_mode,
                frame_skip=frame_skip,
                copy_screen=True,
                render_mode=None,
            )
            if max_steps is not None:
                env = gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)
            return env

        return gym.vector.AsyncVectorEnv(
            [_make_one for _ in range(num_envs)],
            shared_memory=shared_memory,
            autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
        )

    @staticmethod
    def solve_condition(_: EpisodeResults):
        return None
