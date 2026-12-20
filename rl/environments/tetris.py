from dataclasses import dataclass
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
from gym_tetris import TetrisEnv as BaseTetrisEnv
from gym_tetris import actions
from nes_py.wrappers import JoypadSpace

from .environment import Environment

if TYPE_CHECKING:
    from rl.experiment import EpisodeResults

_EMPTY_TILE = 239


@dataclass(frozen=True)
class SurvivalRewardConfig:
    """Weights defining a RAM-based shaped Tetris reward variant."""

    line_weight: float
    game_over_penalty: float
    lock_bonus: float = 0.0
    time_penalty: float = 0.0
    score_weight: float = 0.0
    score_cap: float = 0.0
    agg_height_weight: float = 0.0
    holes_weight: float = 0.0
    bumpiness_weight: float = 0.0
    row_potential_weight: float = 0.0


SURVIVAL_REWARD_CONFIGS: dict[str, SurvivalRewardConfig] = {
    "survival_v1": SurvivalRewardConfig(
        line_weight=5.0,
        game_over_penalty=5.0,
        time_penalty=-0.001,
        score_weight=0.01,
        score_cap=1.0,
        agg_height_weight=0.05,
        holes_weight=0.5,
        bumpiness_weight=0.1,
    ),
    "survival_v2": SurvivalRewardConfig(
        line_weight=10.0,
        game_over_penalty=10.0,
        lock_bonus=0.5,
        agg_height_weight=0.05,
        holes_weight=0.5,
        bumpiness_weight=0.05,
    ),
    "survival_v3": SurvivalRewardConfig(
        line_weight=10.0,
        game_over_penalty=5.0,
        lock_bonus=0.2,
        holes_weight=0.3,
        bumpiness_weight=0.03,
        row_potential_weight=4.0,
    ),
    "survival_v4": SurvivalRewardConfig(
        line_weight=15.0,
        game_over_penalty=5.0,
        lock_bonus=0.3,
        holes_weight=0.5,
        bumpiness_weight=0.05,
        row_potential_weight=2.0,
    ),
    "survival_v5": SurvivalRewardConfig(
        line_weight=10.0,
        game_over_penalty=5.0,
        lock_bonus=0.2,
        holes_weight=0.4,
        bumpiness_weight=0.03,
        row_potential_weight=4.0,
    ),
}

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
    "survival_v5": {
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
    occupied = board != _EMPTY_TILE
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
    counts = (board != _EMPTY_TILE).sum(axis=1).astype(np.float32)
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
        self._pending_lines = 0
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
        self._set_seed()
        for _ in range(14):
            self._frame_advance(_JOYPAD_BUTTON_MAP["start"])

        self._current_score = 0
        self._current_lines = 0
        self._current_height = 0
        self._current_agg_height = 0
        self._current_holes = 0
        self._current_bumpiness = 0
        self._current_row_potential = 0.0
        self._pending_lines = 0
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

    def _compute_survival_reward(self, cfg: SurvivalRewardConfig) -> float:
        """Compute shaped reward atomically on piece locks, avoiding line-clear animation artifacts."""
        score = int(self._score)
        lines = int(self._number_of_lines)
        height = int(self._board_height)
        board = self._board
        is_init = self._prev_board is None

        reward = cfg.time_penalty
        d_lines = lines - self._current_lines
        if d_lines > 0:
            uncounted_lines = max(0, d_lines - self._pending_lines)
            self._pending_lines = max(0, self._pending_lines - d_lines)
            if uncounted_lines > 0:
                reward += float(uncounted_lines**2) * cfg.line_weight

        if cfg.score_weight > 0.0:
            d_score = score - self._current_score
            if d_score > 0:
                reward += min(d_score * cfg.score_weight, cfg.score_cap)

        # Ignore intermediate NES row-clear animation frames until number_of_lines updates.
        board_changed = self._pending_lines == 0 and (
            is_init or not np.array_equal(board, self._prev_board)
        )
        if board_changed:
            full_rows = (board != _EMPTY_TILE).all(axis=1)
            n_full = int(full_rows.sum())
            if n_full > 0:
                cleared_board = np.vstack(
                    [
                        np.full(
                            (n_full, board.shape[1]), _EMPTY_TILE, dtype=board.dtype
                        ),
                        board[~full_rows],
                    ]
                )
            else:
                cleared_board = board

            agg_height, holes, bumpiness = _board_metrics(cleared_board)
            row_potential = (
                _row_completion_potential(cleared_board)
                if cfg.row_potential_weight != 0.0
                else 0.0
            )
            if not is_init:
                d_agg_height = agg_height - self._current_agg_height
                d_holes = holes - self._current_holes
                d_bumpiness = bumpiness - self._current_bumpiness
                d_row_potential = row_potential - self._current_row_potential
                reward += cfg.lock_bonus
                reward += cfg.row_potential_weight * d_row_potential
                reward -= cfg.agg_height_weight * d_agg_height
                reward -= cfg.holes_weight * d_holes
                reward -= cfg.bumpiness_weight * d_bumpiness
                if n_full > 0:
                    reward += float(n_full**2) * cfg.line_weight
                    self._pending_lines += n_full

            self._prev_board = cleared_board
            self._current_agg_height = agg_height
            self._current_holes = holes
            self._current_bumpiness = bumpiness
            self._current_row_potential = row_potential

        if self._is_game_over:
            reward -= cfg.game_over_penalty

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
        cfg = SURVIVAL_REWARD_CONFIGS.get(self._reward_mode)
        if cfg is not None:
            return self._compute_survival_reward(cfg)
        if self._reward_mode == "custom":
            return self._get_custom_reward()
        return super()._get_reward()


gym.envs.registration.register(
    id="TetrisA-v4",
    entry_point="rl.environments.tetris:TetrisGymEnv",
    nondeterministic=True,
)


class FrameSkip(gym.Wrapper):
    """Repeat each action for `skip` steps, summing rewards and stopping early on done.

    When `tap_release=True`, non-hold actions (e.g. rotate/left/right) are sent on the
    first frame and followed by `noop_action` on remaining frames so NES edge-triggered
    buttons and DAS behave deterministically on every decision step.
    """

    def __init__(
        self,
        env: gym.Env,
        skip: int = 4,
        copy_obs: bool = False,
        tap_release: bool = False,
        hold_actions: tuple[int, ...] = (),
        noop_action: int = 0,
    ):
        if skip < 1:
            raise ValueError(f"skip must be >= 1, got {skip}")
        super().__init__(env)
        self.skip = skip
        self._copy_obs = copy_obs
        self._tap_release = tap_release
        self._hold_actions = frozenset(hold_actions)
        self._noop_action = noop_action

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
        release_rest = self._tap_release and int(action) not in self._hold_actions
        for i in range(self.skip):
            step_action = self._noop_action if (release_rest and i > 0) else action
            obs, reward, terminated, truncated, info = self.env.step(step_action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        if self._copy_obs and obs is not None:
            obs = obs.copy()
        return obs, total_reward, terminated, truncated, info


_SIMPLE_MOVEMENT_HOLD_ACTIONS = (actions.SIMPLE_MOVEMENT.index(["down"]),)
_SIMPLE_MOVEMENT_NOOP_ACTION = actions.SIMPLE_MOVEMENT.index(["NOOP"])


class Tetris(Environment):
    @staticmethod
    def make_env(
        *,
        level: int = 18,
        reward_mode: str = "lines_height",
        frame_skip: int = 1,
        tap_release: bool = False,
        copy_screen: bool = True,
        render_mode: str | None = None,
        **kwargs,
    ):
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected keyword arguments: {unexpected}")
        if reward_mode not in REWARD_MODES:
            valid = ", ".join(sorted(REWARD_MODES))
            raise ValueError(f"Unknown reward_mode {reward_mode!r}. Valid: {valid}")
        if tap_release and frame_skip < 2:
            raise ValueError(
                f"tap_release requires frame_skip >= 2, got frame_skip={frame_skip}"
            )
        inner_copy_screen = copy_screen and frame_skip == 1
        env = gym.make(
            "TetrisA-v4",
            level=level,
            reward_mode=reward_mode,
            copy_screen=inner_copy_screen,
            render_mode=render_mode,
            disable_env_checker=not inner_copy_screen,
            **REWARD_MODES[reward_mode],
        )
        env = JoypadSpace(env, actions.SIMPLE_MOVEMENT)
        if frame_skip > 1:
            env = FrameSkip(
                env,
                skip=frame_skip,
                copy_obs=copy_screen,
                tap_release=tap_release,
                hold_actions=_SIMPLE_MOVEMENT_HOLD_ACTIONS,
                noop_action=_SIMPLE_MOVEMENT_NOOP_ACTION,
            )
        return env

    @staticmethod
    def make_vector_env(
        num_envs: int,
        level: int = 18,
        reward_mode: str = "lines_height",
        frame_skip: int = 1,
        tap_release: bool = False,
        max_steps: int | None = None,
        shared_memory: bool = True,
    ) -> gym.vector.AsyncVectorEnv:
        """Create an AsyncVectorEnv running `num_envs` independent Tetris instances."""
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if tap_release and frame_skip < 2:
            raise ValueError(
                f"tap_release requires frame_skip >= 2, got frame_skip={frame_skip}"
            )

        def _make_one():
            env = Tetris.make_env(
                level=level,
                reward_mode=reward_mode,
                frame_skip=frame_skip,
                tap_release=tap_release,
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
    def solve_condition(result: "EpisodeResults") -> bool | None:
        return None
