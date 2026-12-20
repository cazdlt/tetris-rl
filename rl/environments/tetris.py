import gymnasium as gym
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


class TetrisGymEnv(BaseTetrisEnv):
    def __init__(
        self,
        *args,
        level: int = 0,
        copy_screen: bool = True,
        render_mode: str | None = None,
        **kwargs,
    ):
        self._copy_screen = copy_screen
        self.level = level
        self._seed = (0, 0)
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
        render_mode: str | None = None,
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
