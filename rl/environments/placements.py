"""NES Tetris placement enumeration (BFS with tucks/spins) and closed-loop executor."""

import heapq
import importlib
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .tetris import _EMPTY_TILE, Tetris

_tetris_rs: Any
try:
    _tetris_rs = importlib.import_module("tetris_rs")
except ImportError:
    _tetris_rs = None

BOARD_ROWS = 20
BOARD_COLS = 10
NUM_PIECE_TYPES = 7

# Exact (dr, dc) offsets relative to NES RAM (y=0x0061, x=0x0060) for all 19 orientations
# in gym_tetris._PIECE_ORIENTATION_TABLE:
# ['Tu','Tr','Td','Tl','Jl','Ju','Jr','Jd','Zh','Zv','O','Sh','Sv','Lr','Ld','Ll','Lu','Iv','Ih']
PIECE_OFFSETS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((-1, 0), (0, -1), (0, 0), (0, 1)),  # 0: Tu
    ((-1, 0), (0, 0), (0, 1), (1, 0)),  # 1: Tr
    ((0, -1), (0, 0), (0, 1), (1, 0)),  # 2: Td (spawn)
    ((-1, 0), (0, -1), (0, 0), (1, 0)),  # 3: Tl
    ((-1, 0), (0, 0), (1, -1), (1, 0)),  # 4: Jl
    ((-1, -1), (0, -1), (0, 0), (0, 1)),  # 5: Ju
    ((-1, 0), (-1, 1), (0, 0), (1, 0)),  # 6: Jr
    ((0, -1), (0, 0), (0, 1), (1, 1)),  # 7: Jd (spawn)
    ((0, -1), (0, 0), (1, 0), (1, 1)),  # 8: Zh (spawn)
    ((-1, 1), (0, 0), (0, 1), (1, 0)),  # 9: Zv
    ((0, -1), (0, 0), (1, -1), (1, 0)),  # 10: O (spawn)
    ((0, 0), (0, 1), (1, -1), (1, 0)),  # 11: Sh (spawn)
    ((-1, 0), (0, 0), (0, 1), (1, 1)),  # 12: Sv
    ((-1, 0), (0, 0), (1, 0), (1, 1)),  # 13: Lr
    ((0, -1), (0, 0), (0, 1), (1, -1)),  # 14: Ld (spawn)
    ((-1, -1), (-1, 0), (0, 0), (1, 0)),  # 15: Ll
    ((-1, 1), (0, -1), (0, 0), (0, 1)),  # 16: Lu
    ((-2, 0), (-1, 0), (0, 0), (1, 0)),  # 17: Iv
    ((0, -2), (0, -1), (0, 0), (0, 1)),  # 18: Ih (spawn)
)

# Exact NES A (clockwise) and B (counter-clockwise) orientation transitions.
ROTATE_A: tuple[int, ...] = (
    1,
    2,
    3,
    0,  # T: Tu->Tr->Td->Tl->Tu
    5,
    6,
    7,
    4,  # J: Jl->Ju->Jr->Jd->Jl
    9,
    8,  # Z
    10,  # O
    12,
    11,  # S
    14,
    15,
    16,
    13,  # L: Lr->Ld->Ll->Lu->Lr
    18,
    17,  # I
)
ROTATE_B: tuple[int, ...] = (
    3,
    0,
    1,
    2,  # T
    7,
    4,
    5,
    6,  # J
    9,
    8,  # Z
    10,  # O
    12,
    11,  # S
    16,
    13,
    14,
    15,  # L
    18,
    17,  # I
)

# Map each of the 19 orientation indices to piece family 0..6 (T, J, Z, O, S, L, I).
ORIENTATION_TO_PIECE_TYPE: tuple[int, ...] = (
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    2,
    2,
    3,
    4,
    4,
    5,
    5,
    5,
    5,
    6,
    6,
)

# Spawn orientation index for each piece family 0..6 (Td, Jd, Zh, O, Sh, Ld, Ih).
SPAWN_ORIENTATIONS: tuple[int, ...] = (2, 7, 8, 10, 11, 14, 18)
_NES_LINE_SCORES: tuple[int, ...] = (0, 40, 100, 300, 1200)
_LINE_REWARD_BASES: dict[str, tuple[float, ...]] = {
    "quadratic": (0.0, 1.0, 4.0, 9.0, 16.0),
    "nes": (0.0, 1.0, 2.5, 7.5, 30.0),
}


def compute_line_reward(
    d_lines: int,
    *,
    line_weight: float = 1.0,
    reward_mode: str = "quadratic",
    level: int = 0,
) -> float:
    """Compute line-clear reward from `d_lines` (0..4) using quadratic, NES ratio, or level-scaled NES score."""
    clamped = max(0, min(d_lines, 4))
    if reward_mode == "nes_score":
        return line_weight * (_NES_LINE_SCORES[clamped] * (level + 1)) / 1000.0
    base = _LINE_REWARD_BASES.get(reward_mode)
    if base is None:
        valid = ", ".join(sorted([*_LINE_REWARD_BASES, "nes_score"]))
        raise ValueError(f"Unknown reward_mode {reward_mode!r}. Valid: {valid}")
    return line_weight * base[clamped]


# SIMPLE_MOVEMENT action indices: ['NOOP', 'A', 'B', 'right', 'left', 'down']
_ACT_NOOP = 0
_ACT_A = 1
_ACT_B = 2
_ACT_RIGHT = 3
_ACT_LEFT = 4
_ACT_DOWN = 5

# NES NTSC frames per 1-row gravity drop by level (0..29+).
_NES_GRAVITY_FRAMES: tuple[int, ...] = (
    48,
    43,
    38,
    33,
    28,
    23,
    18,
    13,
    8,
    6,
    5,
    5,
    5,
    4,
    4,
    4,
    3,
    3,
    3,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    1,
)


@dataclass(frozen=True)
class Placement:
    """A reachable final piece placement with its resulting cleared board and waypoints."""

    board: np.ndarray  # (20, 10) uint8 binary board AFTER clearing full lines
    lines_cleared: int
    target_x: int
    target_y: int
    target_ori: int
    waypoints: tuple[
        tuple[int, int, int], ...
    ]  # (x, y, ori) path from spawn to landing


def gravity_frames_for_level(level: int) -> int:
    """Return NES NTSC frames per row drop for a given level."""
    idx = max(0, min(level, len(_NES_GRAVITY_FRAMES) - 1))
    return _NES_GRAVITY_FRAMES[idx]


def nes_level_for_lines(start_level: int, lines: int) -> int:
    """Return current NES NTSC Tetris level given `start_level` and cleared `lines`."""
    first_transition = min(start_level * 10 + 10, max(100, start_level * 10 - 50))
    if lines < first_transition:
        return start_level
    return start_level + 1 + (lines - first_transition) // 10


def is_valid_pose(board: np.ndarray, x: int, y: int, ori: int) -> bool:
    """Check whether piece orientation `ori` at `(x, y)` fits within bounds and empty cells."""
    for dr, dc in PIECE_OFFSETS[ori]:
        r = y + dr
        c = x + dc
        if c < 0 or c >= BOARD_COLS or r >= BOARD_ROWS:
            return False
        if r >= 0 and board[r, c] != 0:
            return False
    return True


def apply_placement(
    board: np.ndarray, x: int, y: int, ori: int
) -> tuple[np.ndarray, int]:
    """Place piece at `(x, y, ori)` on binary board, clear full rows, and return `(new_board, lines)`."""
    out = board.copy()
    for dr, dc in PIECE_OFFSETS[ori]:
        r = y + dr
        c = x + dc
        if 0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS:
            out[r, c] = 1
    full_rows = out.all(axis=1)
    n_lines = int(full_rows.sum())
    if n_lines > 0:
        cleared = np.zeros_like(out)
        cleared[n_lines:] = out[~full_rows]
        out = cleared
    return out, n_lines


def _extract_waypoints(
    parent: dict[tuple[int, int, int], tuple[int, int, int] | None],
    goal: tuple[int, int, int],
) -> tuple[tuple[int, int, int], ...]:
    """Reconstruct compressed waypoints (direction-change / tuck points) from spawn to goal."""
    full_path: list[tuple[int, int, int]] = []
    cur: tuple[int, int, int] | None = goal
    while cur is not None:
        full_path.append(cur)
        cur = parent[cur]
    full_path.reverse()
    if len(full_path) <= 2:
        return tuple(full_path[1:])

    # Keep points where movement transitions between drop, lateral slide, or rotation
    # so the closed-loop executor preserves exact move-before-rotate / tuck ordering.
    waypoints: list[tuple[int, int, int]] = []
    for i in range(1, len(full_path) - 1):
        _px, py, pori = full_path[i - 1]
        cx, cy, cori = full_path[i]
        _nx, ny, nori = full_path[i + 1]
        prev_kind = 0 if py != cy else (1 if pori != cori else 2)
        next_kind = 0 if cy != ny else (1 if cori != nori else 2)
        if prev_kind != next_kind:
            waypoints.append((cx, cy, cori))
    waypoints.append(full_path[-1])
    return tuple(waypoints)


def enumerate_placements(
    board: np.ndarray,
    spawn_ori: int,
    *,
    spawn_x: int = 5,
    spawn_y: int = 0,
    gravity_frames: int | None = None,
    max_moves_per_drop: int | None = None,
    include_waypoints: bool = True,
    use_rust: bool = True,
) -> list[Placement]:
    """Enumerate all reachable landing placements (supports tucks and spins).

    Args:
        board: (20, 10) binary uint8 board (0=empty, 1=occupied).
        spawn_ori: NES orientation index (0..18) of the active piece.
        spawn_x: Spawn column (default 5).
        spawn_y: Spawn row (default 0).
        gravity_frames: NES NTSC frames per gravity row drop (e.g. 6 for lvl 9, 3 for
            lvl 18, 2 for lvl 19-28, 1 for lvl 29+). Models exact 30 Hz tapping/rolling
            (2 frames per lateral/rotation move, carrying release cooldown across rows).
        max_moves_per_drop: Legacy fallback when `gravity_frames` is None; converted via
            `gravity_frames = max_moves_per_drop * 2`. If both are None, disables gravity
            pruning (full geometric reachability).
        include_waypoints: Whether to compute compressed closed-loop waypoints (False
            skips waypoint construction for faster simulation).
        use_rust: Use compiled `tetris_rs` bitboard extension when available.
    """
    if use_rust and _tetris_rs is not None:
        boards_arr, lines_arr, targets, waypoints_list = (
            _tetris_rs.enumerate_placements_rs(
                np.ascontiguousarray(board, dtype=np.uint8),
                int(spawn_ori),
                int(spawn_x),
                int(spawn_y),
                gravity_frames,
                max_moves_per_drop,
                include_waypoints,
            )
        )
        if include_waypoints and waypoints_list is not None:
            return [
                Placement(
                    board=boards_arr[i],
                    lines_cleared=int(lines_arr[i]),
                    target_x=int(targets[i][0]),
                    target_y=int(targets[i][1]),
                    target_ori=int(targets[i][2]),
                    waypoints=tuple(
                        (int(wx), int(wy), int(wo)) for wx, wy, wo in waypoints_list[i]
                    ),
                )
                for i in range(len(targets))
            ]
        return [
            Placement(
                board=boards_arr[i],
                lines_cleared=int(lines_arr[i]),
                target_x=int(targets[i][0]),
                target_y=int(targets[i][1]),
                target_ori=int(targets[i][2]),
                waypoints=(),
            )
            for i in range(len(targets))
        ]

    start = (spawn_x, spawn_y, spawn_ori)
    if not is_valid_pose(board, spawn_x, spawn_y, spawn_ori):
        return []

    if gravity_frames is None and max_moves_per_drop is not None:
        gravity_frames = max(1, max_moves_per_drop * 2)

    parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start: None}
    landings: list[tuple[int, int, int]] = []

    if gravity_frames is None:
        queue: deque[tuple[int, int, int]] = deque([start])
        while queue:
            x, y, ori = queue.popleft()
            can_drop = is_valid_pose(board, x, y + 1, ori)
            if not can_drop:
                landings.append((x, y, ori))
            for nx, ny, nori in (
                (x - 1, y, ori),
                (x + 1, y, ori),
                (x, y, ROTATE_A[ori]),
                (x, y, ROTATE_B[ori]),
            ):
                if nori == ori and nx == x:
                    continue
                nxt = (nx, ny, nori)
                if nxt not in parent and is_valid_pose(board, nx, ny, nori):
                    parent[nxt] = (x, y, ori)
                    queue.append(nxt)
            if can_drop:
                nxt = (x, y + 1, ori)
                if nxt not in parent:
                    parent[nxt] = (x, y, ori)
                    queue.append(nxt)
    else:
        # Exact 30 Hz frame-clock search: start_t=1 matches NES spawn-frame gravity phase,
        # each tap/rotation costs 2 frames (ON + OFF), and dropping advances t to at least
        # row_end (carrying any 1-frame release cooldown into the next row).
        best_t: dict[tuple[int, int, int], int] = {start: 1}
        heap: list[tuple[int, int, int, int]] = [(1, spawn_x, spawn_y, spawn_ori)]
        inf = 1_000_000
        while heap:
            t, x, y, ori = heapq.heappop(heap)
            if t > best_t[(x, y, ori)]:
                continue
            row_end = (y - spawn_y + 1) * gravity_frames
            can_drop = is_valid_pose(board, x, y + 1, ori)
            if not can_drop:
                landings.append((x, y, ori))
            limit = row_end - (1 if not can_drop else 0)
            if t < limit:
                nt = t + 2
                for nx, ny, nori in (
                    (x - 1, y, ori),
                    (x + 1, y, ori),
                    (x, y, ROTATE_A[ori]),
                    (x, y, ROTATE_B[ori]),
                ):
                    if nori == ori and nx == x:
                        continue
                    nxt = (nx, ny, nori)
                    if nt < best_t.get(nxt, inf) and is_valid_pose(board, nx, ny, nori):
                        best_t[nxt] = nt
                        parent[nxt] = (x, y, ori)
                        heapq.heappush(heap, (nt, nx, ny, nori))
            if can_drop:
                nt = max(row_end, t)
                nxt = (x, y + 1, ori)
                if nt < best_t.get(nxt, inf):
                    best_t[nxt] = nt
                    parent[nxt] = (x, y, ori)
                    heapq.heappush(heap, (nt, x, y + 1, ori))

    # Deduplicate resulting afterstates, keeping shortest waypoint path.
    unique: dict[tuple[bytes, int], Placement] = {}
    for x, y, ori in landings:
        after_board, lines = apply_placement(board, x, y, ori)
        key = (after_board.tobytes(), lines)
        if key not in unique:
            unique[key] = Placement(
                board=after_board,
                lines_cleared=lines,
                target_x=x,
                target_y=y,
                target_ori=ori,
                waypoints=_extract_waypoints(parent, (x, y, ori)),
            )

    return list(unique.values())


class TetrisPlacementEnv:
    """High-level placement environment wrapping real NES Tetris via closed-loop execution."""

    def __init__(
        self,
        level: int = 9,
        *,
        line_weight: float = 1.0,
        reward_mode: str = "quadratic",
        survival_bonus: float = 0.1,
        game_over_penalty: float = 5.0,
        render_mode: str | None = None,
        max_pieces: int = 1_000,
        max_lines: int | None = None,
    ):
        self.level = level
        self.line_weight = line_weight
        self.reward_mode = reward_mode
        self.survival_bonus = survival_bonus
        self.game_over_penalty = game_over_penalty
        self.max_pieces = max_pieces
        self.max_lines = max_lines
        self.env = Tetris.make_env(
            level=level,
            reward_mode="lines",
            frame_skip=1,
            tap_release=False,
            copy_screen=False,
            render_mode=render_mode,
        )
        self._base = self.env.unwrapped
        self._render = render_mode == "human"
        self._current_level = level
        self._gravity_frames = gravity_frames_for_level(level)
        self._max_moves_per_drop = max(1, self._gravity_frames // 2)
        self._last_action = _ACT_NOOP
        self._pieces_placed = 0
        self._total_lines = 0
        self._total_score = 0

    def _sync_level(self) -> int:
        cur_level = max(self.level, int(self._base.ram[0x0044]))
        self._current_level = cur_level
        self._gravity_frames = gravity_frames_for_level(cur_level)
        self._max_moves_per_drop = max(1, self._gravity_frames // 2)
        return cur_level

    def _binary_board(self) -> np.ndarray:
        return (self._base._board != _EMPTY_TILE).astype(np.uint8)

    def _piece_state(self) -> tuple[int, int, int, int]:
        """Return (x, y, ori, play_state) directly from NES RAM."""
        ram = self._base.ram
        return (
            int(ram[0x0060]),
            int(ram[0x0061]),
            int(ram[0x0042]),
            int(ram[0x0048]),
        )

    def _next_piece_type(self) -> int:
        next_ori = int(self._base.ram[0x00BF])
        if 0 <= next_ori < len(ORIENTATION_TO_PIECE_TYPE):
            return ORIENTATION_TO_PIECE_TYPE[next_ori]
        return 0

    def _step_nes(self, action: int) -> tuple[bool, dict]:
        if self._render:
            self.env.render()
        # Explicit release frame when repeating an edge-triggered/DAS tap button at 60 Hz.
        if (
            action in (_ACT_A, _ACT_B, _ACT_LEFT, _ACT_RIGHT)
            and action == self._last_action
        ):
            send_action = _ACT_NOOP
        else:
            send_action = action
        self._last_action = send_action
        _, _, terminated, _, info = self.env.step(send_action)
        return bool(terminated), info

    def _wait_for_active_piece(self, max_steps: int = 120) -> tuple[bool, dict]:
        """Advance NOOP frames until a new piece has spawned and is active, or game over."""
        info: dict = {}
        for _ in range(max_steps):
            x, y, ori, play_state = self._piece_state()
            if play_state == 1 and x == 5 and y <= 1 and 0 <= ori < len(PIECE_OFFSETS):
                return False, info
            terminated, info = self._step_nes(_ACT_NOOP)
            if terminated:
                return True, info
        return bool(self._base._is_game_over), info

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, int, list[Placement]]:
        """Reset NES Tetris and return `(board, next_piece_type, legal_placements)`."""
        self.env.reset(seed=seed)
        self._pieces_placed = 0
        self._total_lines = 0
        self._total_score = 0
        self._last_action = _ACT_NOOP
        self._sync_level()
        self._wait_for_active_piece()
        return self.get_state()

    def get_state(self) -> tuple[np.ndarray, int, list[Placement]]:
        """Return `(binary_board, next_piece_type, legal_placements)` for current active piece."""
        board = self._binary_board()
        x, y, ori, _ = self._piece_state()
        next_type = self._next_piece_type()
        if not (0 <= ori < len(PIECE_OFFSETS)):
            return board, next_type, []
        placements = enumerate_placements(
            board,
            ori,
            spawn_x=x,
            spawn_y=y,
            gravity_frames=self._gravity_frames,
        )
        return board, next_type, placements

    @staticmethod
    def _choose_rotation_action(cur_ori: int, target_ori: int) -> int:
        if ROTATE_A[cur_ori] == target_ori:
            return _ACT_A
        if ROTATE_B[cur_ori] == target_ori:
            return _ACT_B
        return _ACT_A

    def step(
        self, placement: Placement
    ) -> tuple[np.ndarray, int, list[Placement], float, bool, bool, dict]:
        """Execute `placement` closed-loop on NES Tetris until piece locks and next piece spawns."""
        prev_lines = int(self._base._number_of_lines)
        wp_idx = 0
        waypoints = placement.waypoints
        terminated = False
        info: dict = {}

        # Closed-loop waypoint follower while current piece is active (play_state == 1).
        # Track frames spent on current row `y` (observable from pixels) to compensate
        # for 1-frame NES input latency right before a gravity tick.
        prev_y: int | None = None
        frames_on_row = 0
        for _ in range(600):
            x, y, ori, play_state = self._piece_state()
            if play_state != 1:
                break
            if y != prev_y:
                prev_y = y
                frames_on_row = 0
            else:
                frames_on_row += 1
            eff_y = y + (1 if frames_on_row + 1 >= self._gravity_frames else 0)

            # Advance past already-satisfied waypoints
            while wp_idx < len(waypoints):
                wx, wy, wori = waypoints[wp_idx]
                if x == wx and ori == wori and eff_y >= wy:
                    wp_idx += 1
                else:
                    break

            if wp_idx < len(waypoints):
                wx, wy, wori = waypoints[wp_idx]
                if ori != wori:
                    action = self._choose_rotation_action(ori, wori)
                elif x < wx:
                    action = _ACT_RIGHT
                elif x > wx:
                    action = _ACT_LEFT
                elif wp_idx < len(waypoints) - 1:
                    # Wait for natural gravity before an upcoming tuck/spin;
                    # holding DOWN would soft-drop lock on contact.
                    action = _ACT_NOOP
                else:
                    action = _ACT_DOWN
            else:
                # Final pose reached: soft-drop to lock.
                action = _ACT_DOWN

            terminated, info = self._step_nes(action)
            if terminated:
                break

        # Advance through lock / line-clear animation until next piece is controllable.
        if not terminated:
            terminated, wait_info = self._wait_for_active_piece()
            if wait_info:
                info = wait_info

        new_lines = int(self._base._number_of_lines)
        d_lines = max(0, new_lines - prev_lines)
        self._pieces_placed += 1
        self._total_lines = new_lines
        self._total_score = int(self._base._score)
        prev_level = self._current_level
        cur_level = self._sync_level()

        truncated = (not terminated) and (
            self._pieces_placed >= self.max_pieces
            or (self.max_lines is not None and self._total_lines >= self.max_lines)
        )

        reward = self.survival_bonus + compute_line_reward(
            d_lines,
            line_weight=self.line_weight,
            reward_mode=self.reward_mode,
            level=prev_level,
        )
        if terminated:
            reward -= self.game_over_penalty

        if terminated or truncated:
            board = self._binary_board()
            next_type = self._next_piece_type()
            next_placements: list[Placement] = []
        else:
            board, next_type, next_placements = self.get_state()
            if not next_placements:
                # Spawn collision / unreachable top-out.
                terminated = True
                reward -= self.game_over_penalty

        step_info = {
            "lines": self._total_lines,
            "d_lines": d_lines,
            "score": self._total_score,
            "pieces": self._pieces_placed,
            "current_level": cur_level,
            "gravity_frames": self._gravity_frames,
            "max_moves_per_drop": self._max_moves_per_drop,
            "actual_board": board,
            **info,
        }
        return (
            board,
            next_type,
            next_placements,
            reward,
            terminated,
            truncated,
            step_info,
        )

    def close(self) -> None:
        self.env.close()


class PlacementEnv(Protocol):
    game_over_penalty: float

    def reset(
        self, seed: int | None = None
    ) -> tuple[np.ndarray, int, list[Placement]]: ...

    def step(
        self, placement: Placement
    ) -> tuple[np.ndarray, int, list[Placement], float, bool, bool, dict]: ...

    def close(self) -> None: ...


class SimTetrisPlacementEnv:
    """Fast 1:1 NumPy placement simulator sharing exact NES piece geometry, BFS, and 1-reroll RNG."""

    def __init__(
        self,
        level: int = 9,
        *,
        line_weight: float = 1.0,
        reward_mode: str = "quadratic",
        survival_bonus: float = 0.1,
        game_over_penalty: float = 5.0,
        max_pieces: int = 1_000,
        max_lines: int | None = None,
    ):
        self.level = level
        self.line_weight = line_weight
        self.reward_mode = reward_mode
        self.survival_bonus = survival_bonus
        self.game_over_penalty = game_over_penalty
        self.max_pieces = max_pieces
        self.max_lines = max_lines
        self._ep_start_level = level
        self._ep_max_lines = max_lines
        self._current_level = level
        self._gravity_frames = gravity_frames_for_level(level)
        self._max_moves_per_drop = max(1, self._gravity_frames // 2)
        self._rng = np.random.default_rng()
        self._board = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=np.uint8)
        self._cur_type = 0
        self._next_type = 0
        self._pieces_placed = 0
        self._total_lines = 0
        self._total_score = 0

    def _sample_piece_type(self, prev_type: int | None) -> int:
        """NES Tetris 1-reroll piece generator: uniform in 0..6, reroll once on repeat."""
        piece = int(self._rng.integers(0, NUM_PIECE_TYPES))
        if prev_type is not None and piece == prev_type:
            piece = int(self._rng.integers(0, NUM_PIECE_TYPES))
        return piece

    def reset(
        self,
        seed: int | None = None,
        *,
        level: int | None = None,
        max_lines: int | None = None,
    ) -> tuple[np.ndarray, int, list[Placement]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._ep_start_level = self.level if level is None else level
        self._ep_max_lines = self.max_lines if max_lines is None else max_lines
        self._board = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=np.uint8)
        self._pieces_placed = 0
        self._total_lines = 0
        self._total_score = 0
        self._current_level = self._ep_start_level
        self._gravity_frames = gravity_frames_for_level(self._ep_start_level)
        self._max_moves_per_drop = max(1, self._gravity_frames // 2)
        self._cur_type = self._sample_piece_type(None)
        self._next_type = self._sample_piece_type(self._cur_type)
        return self.get_state()

    def get_state(self) -> tuple[np.ndarray, int, list[Placement]]:
        cur_ori = SPAWN_ORIENTATIONS[self._cur_type]
        placements = enumerate_placements(
            self._board,
            cur_ori,
            spawn_x=5,
            spawn_y=0,
            gravity_frames=self._gravity_frames,
            include_waypoints=False,
        )
        return self._board, self._next_type, placements

    def step(
        self, placement: Placement
    ) -> tuple[np.ndarray, int, list[Placement], float, bool, bool, dict]:
        d_lines = placement.lines_cleared
        self._board = placement.board
        self._pieces_placed += 1
        self._total_lines += d_lines
        prev_level = self._current_level
        self._total_score += _NES_LINE_SCORES[min(d_lines, 4)] * (prev_level + 1)
        self._current_level = nes_level_for_lines(
            self._ep_start_level, self._total_lines
        )
        self._gravity_frames = gravity_frames_for_level(self._current_level)
        self._max_moves_per_drop = max(1, self._gravity_frames // 2)

        self._cur_type = self._next_type
        self._next_type = self._sample_piece_type(self._cur_type)

        cur_ori = SPAWN_ORIENTATIONS[self._cur_type]
        next_placements = enumerate_placements(
            self._board,
            cur_ori,
            spawn_x=5,
            spawn_y=0,
            gravity_frames=self._gravity_frames,
            include_waypoints=False,
        )
        terminated = len(next_placements) == 0
        truncated = (not terminated) and (
            self._pieces_placed >= self.max_pieces
            or (
                self._ep_max_lines is not None
                and self._total_lines >= self._ep_max_lines
            )
        )

        reward = self.survival_bonus + compute_line_reward(
            d_lines,
            line_weight=self.line_weight,
            reward_mode=self.reward_mode,
            level=prev_level,
        )
        if terminated:
            reward -= self.game_over_penalty

        step_info = {
            "lines": self._total_lines,
            "d_lines": d_lines,
            "score": self._total_score,
            "pieces": self._pieces_placed,
            "current_level": self._current_level,
            "gravity_frames": self._gravity_frames,
            "max_moves_per_drop": self._max_moves_per_drop,
            "actual_board": self._board,
        }
        return (
            self._board,
            self._next_type,
            [] if (terminated or truncated) else next_placements,
            reward,
            terminated,
            truncated,
            step_info,
        )

    def close(self) -> None:
        return
