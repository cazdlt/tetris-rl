//! Exact 30 Hz NES Tetris bitboard placement enumerator and vectorized simulator.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet, VecDeque};

use numpy::{
    PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub const BOARD_ROWS: usize = 20;
pub const BOARD_COLS: usize = 10;
pub const NUM_PIECE_TYPES: usize = 7;
pub const NUM_ORIENTATIONS: usize = 19;
const FULL_ROW: u16 = (1u16 << BOARD_COLS) - 1; // 0x03FF
const NUM_STATES: usize = BOARD_ROWS * BOARD_COLS * NUM_ORIENTATIONS;
const NO_PARENT: u16 = u16::MAX;

type Board = [u16; BOARD_ROWS];

/// Exact (dr, dc) offsets relative to NES RAM (y=0x0061, x=0x0060) for all 19 orientations.
pub const PIECE_OFFSETS: [[(i32, i32); 4]; NUM_ORIENTATIONS] = [
    [(-1, 0), (0, -1), (0, 0), (0, 1)],  // 0: Tu
    [(-1, 0), (0, 0), (0, 1), (1, 0)],   // 1: Tr
    [(0, -1), (0, 0), (0, 1), (1, 0)],   // 2: Td (spawn)
    [(-1, 0), (0, -1), (0, 0), (1, 0)],  // 3: Tl
    [(-1, 0), (0, 0), (1, -1), (1, 0)],  // 4: Jl
    [(-1, -1), (0, -1), (0, 0), (0, 1)], // 5: Ju
    [(-1, 0), (-1, 1), (0, 0), (1, 0)],  // 6: Jr
    [(0, -1), (0, 0), (0, 1), (1, 1)],   // 7: Jd (spawn)
    [(0, -1), (0, 0), (1, 0), (1, 1)],   // 8: Zh (spawn)
    [(-1, 1), (0, 0), (0, 1), (1, 0)],   // 9: Zv
    [(0, -1), (0, 0), (1, -1), (1, 0)],  // 10: O (spawn)
    [(0, 0), (0, 1), (1, -1), (1, 0)],   // 11: Sh (spawn)
    [(-1, 0), (0, 0), (0, 1), (1, 1)],   // 12: Sv
    [(-1, 0), (0, 0), (1, 0), (1, 1)],   // 13: Lr
    [(0, -1), (0, 0), (0, 1), (1, -1)],  // 14: Ld (spawn)
    [(-1, -1), (-1, 0), (0, 0), (1, 0)], // 15: Ll
    [(-1, 1), (0, -1), (0, 0), (0, 1)],  // 16: Lu
    [(-2, 0), (-1, 0), (0, 0), (1, 0)],  // 17: Iv
    [(0, -2), (0, -1), (0, 0), (0, 1)],  // 18: Ih (spawn)
];

/// Exact NES A (clockwise) orientation transitions.
pub const ROTATE_A: [usize; NUM_ORIENTATIONS] = [
    1, 2, 3, 0, // T
    5, 6, 7, 4, // J
    9, 8, // Z
    10, // O
    12, 11, // S
    14, 15, 16, 13, // L
    18, 17, // I
];

/// Exact NES B (counter-clockwise) orientation transitions.
pub const ROTATE_B: [usize; NUM_ORIENTATIONS] = [
    3, 0, 1, 2, // T
    7, 4, 5, 6, // J
    9, 8, // Z
    10, // O
    12, 11, // S
    16, 13, 14, 15, // L
    18, 17, // I
];

/// Map each of the 19 orientation indices to piece family 0..6 (T, J, Z, O, S, L, I).
pub const ORIENTATION_TO_PIECE_TYPE: [usize; NUM_ORIENTATIONS] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 4, 4, 5, 5, 5, 5, 6, 6,
];

/// Spawn orientation index for each piece family 0..6 (Td, Jd, Zh, O, Sh, Ld, Ih).
pub const SPAWN_ORIENTATIONS: [usize; NUM_PIECE_TYPES] = [2, 7, 8, 10, 11, 14, 18];

/// NES NTSC frames per 1-row gravity drop by level (0..29+).
pub const NES_GRAVITY_FRAMES: [u32; 30] = [
    48, 43, 38, 33, 28, 23, 18, 13, 8, 6, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1,
];

const NES_LINE_SCORES: [i64; 5] = [0, 40, 100, 300, 1200];
const QUADRATIC_BASES: [f64; 5] = [0.0, 1.0, 4.0, 9.0, 16.0];
const NES_BASES: [f64; 5] = [0.0, 1.0, 2.5, 7.5, 30.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RewardMode {
    Quadratic,
    Nes,
    NesScore,
}

impl RewardMode {
    fn from_str(s: &str) -> PyResult<Self> {
        match s {
            "quadratic" => Ok(Self::Quadratic),
            "nes" => Ok(Self::Nes),
            "nes_score" => Ok(Self::NesScore),
            _ => Err(PyValueError::new_err(format!(
                "Unknown reward_mode {s:?}. Valid: nes, nes_score, quadratic"
            ))),
        }
    }
}

#[inline]
pub fn gravity_frames_for_level(level: i32) -> u32 {
    let idx = level.clamp(0, (NES_GRAVITY_FRAMES.len() - 1) as i32) as usize;
    NES_GRAVITY_FRAMES[idx]
}

#[inline]
pub fn nes_level_for_lines(start_level: i32, lines: i32) -> i32 {
    let first_transition = (start_level * 10 + 10).min((start_level * 10 - 50).max(100));
    if lines < first_transition {
        start_level
    } else {
        start_level + 1 + (lines - first_transition) / 10
    }
}

#[inline]
fn compute_line_reward(d_lines: u8, line_weight: f64, mode: RewardMode, level: i32) -> f64 {
    let idx = (d_lines as usize).min(4);
    match mode {
        RewardMode::NesScore => line_weight * (NES_LINE_SCORES[idx] * (level as i64 + 1)) as f64 / 1000.0,
        RewardMode::Quadratic => line_weight * QUADRATIC_BASES[idx],
        RewardMode::Nes => line_weight * NES_BASES[idx],
    }
}

#[inline]
fn state_index(x: i32, y: i32, ori: usize) -> usize {
    ((y as usize) * BOARD_COLS + (x as usize)) * NUM_ORIENTATIONS + ori
}

#[inline]
fn decode_state(idx: usize) -> (i32, i32, usize) {
    let ori = idx % NUM_ORIENTATIONS;
    let rem = idx / NUM_ORIENTATIONS;
    let x = (rem % BOARD_COLS) as i32;
    let y = (rem / BOARD_COLS) as i32;
    (x, y, ori)
}

#[inline]
pub fn is_valid_pose(board: &Board, x: i32, y: i32, ori: usize) -> bool {
    for &(dr, dc) in &PIECE_OFFSETS[ori] {
        let r = y + dr;
        let c = x + dc;
        if !(0..BOARD_COLS as i32).contains(&c) || r >= BOARD_ROWS as i32 {
            return false;
        }
        if r >= 0 && (board[r as usize] & (1u16 << (c as u32))) != 0 {
            return false;
        }
    }
    true
}

#[inline]
pub fn apply_placement(board: &Board, x: i32, y: i32, ori: usize) -> (Board, u8) {
    let mut out = *board;
    for &(dr, dc) in &PIECE_OFFSETS[ori] {
        let r = y + dr;
        let c = x + dc;
        if (0..BOARD_ROWS as i32).contains(&r) && (0..BOARD_COLS as i32).contains(&c) {
            out[r as usize] |= 1u16 << (c as u32);
        }
    }
    let mut cleared = [0u16; BOARD_ROWS];
    let mut write_row = BOARD_ROWS;
    let mut n_lines: u8 = 0;
    for r in (0..BOARD_ROWS).rev() {
        if out[r] == FULL_ROW {
            n_lines += 1;
        } else {
            write_row -= 1;
            cleared[write_row] = out[r];
        }
    }
    (cleared, n_lines)
}

fn extract_waypoints(parent: &[u16; NUM_STATES], goal_idx: usize) -> Vec<(i32, i32, usize)> {
    let mut full_path: Vec<(i32, i32, usize)> = Vec::with_capacity(32);
    let mut cur = goal_idx;
    loop {
        full_path.push(decode_state(cur));
        let p = parent[cur];
        if p == NO_PARENT {
            break;
        }
        cur = p as usize;
    }
    full_path.reverse();
    if full_path.len() <= 2 {
        return full_path[1..].to_vec();
    }

    let mut waypoints = Vec::with_capacity(8);
    for i in 1..(full_path.len() - 1) {
        let (_px, py, pori) = full_path[i - 1];
        let (cx, cy, cori) = full_path[i];
        let (_nx, ny, nori) = full_path[i + 1];
        let prev_kind = if py != cy {
            0
        } else if pori != cori {
            1
        } else {
            2
        };
        let next_kind = if cy != ny {
            0
        } else if cori != nori {
            1
        } else {
            2
        };
        if prev_kind != next_kind {
            waypoints.push((cx, cy, cori));
        }
    }
    if let Some(&last) = full_path.last() {
        waypoints.push(last);
    }
    waypoints
}

struct PlacementRecord {
    board: Board,
    lines_cleared: u8,
    target: (i32, i32, usize),
    waypoints: Option<Vec<(i32, i32, usize)>>,
}

/// Core 30 Hz exact placement enumerator matching `rl/environments/placements.py`.
fn enumerate_placements_core(
    board: &Board,
    spawn_ori: usize,
    spawn_x: i32,
    spawn_y: i32,
    gravity_frames: Option<u32>,
    max_moves_per_drop: Option<u32>,
    include_waypoints: bool,
) -> Vec<PlacementRecord> {
    if spawn_ori >= NUM_ORIENTATIONS
        || !(0..BOARD_COLS as i32).contains(&spawn_x)
        || !(0..BOARD_ROWS as i32).contains(&spawn_y)
        || !is_valid_pose(board, spawn_x, spawn_y, spawn_ori)
    {
        return Vec::new();
    }

    let eff_gravity = match (gravity_frames, max_moves_per_drop) {
        (Some(g), _) => Some(g),
        (None, Some(m)) => Some(m.saturating_mul(2).max(1)),
        (None, None) => None,
    };

    let start_idx = state_index(spawn_x, spawn_y, spawn_ori);
    let mut parent = [NO_PARENT; NUM_STATES];
    let mut landings: Vec<(i32, i32, usize)> = Vec::with_capacity(64);

    match eff_gravity {
        None => {
            let mut visited = [false; NUM_STATES];
            let mut queue: VecDeque<(i32, i32, usize)> = VecDeque::with_capacity(256);
            visited[start_idx] = true;
            queue.push_back((spawn_x, spawn_y, spawn_ori));

            while let Some((x, y, ori)) = queue.pop_front() {
                let cur_idx = state_index(x, y, ori) as u16;
                let can_drop = is_valid_pose(board, x, y + 1, ori);
                if !can_drop {
                    landings.push((x, y, ori));
                }
                let moves = [
                    (x - 1, y, ori),
                    (x + 1, y, ori),
                    (x, y, ROTATE_A[ori]),
                    (x, y, ROTATE_B[ori]),
                ];
                for (nx, ny, nori) in moves {
                    if nori == ori && nx == x {
                        continue;
                    }
                    if !(0..BOARD_COLS as i32).contains(&nx) || !(0..BOARD_ROWS as i32).contains(&ny)
                    {
                        continue;
                    }
                    let nidx = state_index(nx, ny, nori);
                    if !visited[nidx] && is_valid_pose(board, nx, ny, nori) {
                        visited[nidx] = true;
                        parent[nidx] = cur_idx;
                        queue.push_back((nx, ny, nori));
                    }
                }
                if can_drop && y + 1 < BOARD_ROWS as i32 {
                    let nidx = state_index(x, y + 1, ori);
                    if !visited[nidx] {
                        visited[nidx] = true;
                        parent[nidx] = cur_idx;
                        queue.push_back((x, y + 1, ori));
                    }
                }
            }
        }
        Some(gf) => {
            let mut best_t = [u32::MAX; NUM_STATES];
            let mut heap: BinaryHeap<Reverse<(u32, i32, i32, usize)>> =
                BinaryHeap::with_capacity(256);
            best_t[start_idx] = 1;
            heap.push(Reverse((1, spawn_x, spawn_y, spawn_ori)));

            while let Some(Reverse((t, x, y, ori))) = heap.pop() {
                let cur_idx = state_index(x, y, ori);
                if t > best_t[cur_idx] {
                    continue;
                }
                let row_end = ((y - spawn_y + 1) as u32) * gf;
                let can_drop = is_valid_pose(board, x, y + 1, ori);
                if !can_drop {
                    landings.push((x, y, ori));
                }
                let limit = if can_drop {
                    row_end
                } else {
                    row_end.saturating_sub(1)
                };
                if t < limit {
                    let nt = t + 2;
                    let moves = [
                        (x - 1, y, ori),
                        (x + 1, y, ori),
                        (x, y, ROTATE_A[ori]),
                        (x, y, ROTATE_B[ori]),
                    ];
                    for (nx, ny, nori) in moves {
                        if nori == ori && nx == x {
                            continue;
                        }
                        if !(0..BOARD_COLS as i32).contains(&nx)
                            || !(0..BOARD_ROWS as i32).contains(&ny)
                        {
                            continue;
                        }
                        let nidx = state_index(nx, ny, nori);
                        if nt < best_t[nidx] && is_valid_pose(board, nx, ny, nori) {
                            best_t[nidx] = nt;
                            parent[nidx] = cur_idx as u16;
                            heap.push(Reverse((nt, nx, ny, nori)));
                        }
                    }
                }
                if can_drop && y + 1 < BOARD_ROWS as i32 {
                    let nt = row_end.max(t);
                    let nidx = state_index(x, y + 1, ori);
                    if nt < best_t[nidx] {
                        best_t[nidx] = nt;
                        parent[nidx] = cur_idx as u16;
                        heap.push(Reverse((nt, x, y + 1, ori)));
                    }
                }
            }
        }
    }

    let mut seen: HashSet<(Board, u8)> = HashSet::with_capacity(landings.len());
    let mut out: Vec<PlacementRecord> = Vec::with_capacity(landings.len());
    for (x, y, ori) in landings {
        let (after_board, lines) = apply_placement(board, x, y, ori);
        if seen.insert((after_board, lines)) {
            let wps = if include_waypoints {
                Some(extract_waypoints(&parent, state_index(x, y, ori)))
            } else {
                None
            };
            out.push(PlacementRecord {
                board: after_board,
                lines_cleared: lines,
                target: (x, y, ori),
                waypoints: wps,
            });
        }
    }
    out
}

#[inline]
fn write_board_bytes(board: &Board, dst: &mut Vec<u8>) {
    for &row_bits in board {
        for c in 0..BOARD_COLS {
            dst.push(((row_bits >> c) & 1) as u8);
        }
    }
}

/// Fast deterministic SplitMix64 PRNG for NES 1-reroll piece sampling.
struct FastRng {
    state: u64,
}

impl FastRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_piece_0_6(&mut self) -> usize {
        // Rejection-free bounded range (Lemire's fast range) for uniform 0..7.
        ((self.next_u64() as u128 * NUM_PIECE_TYPES as u128) >> 64) as usize
    }

    #[inline]
    fn sample_piece_type(&mut self, prev_type: Option<usize>) -> usize {
        let mut piece = self.next_piece_0_6();
        if prev_type == Some(piece) {
            piece = self.next_piece_0_6();
        }
        piece
    }
}

struct SimEnv {
    board: Board,
    ep_start_level: i32,
    ep_max_lines: Option<i32>,
    current_level: i32,
    gravity_frames: u32,
    cur_type: usize,
    next_type: usize,
    pieces_placed: i32,
    total_lines: i32,
    total_score: i64,
    rng: FastRng,
    last_placements: Vec<(Board, u8)>,
}

impl SimEnv {
    fn new(level: i32, max_lines: Option<i32>) -> Self {
        Self {
            board: [0u16; BOARD_ROWS],
            ep_start_level: level,
            ep_max_lines: max_lines,
            current_level: level,
            gravity_frames: gravity_frames_for_level(level),
            cur_type: 0,
            next_type: 0,
            pieces_placed: 0,
            total_lines: 0,
            total_score: 0,
            rng: FastRng::new(0),
            last_placements: Vec::new(),
        }
    }

    fn reset(&mut self, seed: u64, level: i32, max_lines: Option<i32>) {
        self.rng = FastRng::new(seed);
        self.ep_start_level = level;
        self.ep_max_lines = max_lines;
        self.board = [0u16; BOARD_ROWS];
        self.pieces_placed = 0;
        self.total_lines = 0;
        self.total_score = 0;
        self.current_level = level;
        self.gravity_frames = gravity_frames_for_level(level);
        self.cur_type = self.rng.sample_piece_type(None);
        self.next_type = self.rng.sample_piece_type(Some(self.cur_type));
        self.enumerate_current();
    }

    fn enumerate_current(&mut self) {
        let cur_ori = SPAWN_ORIENTATIONS[self.cur_type];
        let recs = enumerate_placements_core(
            &self.board,
            cur_ori,
            5,
            0,
            Some(self.gravity_frames),
            None,
            false,
        );
        self.last_placements.clear();
        self.last_placements.reserve(recs.len());
        for r in recs {
            self.last_placements.push((r.board, r.lines_cleared));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        action_idx: usize,
        line_weight: f64,
        reward_mode: RewardMode,
        survival_bonus: f64,
        game_over_penalty: f64,
        max_pieces: i32,
    ) -> Result<(f32, bool, bool), String> {
        if action_idx >= self.last_placements.len() {
            return Err(format!(
                "action_idx {action_idx} out of range for {} placements",
                self.last_placements.len()
            ));
        }
        let (after_board, d_lines) = self.last_placements[action_idx];
        self.board = after_board;
        self.pieces_placed += 1;
        self.total_lines += d_lines as i32;
        let prev_level = self.current_level;
        self.total_score += NES_LINE_SCORES[(d_lines as usize).min(4)] * (prev_level as i64 + 1);
        self.current_level = nes_level_for_lines(self.ep_start_level, self.total_lines);
        self.gravity_frames = gravity_frames_for_level(self.current_level);

        self.cur_type = self.next_type;
        self.next_type = self.rng.sample_piece_type(Some(self.cur_type));
        self.enumerate_current();

        let terminated = self.last_placements.is_empty();
        let truncated = !terminated
            && (self.pieces_placed >= max_pieces
                || self
                    .ep_max_lines
                    .is_some_and(|ml| self.total_lines >= ml));

        let mut reward =
            survival_bonus + compute_line_reward(d_lines, line_weight, reward_mode, prev_level);
        if terminated {
            reward -= game_over_penalty;
        }
        if terminated || truncated {
            self.last_placements.clear();
        }
        Ok((reward as f32, terminated, truncated))
    }
}

/// Enumerate all reachable landing placements using exact 30 Hz bitboard search.
#[pyfunction]
#[pyo3(signature = (board, spawn_ori, spawn_x=5, spawn_y=0, gravity_frames=None, max_moves_per_drop=None, include_waypoints=false))]
#[allow(clippy::type_complexity)]
fn enumerate_placements_rs<'py>(
    py: Python<'py>,
    board: PyReadonlyArray2<'py, u8>,
    spawn_ori: usize,
    spawn_x: i32,
    spawn_y: i32,
    gravity_frames: Option<u32>,
    max_moves_per_drop: Option<u32>,
    include_waypoints: bool,
) -> PyResult<(
    Py<PyArray3<u8>>,
    Py<PyArray1<u8>>,
    Vec<(i32, i32, usize)>,
    Option<Vec<Vec<(i32, i32, usize)>>>,
)> {
    let shape = board.shape();
    if shape != [BOARD_ROWS, BOARD_COLS] {
        return Err(PyValueError::new_err(format!(
            "Expected board shape ({BOARD_ROWS}, {BOARD_COLS}), got {shape:?}"
        )));
    }
    let arr = board.as_array();
    let mut bitboard: Board = [0u16; BOARD_ROWS];
    for r in 0..BOARD_ROWS {
        let mut row_bits: u16 = 0;
        for c in 0..BOARD_COLS {
            if arr[[r, c]] != 0 {
                row_bits |= 1u16 << c;
            }
        }
        bitboard[r] = row_bits;
    }

    let recs = py.allow_threads(|| {
        enumerate_placements_core(
            &bitboard,
            spawn_ori,
            spawn_x,
            spawn_y,
            gravity_frames,
            max_moves_per_drop,
            include_waypoints,
        )
    });

    let k = recs.len();
    let mut boards_buf = Vec::with_capacity(k * BOARD_ROWS * BOARD_COLS);
    let mut lines_buf = Vec::with_capacity(k);
    let mut targets = Vec::with_capacity(k);
    let mut waypoints = if include_waypoints {
        Some(Vec::with_capacity(k))
    } else {
        None
    };

    for rec in recs {
        write_board_bytes(&rec.board, &mut boards_buf);
        lines_buf.push(rec.lines_cleared);
        targets.push(rec.target);
        if let Some(ref mut wps) = waypoints {
            wps.push(rec.waypoints.unwrap_or_default());
        }
    }

    let boards_arr = PyArray1::from_vec(py, boards_buf)
        .reshape([k, BOARD_ROWS, BOARD_COLS])?
        .unbind();
    let lines_arr = PyArray1::from_vec(py, lines_buf).unbind();
    Ok((boards_arr, lines_arr, targets, waypoints))
}

/// Vectorized in-Rust simulator holding `N` NES Tetris placement envs (GIL released during BFS).
#[pyclass]
struct RustVectorSimEnv {
    envs: Vec<SimEnv>,
    default_level: i32,
    line_weight: f64,
    reward_mode: RewardMode,
    survival_bonus: f64,
    game_over_penalty: f64,
    max_pieces: i32,
    default_max_lines: Option<i32>,
}

#[pymethods]
impl RustVectorSimEnv {
    #[new]
    #[pyo3(signature = (num_envs, level=9, line_weight=1.0, reward_mode="quadratic", survival_bonus=0.1, game_over_penalty=5.0, max_pieces=1000, max_lines=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        level: i32,
        line_weight: f64,
        reward_mode: &str,
        survival_bonus: f64,
        game_over_penalty: f64,
        max_pieces: i32,
        max_lines: Option<i32>,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let mode = RewardMode::from_str(reward_mode)?;
        let envs = (0..num_envs)
            .map(|_| SimEnv::new(level, max_lines))
            .collect();
        Ok(Self {
            envs,
            default_level: level,
            line_weight,
            reward_mode: mode,
            survival_bonus,
            game_over_penalty,
            max_pieces,
            default_max_lines: max_lines,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Reset all `N` envs and return `(boards_flat, offsets, lines_cleared_flat, next_types, levels)`.
    #[pyo3(signature = (seed_base, levels=None, max_lines_list=None))]
    #[allow(clippy::type_complexity)]
    fn reset_all<'py>(
        &mut self,
        py: Python<'py>,
        seed_base: u64,
        levels: Option<Vec<i32>>,
        max_lines_list: Option<Vec<Option<i32>>>,
    ) -> PyResult<(
        Py<PyArray3<u8>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<u8>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<i64>>,
    )> {
        let n = self.envs.len();
        if let Some(ref lvls) = levels {
            if lvls.len() != n {
                return Err(PyValueError::new_err("levels length must match num_envs"));
            }
        }
        if let Some(ref mls) = max_lines_list {
            if mls.len() != n {
                return Err(PyValueError::new_err(
                    "max_lines_list length must match num_envs",
                ));
            }
        }
        let default_level = self.default_level;
        let default_max_lines = self.default_max_lines;

        let (boards_buf, offsets, lines_buf, next_types, cur_levels, total_k) =
            py.allow_threads(|| {
                let mut total_k = 0usize;
                for (i, env) in self.envs.iter_mut().enumerate() {
                    let lv = levels.as_ref().map_or(default_level, |v| v[i]);
                    let ml = max_lines_list
                        .as_ref()
                        .map_or(default_max_lines, |v| v[i]);
                    env.reset(seed_base.wrapping_add(i as u64), lv, ml);
                    total_k += env.last_placements.len();
                }

                let mut boards_buf = Vec::with_capacity(total_k * BOARD_ROWS * BOARD_COLS);
                let mut offsets = Vec::with_capacity(n + 1);
                let mut lines_buf = Vec::with_capacity(total_k);
                let mut next_types = Vec::with_capacity(n);
                let mut cur_levels = Vec::with_capacity(n);

                offsets.push(0i64);
                for env in &self.envs {
                    for &(ref b, lc) in &env.last_placements {
                        write_board_bytes(b, &mut boards_buf);
                        lines_buf.push(lc);
                    }
                    offsets.push(lines_buf.len() as i64);
                    next_types.push(env.next_type as i64);
                    cur_levels.push(env.current_level as i64);
                }
                (
                    boards_buf,
                    offsets,
                    lines_buf,
                    next_types,
                    cur_levels,
                    total_k,
                )
            });

        let boards_arr = PyArray1::from_vec(py, boards_buf)
            .reshape([total_k, BOARD_ROWS, BOARD_COLS])?
            .unbind();
        Ok((
            boards_arr,
            PyArray1::from_vec(py, offsets).unbind(),
            PyArray1::from_vec(py, lines_buf).unbind(),
            PyArray1::from_vec(py, next_types).unbind(),
            PyArray1::from_vec(py, cur_levels).unbind(),
        ))
    }

    /// Reset a single env `idx` and return `(boards, lines_cleared, next_type, level)`.
    #[pyo3(signature = (idx, seed, level=None, max_lines=None))]
    fn reset_one<'py>(
        &mut self,
        py: Python<'py>,
        idx: usize,
        seed: u64,
        level: Option<i32>,
        max_lines: Option<i32>,
    ) -> PyResult<(Py<PyArray3<u8>>, Py<PyArray1<u8>>, i64, i64)> {
        if idx >= self.envs.len() {
            return Err(PyValueError::new_err(format!(
                "env idx {idx} out of range for num_envs={}",
                self.envs.len()
            )));
        }
        let lv = level.unwrap_or(self.default_level);
        let ml = max_lines.or(self.default_max_lines);

        let (boards_buf, lines_buf, next_type, cur_level, k) = py.allow_threads(|| {
            let env = &mut self.envs[idx];
            env.reset(seed, lv, ml);
            let k = env.last_placements.len();
            let mut boards_buf = Vec::with_capacity(k * BOARD_ROWS * BOARD_COLS);
            let mut lines_buf = Vec::with_capacity(k);
            for &(ref b, lc) in &env.last_placements {
                write_board_bytes(b, &mut boards_buf);
                lines_buf.push(lc);
            }
            (
                boards_buf,
                lines_buf,
                env.next_type as i64,
                env.current_level as i64,
                k,
            )
        });

        let boards_arr = PyArray1::from_vec(py, boards_buf)
            .reshape([k, BOARD_ROWS, BOARD_COLS])?
            .unbind();
        let lines_arr = PyArray1::from_vec(py, lines_buf).unbind();
        Ok((boards_arr, lines_arr, next_type, cur_level))
    }

    /// Step all `N` envs with `action_indices` and return packed arrays (GIL released during BFS).
    #[allow(clippy::type_complexity)]
    fn step_all<'py>(
        &mut self,
        py: Python<'py>,
        action_indices: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Py<PyArray3<u8>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<u8>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<f32>>,
        Py<PyArray1<bool>>,
        Py<PyArray1<bool>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<i64>>,
        Py<PyArray1<i64>>,
    )> {
        let actions_view = action_indices.as_array();
        let n = self.envs.len();
        if actions_view.len() != n {
            return Err(PyValueError::new_err(format!(
                "action_indices length {} must match num_envs {n}",
                actions_view.len()
            )));
        }
        let actions: Vec<i64> = actions_view.iter().copied().collect();

        let line_weight = self.line_weight;
        let reward_mode = self.reward_mode;
        let survival_bonus = self.survival_bonus;
        let game_over_penalty = self.game_over_penalty;
        let max_pieces = self.max_pieces;

        let res = py.allow_threads(|| -> Result<_, String> {
            let mut rewards = Vec::with_capacity(n);
            let mut terms = Vec::with_capacity(n);
            let mut truncs = Vec::with_capacity(n);
            let mut total_k = 0usize;

            for (i, env) in self.envs.iter_mut().enumerate() {
                let a = actions[i];
                if a < 0 {
                    return Err(format!("Negative action_idx {a} for env {i}"));
                }
                let (r, term, trunc) = env.step(
                    a as usize,
                    line_weight,
                    reward_mode,
                    survival_bonus,
                    game_over_penalty,
                    max_pieces,
                )?;
                rewards.push(r);
                terms.push(term);
                truncs.push(trunc);
                total_k += env.last_placements.len();
            }

            let mut boards_buf = Vec::with_capacity(total_k * BOARD_ROWS * BOARD_COLS);
            let mut offsets = Vec::with_capacity(n + 1);
            let mut lines_buf = Vec::with_capacity(total_k);
            let mut next_types = Vec::with_capacity(n);
            let mut levels = Vec::with_capacity(n);
            let mut scores = Vec::with_capacity(n);
            let mut lines = Vec::with_capacity(n);
            let mut pieces = Vec::with_capacity(n);

            offsets.push(0i64);
            for env in &self.envs {
                for &(ref b, lc) in &env.last_placements {
                    write_board_bytes(b, &mut boards_buf);
                    lines_buf.push(lc);
                }
                offsets.push(lines_buf.len() as i64);
                next_types.push(env.next_type as i64);
                levels.push(env.current_level as i64);
                scores.push(env.total_score);
                lines.push(env.total_lines as i64);
                pieces.push(env.pieces_placed as i64);
            }

            Ok((
                boards_buf, offsets, lines_buf, next_types, rewards, terms, truncs, levels, scores,
                lines, pieces, total_k,
            ))
        });

        let (
            boards_buf,
            offsets,
            lines_buf,
            next_types,
            rewards,
            terms,
            truncs,
            levels,
            scores,
            lines,
            pieces,
            total_k,
        ) = res.map_err(PyValueError::new_err)?;

        let boards_arr = PyArray1::from_vec(py, boards_buf)
            .reshape([total_k, BOARD_ROWS, BOARD_COLS])?
            .unbind();
        Ok((
            boards_arr,
            PyArray1::from_vec(py, offsets).unbind(),
            PyArray1::from_vec(py, lines_buf).unbind(),
            PyArray1::from_vec(py, next_types).unbind(),
            PyArray1::from_vec(py, rewards).unbind(),
            PyArray1::from_vec(py, terms).unbind(),
            PyArray1::from_vec(py, truncs).unbind(),
            PyArray1::from_vec(py, levels).unbind(),
            PyArray1::from_vec(py, scores).unbind(),
            PyArray1::from_vec(py, lines).unbind(),
            PyArray1::from_vec(py, pieces).unbind(),
        ))
    }
}

#[pymodule]
fn tetris_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(enumerate_placements_rs, m)?)?;
    m.add_class::<RustVectorSimEnv>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rotations_are_inverses() {
        for ori in 0..NUM_ORIENTATIONS {
            assert_eq!(ROTATE_B[ROTATE_A[ori]], ori);
            assert_eq!(ROTATE_A[ROTATE_B[ori]], ori);
            assert_eq!(
                ORIENTATION_TO_PIECE_TYPE[ROTATE_A[ori]],
                ORIENTATION_TO_PIECE_TYPE[ori]
            );
        }
    }

    #[test]
    fn test_gravity_and_level_transitions() {
        assert_eq!(gravity_frames_for_level(0), 48);
        assert_eq!(gravity_frames_for_level(9), 6);
        assert_eq!(gravity_frames_for_level(18), 3);
        assert_eq!(gravity_frames_for_level(19), 2);
        assert_eq!(gravity_frames_for_level(29), 1);
        assert_eq!(gravity_frames_for_level(45), 1);

        // NES NTSC first transitions: 9->10@100, 18->19@130, 28->29@230
        assert_eq!(nes_level_for_lines(9, 99), 9);
        assert_eq!(nes_level_for_lines(9, 100), 10);
        assert_eq!(nes_level_for_lines(18, 129), 18);
        assert_eq!(nes_level_for_lines(18, 130), 19);
        assert_eq!(nes_level_for_lines(18, 229), 28);
        assert_eq!(nes_level_for_lines(18, 230), 29);
    }

    #[test]
    fn test_line_clear_and_tetris() {
        let mut board: Board = [0u16; BOARD_ROWS];
        // Leave column 9 open on the bottom 4 rows for an I-piece Tetris.
        let mask_9_open: u16 = FULL_ROW & !(1u16 << 9);
        for r in 16..20 {
            board[r] = mask_9_open;
        }
        // Iv (ori=17) at (x=9, y=18) occupies rows 16, 17, 18, 19 at col 9.
        assert!(is_valid_pose(&board, 9, 18, 17));
        let (after, cleared) = apply_placement(&board, 9, 18, 17);
        assert_eq!(cleared, 4);
        assert_eq!(after, [0u16; BOARD_ROWS]);
    }

    #[test]
    fn test_enumerate_empty_and_killscreen() {
        let empty: Board = [0u16; BOARD_ROWS];
        // I-piece (spawn ori 18) on empty board at level 18 (gf=3):
        // 10 vertical cols + 7 horizontal cols = 17 unique placements.
        let recs_18 = enumerate_placements_core(&empty, 18, 5, 0, Some(3), None, true);
        assert_eq!(recs_18.len(), 17);
        assert!(recs_18.iter().all(|r| r.waypoints.is_some()));

        // Killscreen (lvl 29, gf=1) has strictly fewer or equal placements than lvl 18
        // on a high stack where 0.5 moves/row prunes far columns.
        let mut high: Board = [0u16; BOARD_ROWS];
        for r in 4..20 {
            high[r] = 0b0000_0111_00; // center stack up to row 4
        }
        let recs_hi_18 = enumerate_placements_core(&high, 10, 5, 0, Some(3), None, false);
        let recs_hi_29 = enumerate_placements_core(&high, 10, 5, 0, Some(1), None, false);
        assert!(recs_hi_29.len() < recs_hi_18.len());
    }

    #[test]
    fn test_enumerate_tuck_reachable() {
        // Build an overhang on row 18 cols 0..3 with empty row 19 cols 0..2,
        // allowing an O-piece or T-piece tuck on row 19.
        let mut board: Board = [0u16; BOARD_ROWS];
        board[18] = 0b0000_0001_11; // cols 0,1,2 occupied on row 18
        let recs = enumerate_placements_core(&board, 18, 5, 0, Some(6), None, true);
        // Horizontal I-piece (ori=18) can slide under the overhang into (x=2, y=19) -> cols 0,1,2,3.
        let has_tuck = recs
            .iter()
            .any(|r| r.target == (2, 19, 18) && r.board[19] == 0b0000_0011_11);
        assert!(has_tuck);
    }

    #[test]
    fn test_sim_env_step_cycle() {
        let mut env = SimEnv::new(18, Some(230));
        env.reset(42, 18, Some(230));
        assert!(!env.last_placements.is_empty());
        let (r, term, trunc) = env
            .step(0, 1.0, RewardMode::NesScore, 0.01, 5.0, 1000)
            .expect("valid step");
        assert!(r.is_finite());
        assert!(!term && !trunc);
        assert_eq!(env.pieces_placed, 1);
    }
}
