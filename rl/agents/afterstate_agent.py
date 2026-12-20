"""Afterstate Value Network agent (CNN or KataGo-style ResNet) for placement-level Tetris RL."""

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl.environments.placements import (
    BOARD_COLS,
    BOARD_ROWS,
    NUM_PIECE_TYPES,
    SPAWN_ORIENTATIONS,
    Placement,
    compute_line_reward,
    enumerate_placements,
)

from .vision import select_device, validate_checkpoint_config


class AfterstateNet(nn.Module):
    """Compact baseline CNN scoring (20, 10) binary Tetris afterstates."""

    def __init__(self, include_next_piece: bool = True):
        super().__init__()
        self.include_next_piece = include_next_piece
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        conv_out_dim = 64 * (BOARD_ROWS // 2) * (BOARD_COLS // 2)
        fc_in = conv_out_dim + (NUM_PIECE_TYPES if include_next_piece else 0)
        self.head = nn.Sequential(
            nn.Linear(fc_in, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def encode_boards(self, boards: torch.Tensor) -> torch.Tensor:
        """Extract board features independent of `next_pieces`."""
        return self.conv(boards).flatten(start_dim=1)

    def score_from_features(
        self, features: torch.Tensor, next_pieces: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Score pre-encoded board features conditioned on optional one-hot `next_pieces`."""
        feat = features
        if self.include_next_piece:
            if next_pieces is None:
                raise ValueError("next_pieces is required when include_next_piece=True")
            feat = torch.cat([feat, next_pieces], dim=1)
        return self.head(feat).squeeze(-1)

    def forward(
        self, boards: torch.Tensor, next_pieces: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.score_from_features(self.encode_boards(boards), next_pieces)


class _ResBlock(nn.Module):
    """Pre-act/post-norm 3x3 residual block using GroupNorm (stable under off-policy RL)."""

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(x + out)


class KataGoAfterstateNet(nn.Module):
    """AlphaZero/KataGo-style ResNet keeping full 20x10 resolution + global/row/col pooling.

    Combines:
    - 4 residual 3x3 blocks (stride=1, GroupNorm) preserving 1-cell hole/well detail,
    - KataGo global mean+max pooling across the board,
    - Row-wise and column-wise pooled summaries (global fill & column height/hole context),
    - 1x1 spatial bottleneck (2 channels x 20 x 10) avoiding an overparameterized dense head.
    """

    def __init__(
        self,
        include_next_piece: bool = True,
        channels: int = 64,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.include_next_piece = include_next_piece
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[_ResBlock(channels) for _ in range(num_blocks)])
        self.row_proj = nn.Conv1d(channels, 8, kernel_size=1)
        self.col_proj = nn.Conv1d(channels, 8, kernel_size=1)
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1),
            nn.ReLU(),
        )

        # global mean+max (2*C) + row (8*20) + col (8*10) + spatial (2*20*10) + next_piece (7)
        fc_in = (
            2 * channels
            + 8 * BOARD_ROWS
            + 8 * BOARD_COLS
            + 2 * BOARD_ROWS * BOARD_COLS
            + (NUM_PIECE_TYPES if include_next_piece else 0)
        )
        self.head = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def encode_boards(self, boards: torch.Tensor) -> torch.Tensor:
        """Extract board features independent of `next_pieces`."""
        x = self.blocks(self.stem(boards))  # (B, C, 20, 10)
        g_mean = x.mean(dim=(2, 3))
        g_max = x.amax(dim=(2, 3))
        row_feat = self.row_proj(x.mean(dim=3)).flatten(start_dim=1)  # (B, 8*20)
        col_feat = self.col_proj(x.mean(dim=2)).flatten(start_dim=1)  # (B, 8*10)
        spatial_feat = self.spatial_proj(x).flatten(start_dim=1)  # (B, 2*20*10)
        return torch.cat([g_mean, g_max, row_feat, col_feat, spatial_feat], dim=1)

    def score_from_features(
        self, features: torch.Tensor, next_pieces: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Score pre-encoded board features conditioned on optional one-hot `next_pieces`."""
        feat = features
        if self.include_next_piece:
            if next_pieces is None:
                raise ValueError("next_pieces is required when include_next_piece=True")
            feat = torch.cat([feat, next_pieces], dim=1)
        return self.head(feat).squeeze(-1)

    def forward(
        self, boards: torch.Tensor, next_pieces: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.score_from_features(self.encode_boards(boards), next_pieces)


class AfterstateReplayBuffer:
    """Circular replay buffer storing placement-level afterstate TD transitions."""

    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self.boards = np.zeros((capacity, BOARD_ROWS, BOARD_COLS), dtype=np.uint8)
        self.next_pieces = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_boards = np.zeros((capacity, BOARD_ROWS, BOARD_COLS), dtype=np.uint8)
        self.next_next_pieces = np.zeros(capacity, dtype=np.int64)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.ones(capacity, dtype=np.float32)
        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        board: np.ndarray,
        next_piece: int,
        reward: float,
        next_board: np.ndarray,
        next_next_piece: int,
        done: bool,
        discount: float = 0.99,
    ) -> None:
        self.boards[self._pos] = board
        self.next_pieces[self._pos] = next_piece
        self.rewards[self._pos] = reward
        self.next_boards[self._pos] = next_board
        self.next_next_pieces[self._pos] = next_next_piece
        self.dones[self._pos] = 1.0 if done else 0.0
        self.discounts[self._pos] = discount
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        idx = np.random.randint(0, self._size, size=batch_size, dtype=np.int64)
        return (
            self.boards[idx],
            self.next_pieces[idx],
            self.rewards[idx],
            self.next_boards[idx],
            self.next_next_pieces[idx],
            self.dones[idx],
            self.discounts[idx],
        )


def _one_hot_pieces(indices: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(indices).to(device, dtype=torch.int64)
    return torch.nn.functional.one_hot(t, num_classes=NUM_PIECE_TYPES).to(torch.float32)


def _build_net(
    arch: str,
    include_next_piece: bool,
    *,
    channels: int = 64,
    num_blocks: int = 4,
) -> AfterstateNet | KataGoAfterstateNet:
    if arch == "resnet":
        return KataGoAfterstateNet(
            include_next_piece=include_next_piece,
            channels=channels,
            num_blocks=num_blocks,
        )
    if arch == "cnn":
        return AfterstateNet(include_next_piece=include_next_piece)
    raise ValueError(f"Unknown arch {arch!r}. Valid: resnet, cnn")


class AfterstateAgent:
    """Off-policy Afterstate Double-TD agent scoring legal Tetris board placements."""

    def __init__(
        self,
        *,
        arch: str = "resnet",
        channels: int = 64,
        num_blocks: int = 4,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        buffer_size: int = 100_000,
        batch_size: int = 256,
        min_buffer_size: int = 1_000,
        target_update_freq: int = 500,
        tau: float = 0.005,
        train_every: int = 1,
        max_grad_norm: float = 10.0,
        include_next_piece: bool = True,
        line_weight: float = 1.0,
        reward_mode: str = "quadratic",
        survival_bonus: float = 0.1,
        loss_beta: float = 1.0,
        n_step: int = 1,
        device: str | None = None,
    ):
        if n_step < 1:
            raise ValueError(f"n_step must be >= 1, got {n_step}")
        self.arch = arch
        self.channels = channels
        self.num_blocks = num_blocks
        self.gamma = gamma
        self.n_step = n_step
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.target_update_freq = target_update_freq
        self.tau = tau
        self.train_every = train_every
        self.max_grad_norm = max_grad_norm
        self.include_next_piece = include_next_piece
        self.line_weight = line_weight
        self.reward_mode = reward_mode
        self.survival_bonus = survival_bonus
        self.loss_beta = loss_beta
        self.device = select_device(device)
        self._nstep_buf: deque[tuple[np.ndarray, int, float, np.ndarray, int, bool]] = (
            deque()
        )

        self.online_net = _build_net(
            arch, include_next_piece, channels=channels, num_blocks=num_blocks
        ).to(self.device)
        self.target_net = _build_net(
            arch, include_next_piece, channels=channels, num_blocks=num_blocks
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss(beta=loss_beta)
        self.replay_buffer = AfterstateReplayBuffer(capacity=buffer_size)

        self._steps = 0
        self.num_updates = 0
        self.last_loss: float | None = None
        self.last_mean_q: float | None = None
        self.last_max_q: float | None = None
        self.last_grad_norm: float | None = None
        self._loss_sum = 0.0
        self._loss_count = 0

    @property
    def mean_loss(self) -> float | None:
        if self._loss_count == 0:
            return None
        return self._loss_sum / self._loss_count

    def _immediate_reward(self, placement: Placement) -> float:
        return self.survival_bonus + compute_line_reward(
            placement.lines_cleared,
            line_weight=self.line_weight,
            reward_mode=self.reward_mode,
        )

    def _score_boards(self, boards: np.ndarray, next_pieces: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            b_t = torch.from_numpy(boards[:, None, :, :]).to(
                self.device, dtype=torch.float32
            )
            n_t = (
                _one_hot_pieces(next_pieces, self.device)
                if self.include_next_piece
                else None
            )
            return self.online_net(b_t, n_t).cpu().numpy()

    def _score_boards_expected_next(
        self, boards: np.ndarray, prev_piece_type: int
    ) -> np.ndarray:
        """Score boards once through the backbone and expect over NES 1-reroll 3rd piece.

        Under NES Tetris' 1-reroll generator, given the 2nd piece `prev_piece_type`,
        repeating it has probability 1/49 and each other piece has probability 8/49.
        """
        n_boards = len(boards)
        with torch.no_grad():
            b_t = torch.from_numpy(boards[:, None, :, :]).to(
                self.device, dtype=torch.float32
            )
            feats = self.online_net.encode_boards(b_t)
            if not self.include_next_piece:
                return self.online_net.score_from_features(feats, None).cpu().numpy()

            # Repeat shared backbone features for all 7 piece types in one batched head pass.
            feats_7 = feats.repeat(NUM_PIECE_TYPES, 1)
            piece_ids = torch.arange(
                NUM_PIECE_TYPES, device=self.device, dtype=torch.int64
            ).repeat_interleave(n_boards)
            piece_oh = torch.nn.functional.one_hot(
                piece_ids, num_classes=NUM_PIECE_TYPES
            ).to(torch.float32)
            vals = self.online_net.score_from_features(feats_7, piece_oh).view(
                NUM_PIECE_TYPES, n_boards
            )
            weights = torch.full(
                (NUM_PIECE_TYPES, 1),
                8.0 / 49.0,
                device=self.device,
                dtype=torch.float32,
            )
            weights[prev_piece_type, 0] = 1.0 / 49.0
            return (vals * weights).sum(dim=0).cpu().numpy()

    def select_placement(
        self,
        placements: list[Placement],
        next_piece_type: int,
        exploration_factor: float = 0.0,
    ) -> tuple[Placement, Placement, float]:
        """Return `(chosen_placement, greedy_placement, greedy_immediate_reward)` (1-ply)."""
        if not placements:
            raise ValueError("Cannot select from empty placements list.")

        boards = np.stack([p.board for p in placements], axis=0)
        next_arr = np.full(len(placements), next_piece_type, dtype=np.int64)
        imm_rewards = np.array(
            [self._immediate_reward(p) for p in placements], dtype=np.float32
        )
        values = self._score_boards(boards, next_arr)

        scores = imm_rewards + self.gamma * values
        greedy_idx = int(np.argmax(scores))
        greedy_p = placements[greedy_idx]
        greedy_r = float(imm_rewards[greedy_idx])

        if exploration_factor > 0.0 and random.random() < exploration_factor:
            chosen_p = placements[random.randrange(len(placements))]
        else:
            chosen_p = greedy_p
        return chosen_p, greedy_p, greedy_r

    def select_placement_2ply(
        self,
        placements: list[Placement],
        next_piece_type: int,
        *,
        max_moves_per_drop: int,
        top_k: int = 8,
        game_over_penalty: float = 5.0,
    ) -> Placement:
        """StackRabbit-style 2-ply lookahead over `(current_piece, next_piece)` using `V(s'')`."""
        if not placements:
            raise ValueError("Cannot select from empty placements list.")

        # Pre-filter top-K 1-ply candidates so 2-ply runs in ~2-4ms per piece.
        boards1 = np.stack([p.board for p in placements], axis=0)
        next1 = np.full(len(placements), next_piece_type, dtype=np.int64)
        imm1 = np.array(
            [self._immediate_reward(p) for p in placements], dtype=np.float32
        )
        v1 = self._score_boards(boards1, next1)
        scores1 = imm1 + self.gamma * v1
        k = min(top_k, len(placements))
        top_indices = np.argpartition(scores1, -k)[-k:]

        next_ori = SPAWN_ORIENTATIONS[next_piece_type]
        all_boards2: list[np.ndarray] = []
        all_imm2: list[float] = []
        group_slices: list[tuple[int, int, int]] = []

        for idx in top_indices:
            p1 = placements[int(idx)]
            p2_list = enumerate_placements(
                p1.board,
                next_ori,
                spawn_x=5,
                spawn_y=0,
                max_moves_per_drop=max_moves_per_drop,
            )
            start = len(all_boards2)
            for p2 in p2_list:
                all_boards2.append(p2.board)
                all_imm2.append(self._immediate_reward(p2))
            group_slices.append((int(idx), start, len(all_boards2)))

        if all_boards2:
            # 3rd piece is unknown: encode boards once and weight by exact NES 1-reroll odds.
            b2_arr = np.stack(all_boards2, axis=0)
            v2 = self._score_boards_expected_next(b2_arr, next_piece_type)
            imm2_arr = np.array(all_imm2, dtype=np.float32)
            tot2 = imm2_arr + self.gamma * v2
        else:
            tot2 = np.empty(0, dtype=np.float32)

        best_idx = int(top_indices[0])
        best_score = -float("inf")
        for idx, start, end in group_slices:
            if start == end:
                score = float(imm1[idx]) - self.gamma * game_over_penalty
            else:
                score = float(imm1[idx]) + self.gamma * float(tot2[start:end].max())
            if score > best_score:
                best_score = score
                best_idx = idx
        return placements[best_idx]

    def _pop_nstep_transition(self) -> None:
        """Aggregate `self._nstep_buf` from its head and push one n-step transition."""
        b0, np0, _, _, _, _ = self._nstep_buf[0]
        total_r = 0.0
        discount = 1.0
        last_nb = self._nstep_buf[0][3]
        last_nnp = self._nstep_buf[0][4]
        last_done = False
        for _, _, r_i, nb_i, nnp_i, d_i in self._nstep_buf:
            total_r += discount * r_i
            discount *= self.gamma
            last_nb = nb_i
            last_nnp = nnp_i
            last_done = d_i
            if d_i:
                break
        self.replay_buffer.push(
            b0, np0, total_r, last_nb, last_nnp, last_done, discount=discount
        )
        self._nstep_buf.popleft()

    def flush_nstep(self) -> None:
        """Flush remaining pending n-step transitions at episode end (truncation)."""
        while self._nstep_buf:
            self._pop_nstep_transition()

    def push_and_train(
        self,
        board: np.ndarray,
        next_piece: int,
        reward: float,
        next_board: np.ndarray,
        next_next_piece: int,
        done: bool,
    ) -> float | None:
        """Store an afterstate transition (with optional n-step return) and run a scheduled TD update."""
        if self.n_step == 1:
            self.replay_buffer.push(
                board,
                next_piece,
                reward,
                next_board,
                next_next_piece,
                done,
                discount=self.gamma,
            )
        else:
            self._nstep_buf.append(
                (board, next_piece, reward, next_board, next_next_piece, done)
            )
            if done:
                self.flush_nstep()
            elif len(self._nstep_buf) >= self.n_step:
                self._pop_nstep_transition()

        self._steps += 1
        if (
            len(self.replay_buffer) >= self.min_buffer_size
            and self._steps % self.train_every == 0
        ):
            return self._optimize_step()
        return None

    def _update_target_net(self) -> None:
        if self.tau >= 1.0:
            if self.num_updates % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.online_net.state_dict())
            return
        with torch.no_grad():
            for tgt_p, src_p in zip(
                self.target_net.parameters(),
                self.online_net.parameters(),
                strict=True,
            ):
                tgt_p.lerp_(src_p, self.tau)

    def _optimize_step(self) -> float:
        boards, next_p, rewards, next_boards, next_next_p, dones, discounts = (
            self.replay_buffer.sample(self.batch_size)
        )
        b_t = torch.from_numpy(boards[:, None, :, :]).to(
            self.device, dtype=torch.float32
        )
        nb_t = torch.from_numpy(next_boards[:, None, :, :]).to(
            self.device, dtype=torch.float32
        )
        np_t = _one_hot_pieces(next_p, self.device) if self.include_next_piece else None
        nnp_t = (
            _one_hot_pieces(next_next_p, self.device)
            if self.include_next_piece
            else None
        )
        r_t = torch.from_numpy(rewards).to(self.device)
        d_t = torch.from_numpy(dones).to(self.device)
        g_t = torch.from_numpy(discounts).to(self.device)

        preds = self.online_net(b_t, np_t)
        with torch.no_grad():
            next_v = self.target_net(nb_t, nnp_t)
            targets = r_t + g_t * next_v * (1.0 - d_t)

        loss = self.loss_fn(preds, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(
            self.online_net.parameters(), self.max_grad_norm
        )
        self.optimizer.step()

        self.num_updates += 1
        self._update_target_net()

        val = float(loss.item())
        self.last_loss = val
        self.last_mean_q = float(preds.detach().mean().item())
        self.last_max_q = float(preds.detach().max().item())
        self.last_grad_norm = float(grad_norm.item())
        self._loss_sum += val
        self._loss_count += 1
        return val

    def save(
        self,
        path: str | Path,
        metadata: dict | None = None,
        include_optimizer: bool = True,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "online_net": self.online_net.state_dict(),
            "num_updates": self.num_updates,
            "steps": self._steps,
            "config": {
                "algo": "afterstate_td",
                "arch": self.arch,
                "include_next_piece": self.include_next_piece,
            },
            "metadata": metadata or {},
        }
        if include_optimizer:
            payload["target_net"] = self.target_net.state_dict()
            payload["optimizer"] = self.optimizer.state_dict()
            payload["loss_stats"] = {
                "last_loss": self.last_loss,
                "loss_sum": self._loss_sum,
                "loss_count": self._loss_count,
            }
        torch.save(payload, out)
        return out

    def load(self, path: str | Path, load_optimizer: bool = True) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        validate_checkpoint_config(
            payload,
            {
                "algo": "afterstate_td",
                "arch": self.arch,
                "include_next_piece": self.include_next_piece,
            },
        )
        self.online_net.load_state_dict(payload["online_net"])
        if "target_net" in payload:
            self.target_net.load_state_dict(payload["target_net"])
        else:
            self.target_net.load_state_dict(self.online_net.state_dict())
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        loss_stats = payload.get("loss_stats")
        if isinstance(loss_stats, dict):
            self.last_loss = loss_stats.get("last_loss")
            self._loss_sum = float(loss_stats.get("loss_sum", 0.0))
            self._loss_count = int(loss_stats.get("loss_count", 0))
        self.num_updates = int(payload.get("num_updates", 0))
        self._steps = int(payload.get("steps", 0))
        return payload.get("metadata", {})
