"""Afterstate CNN Value Network agent for placement-level Tetris Deep RL."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rl.environments.placements import (
    BOARD_COLS,
    BOARD_ROWS,
    NUM_PIECE_TYPES,
    Placement,
)

from .vision import select_device, validate_checkpoint_config


class AfterstateNet(nn.Module):
    """Compact CNN scoring (20, 10) binary Tetris afterstates + optional next-piece one-hot."""

    def __init__(self, include_next_piece: bool = True):
        super().__init__()
        self.include_next_piece = include_next_piece
        # Preserve 1-cell resolution (holes/wells) with stride=1 on the first two convs.
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        conv_out_dim = 64 * (BOARD_ROWS // 2) * (BOARD_COLS // 2)  # 64 * 10 * 5 = 3200
        fc_in = conv_out_dim + (NUM_PIECE_TYPES if include_next_piece else 0)
        self.head = nn.Sequential(
            nn.Linear(fc_in, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(
        self, boards: torch.Tensor, next_pieces: torch.Tensor | None = None
    ) -> torch.Tensor:
        feat = self.conv(boards).flatten(start_dim=1)
        if self.include_next_piece:
            if next_pieces is None:
                raise ValueError("next_pieces is required when include_next_piece=True")
            feat = torch.cat([feat, next_pieces], dim=1)
        return self.head(feat).squeeze(-1)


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
    ) -> None:
        self.boards[self._pos] = board
        self.next_pieces[self._pos] = next_piece
        self.rewards[self._pos] = reward
        self.next_boards[self._pos] = next_board
        self.next_next_pieces[self._pos] = next_next_piece
        self.dones[self._pos] = 1.0 if done else 0.0
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = np.random.randint(0, self._size, size=batch_size, dtype=np.int64)
        return (
            self.boards[idx],
            self.next_pieces[idx],
            self.rewards[idx],
            self.next_boards[idx],
            self.next_next_pieces[idx],
            self.dones[idx],
        )


def _one_hot_pieces(indices: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(indices).to(device, dtype=torch.int64)
    return torch.nn.functional.one_hot(t, num_classes=NUM_PIECE_TYPES).to(torch.float32)


class AfterstateAgent:
    """Off-policy Afterstate Double-TD agent scoring legal Tetris board placements."""

    def __init__(
        self,
        *,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        buffer_size: int = 100_000,
        batch_size: int = 256,
        min_buffer_size: int = 1_000,
        target_update_freq: int = 500,
        train_every: int = 1,
        max_grad_norm: float = 10.0,
        include_next_piece: bool = True,
        line_weight: float = 1.0,
        survival_bonus: float = 0.1,
        device: str | None = None,
    ):
        self.gamma = gamma
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.target_update_freq = target_update_freq
        self.train_every = train_every
        self.max_grad_norm = max_grad_norm
        self.include_next_piece = include_next_piece
        self.line_weight = line_weight
        self.survival_bonus = survival_bonus
        self.device = select_device(device)

        self.online_net = AfterstateNet(include_next_piece=include_next_piece).to(
            self.device
        )
        self.target_net = AfterstateNet(include_next_piece=include_next_piece).to(
            self.device
        )
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = AfterstateReplayBuffer(capacity=buffer_size)

        self._steps = 0
        self.num_updates = 0
        self.last_loss: float | None = None
        self._loss_sum = 0.0
        self._loss_count = 0

    @property
    def mean_loss(self) -> float | None:
        if self._loss_count == 0:
            return None
        return self._loss_sum / self._loss_count

    def _immediate_reward(self, placement: Placement) -> float:
        return self.survival_bonus + self.line_weight * float(
            placement.lines_cleared**2
        )

    def select_placement(
        self,
        placements: list[Placement],
        next_piece_type: int,
        exploration_factor: float = 0.0,
    ) -> tuple[Placement, Placement, float]:
        """Return `(chosen_placement, greedy_placement, greedy_immediate_reward)`."""
        if not placements:
            raise ValueError("Cannot select from empty placements list.")

        boards = np.stack([p.board for p in placements], axis=0)[:, None, :, :]
        next_arr = np.full(len(placements), next_piece_type, dtype=np.int64)
        imm_rewards = np.array(
            [self._immediate_reward(p) for p in placements], dtype=np.float32
        )

        with torch.no_grad():
            b_t = torch.from_numpy(boards).to(self.device, dtype=torch.float32)
            n_t = (
                _one_hot_pieces(next_arr, self.device)
                if self.include_next_piece
                else None
            )
            values = self.online_net(b_t, n_t).cpu().numpy()

        scores = imm_rewards + self.gamma * values
        greedy_idx = int(np.argmax(scores))
        greedy_p = placements[greedy_idx]
        greedy_r = float(imm_rewards[greedy_idx])

        if exploration_factor > 0.0 and random.random() < exploration_factor:
            chosen_p = placements[random.randrange(len(placements))]
        else:
            chosen_p = greedy_p
        return chosen_p, greedy_p, greedy_r

    def push_and_train(
        self,
        board: np.ndarray,
        next_piece: int,
        reward: float,
        next_board: np.ndarray,
        next_next_piece: int,
        done: bool,
    ) -> float | None:
        """Store an afterstate transition and run a scheduled TD update."""
        self.replay_buffer.push(
            board, next_piece, reward, next_board, next_next_piece, done
        )
        self._steps += 1
        if (
            len(self.replay_buffer) >= self.min_buffer_size
            and self._steps % self.train_every == 0
        ):
            return self._optimize_step()
        return None

    def _optimize_step(self) -> float:
        boards, next_p, rewards, next_boards, next_next_p, dones = (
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

        preds = self.online_net(b_t, np_t)
        with torch.no_grad():
            next_v = self.target_net(nb_t, nnp_t)
            targets = r_t + self.gamma * next_v * (1.0 - d_t)

        loss = self.loss_fn(preds, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.num_updates += 1
        if self.num_updates % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        val = float(loss.item())
        self.last_loss = val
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
