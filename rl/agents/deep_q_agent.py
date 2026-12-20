import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from .agent import Agent, find_dimension

BOARD_ROI = (48, 208, 96, 176)  # (y0, y1, x0, x1): 20x10 tiles of 8x8 px
NEXT_PIECE_ROI = (112, 144, 192, 224)  # (y0, y1, x0, x1): 4x4 tiles next box


def _select_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 frame to uint8 grayscale using integer fixed-point math."""
    return (
        (
            frame[:, :, 0].astype(np.uint16) * 77
            + frame[:, :, 1].astype(np.uint16) * 150
            + frame[:, :, 2].astype(np.uint16) * 29
        )
        >> 8
    ).astype(np.uint8)


_RESIZE_INDEX_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def _resize_gray(gray: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Fast nearest-neighbor resize for 2D uint8 arrays with cached index tables."""
    src_h, src_w = gray.shape
    dst_h, dst_w = size
    key = (src_h, src_w, dst_h, dst_w)
    indices = _RESIZE_INDEX_CACHE.get(key)
    if indices is None:
        row_idx = (np.arange(dst_h) * src_h // dst_h).astype(np.intp)
        col_idx = (np.arange(dst_w) * src_w // dst_w).astype(np.intp)
        indices = (row_idx[:, None], col_idx[None, :])
        _RESIZE_INDEX_CACHE[key] = indices
    return gray[indices]


class QNetwork(nn.Module):
    """Convolutional Q-network following the Nature DQN architecture for 84x84 frames."""

    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x).flatten(start_dim=1)
        return self.head(features)


class DuelingQNetwork(nn.Module):
    """Dueling convolutional Q-network separating state value V(s) and advantage A(s, a)."""

    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x).flatten(start_dim=1)
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class ImpalaResidualBlock(nn.Module):
    """Residual block used in the IMPALA CNN architecture."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ImpalaConvSequence(nn.Module):
    """Downsampling conv + max-pool + two residual blocks (Espeholt et al., 2018)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = ImpalaResidualBlock(out_channels)
        self.res2 = ImpalaResidualBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.conv(x))
        x = self.res1(x)
        return self.res2(x)


class ImpalaQNetwork(nn.Module):
    """IMPALA residual CNN Q-network for 84x84 stacked frames."""

    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            ImpalaConvSequence(in_channels, 16),
            ImpalaConvSequence(16, 32),
            ImpalaConvSequence(32, 32),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 11 * 11, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x).flatten(start_dim=1)
        return self.head(features)


class ReplayBuffer:
    """Memory-efficient circular buffer storing one uint8 frame per step for frame stacking."""

    def __init__(
        self,
        capacity: int,
        frame_shape: tuple[int, int] = (84, 84),
        frame_stack: int = 4,
    ):
        self.capacity = capacity
        self.frame_shape = frame_shape
        self.frame_stack = frame_stack

        self.frames = np.zeros((capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.episode_ends = np.zeros(capacity, dtype=np.bool_)

        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def sampleable_count(self) -> int:
        """Return the number of transitions eligible for sampling."""
        if self._size < 2:
            return 0
        last_written = (self._pos - 1) % self.capacity
        truncated = int(
            np.count_nonzero(
                self.episode_ends[: self._size] & ~self.dones[: self._size]
            )
        )
        last_is_truncated = bool(
            self.episode_ends[last_written] and not self.dones[last_written]
        )
        return max(0, self._size - truncated - (0 if last_is_truncated else 1))

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        episode_end: bool | None = None,
    ) -> None:
        self.frames[self._pos] = state
        self.actions[self._pos] = action
        self.rewards[self._pos] = reward
        self.dones[self._pos] = done
        self.episode_ends[self._pos] = (
            done if episode_end is None else (done or episode_end)
        )
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _gather_stacks(self, end_indices: np.ndarray) -> np.ndarray:
        """Build (B, frame_stack, H, W) stacks without crossing episode boundaries."""
        batch_size = end_indices.shape[0]
        offsets = np.arange(self.frame_stack - 1, -1, -1, dtype=np.int64)
        idx = (end_indices[:, None] - offsets[None, :]) % self.capacity
        valid = np.ones((batch_size, self.frame_stack), dtype=np.bool_)

        for col in range(self.frame_stack - 2, -1, -1):
            cur = idx[:, col + 1]
            prev = idx[:, col]
            wrapped = prev >= cur if self._size < self.capacity else cur == self._pos
            crossed = wrapped | self.episode_ends[prev]
            valid[:, col] = valid[:, col + 1] & ~crossed

        for col in range(self.frame_stack - 2, -1, -1):
            idx[:, col] = np.where(valid[:, col], idx[:, col], idx[:, col + 1])

        return self.frames[idx]

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._size < 2:
            raise ValueError("ReplayBuffer needs at least 2 transitions to sample.")
        # Exclude the most recently written slot and truncated episode ends so
        # non-terminal transitions always have a valid same-episode next_state at idx + 1.
        last_written = (self._pos - 1) % self.capacity
        indices = np.random.randint(0, self._size, size=batch_size, dtype=np.int64)
        bad = (indices == last_written) | (
            self.episode_ends[indices] & ~self.dones[indices]
        )
        if np.any(bad):
            valid_mask = ~(self.episode_ends[: self._size] & ~self.dones[: self._size])
            valid_mask[last_written] = False
            valid_indices = np.flatnonzero(valid_mask)
            if valid_indices.size == 0:
                raise ValueError("ReplayBuffer has no valid transitions to sample.")
            indices[bad] = valid_indices[
                np.random.randint(0, valid_indices.size, size=int(bad.sum()))
            ]

        states = self._gather_stacks(indices)
        dones_bool = self.dones[indices]
        next_indices = np.where(dones_bool, indices, (indices + 1) % self.capacity)
        next_states = self._gather_stacks(next_indices)
        return (
            states,
            self.actions[indices],
            self.rewards[indices],
            next_states,
            dones_bool.astype(np.float32),
        )


class MultiEnvReplayBuffer:
    """Per-environment replay buffers so frame stacks never cross between parallel envs."""

    def __init__(
        self,
        num_envs: int,
        capacity: int,
        frame_shape: tuple[int, int] = (84, 84),
        frame_stack: int = 4,
    ):
        self.num_envs = num_envs
        self.capacity = capacity
        base_cap = max(2, capacity // num_envs)
        self._buffers = [
            ReplayBuffer(base_cap, frame_shape=frame_shape, frame_stack=frame_stack)
            for _ in range(num_envs)
        ]

    def __len__(self) -> int:
        return sum(len(b) for b in self._buffers)

    def push(
        self,
        env_idx: int,
        state: np.ndarray,
        action: int,
        reward: float,
        terminated: bool,
        truncated: bool = False,
    ) -> None:
        self._buffers[env_idx].push(state, action, reward, terminated, truncated)

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eligible = [b for b in self._buffers if b.sampleable_count() > 0]
        if not eligible:
            raise ValueError("MultiEnvReplayBuffer has no sampleable transitions.")
        weights = np.array([b.sampleable_count() for b in eligible], dtype=np.float64)
        weights /= weights.sum()
        counts = np.random.multinomial(batch_size, weights)

        parts = [
            b.sample(int(c)) for b, c in zip(eligible, counts, strict=True) if c > 0
        ]
        return (
            np.concatenate([p[0] for p in parts], axis=0),
            np.concatenate([p[1] for p in parts], axis=0),
            np.concatenate([p[2] for p in parts], axis=0),
            np.concatenate([p[3] for p in parts], axis=0),
            np.concatenate([p[4] for p in parts], axis=0),
        )


class DeepQAgent(Agent):
    """Deep Q-Learning agent with replay buffer, target network, Double DQN, and Huber loss."""

    def __init__(
        self,
        env: gym.Env,
        learning_rate: float = 1e-4,
        discount_factor: float = 0.99,
        buffer_size: int = 50_000,
        batch_size: int = 32,
        min_buffer_size: int = 1_000,
        target_update_freq: int = 1_000,
        train_every: int = 4,
        double_dqn: bool = True,
        dueling: bool = False,
        arch: str | None = None,
        max_grad_norm: float = 10.0,
        frame_stack: int = 4,
        use_roi: bool = True,
        include_next_piece: bool = True,
        num_envs: int = 1,
        device: str | None = None,
    ):
        self.action_space = env.action_space
        if isinstance(self.action_space, gym.spaces.MultiDiscrete):
            self.n_actions = int(self.action_space.nvec[0])
        else:
            self.n_actions = find_dimension(self.action_space)[0]
        self.num_envs = num_envs
        self.gamma = discount_factor
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.target_update_freq = target_update_freq
        self.train_every = train_every
        self.double_dqn = double_dqn
        if arch is None:
            arch = "dueling" if dueling else "nature"
        arch_map = {
            "nature": QNetwork,
            "dueling": DuelingQNetwork,
            "impala": ImpalaQNetwork,
        }
        if arch not in arch_map:
            valid = ", ".join(sorted(arch_map))
            raise ValueError(f"Unknown arch {arch!r}. Valid: {valid}")
        self.arch = arch
        self.dueling = arch == "dueling"
        self.max_grad_norm = max_grad_norm
        self.frame_stack = frame_stack
        self.use_roi = use_roi
        self.include_next_piece = include_next_piece
        self.device = _select_device(device)

        net_cls = arch_map[arch]
        self.online_net = net_cls(self.n_actions, in_channels=frame_stack).to(
            self.device
        )
        self.target_net = net_cls(self.n_actions, in_channels=frame_stack).to(
            self.device
        )
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer: ReplayBuffer | MultiEnvReplayBuffer
        if num_envs > 1:
            self.replay_buffer = MultiEnvReplayBuffer(
                num_envs, buffer_size, frame_shape=(84, 84), frame_stack=frame_stack
            )
        else:
            self.replay_buffer = ReplayBuffer(
                buffer_size, frame_shape=(84, 84), frame_stack=frame_stack
            )
        self._online_stack = np.empty((num_envs, frame_stack, 84, 84), dtype=np.uint8)
        self._env_ended = np.ones(num_envs, dtype=np.bool_)
        self._episode_ended = True
        self._last_state_ref: np.ndarray | None = None
        self._last_frame: np.ndarray | None = None
        self._last_frames: list[np.ndarray] | None = None

        self._env_steps = 0
        self.num_updates = 0
        self.last_loss: float | None = None
        self.loss_history: list[float] = []

    def _preprocess(self, state: np.ndarray) -> np.ndarray:
        """Convert RGB frame to an (84, 84) uint8 grayscale array with optional ROI crop."""
        if not self.use_roi:
            return _resize_gray(_rgb_to_gray(state), (84, 84))

        by0, by1, bx0, bx1 = BOARD_ROI
        board_gray = _rgb_to_gray(state[by0:by1, bx0:bx1])
        if not self.include_next_piece:
            return _resize_gray(board_gray, (84, 84))

        canvas = np.zeros((84, 84), dtype=np.uint8)
        canvas[:, :60] = _resize_gray(board_gray, (84, 60))
        ny0, ny1, nx0, nx1 = NEXT_PIECE_ROI
        next_gray = _rgb_to_gray(state[ny0:ny1, nx0:nx1])
        canvas[:24, 60:84] = _resize_gray(next_gray, (24, 24))
        return canvas

    def reset_episode(self) -> None:
        """Clear per-episode online frame stack and preprocessing cache."""
        self._episode_ended = True
        self._env_ended[:] = True
        self._last_state_ref = None
        self._last_frame = None
        self._last_frames = None

    def reset_env(self, env_idx: int) -> None:
        """Mark a single parallel environment slot as starting a new episode."""
        self._env_ended[env_idx] = True

    def _push_online_frame(self, frame: np.ndarray, env_idx: int = 0) -> None:
        if env_idx == 0 and self._episode_ended:
            self._env_ended[0] = True
            self._episode_ended = False
        if self._env_ended[env_idx]:
            self._online_stack[env_idx] = frame
            self._env_ended[env_idx] = False
        else:
            self._online_stack[env_idx, :-1] = self._online_stack[env_idx, 1:]
            self._online_stack[env_idx, -1] = frame

    def pick_actions(
        self, states: np.ndarray, exploration_factor: float = 0.0
    ) -> np.ndarray:
        """Select actions for a batch of parallel environments in one forward pass."""
        frames = [self._preprocess(states[i]) for i in range(self.num_envs)]
        self._last_frames = frames
        for i, frame in enumerate(frames):
            self._push_online_frame(frame, env_idx=i)

        rand_mask = np.random.random(self.num_envs) < exploration_factor
        actions = np.empty(self.num_envs, dtype=np.int64)
        if not np.all(rand_mask):
            with torch.no_grad():
                q_values = self.online_net(self._to_tensor(self._online_stack))
            greedy = torch.argmax(q_values, dim=1).cpu().numpy()
            actions[~rand_mask] = greedy[~rand_mask]
        if np.any(rand_mask):
            actions[rand_mask] = np.random.randint(
                0, self.n_actions, size=int(rand_mask.sum())
            )
        return actions

    def update_policy_batch(
        self,
        old_states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        terminateds: np.ndarray,
        truncateds: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> None:
        """Push transitions from parallel envs and run scheduled optimization steps."""
        assert isinstance(self.replay_buffer, MultiEnvReplayBuffer)
        frames = (
            self._last_frames
            if self._last_frames is not None
            else [self._preprocess(old_states[i]) for i in range(self.num_envs)]
        )
        for i in range(self.num_envs):
            if active_mask is not None and not active_mask[i]:
                continue
            self._env_steps += 1
            term = bool(terminateds[i])
            trunc = bool(truncateds[i])
            self.replay_buffer.push(
                i, frames[i], int(actions[i]), float(rewards[i]), term, trunc
            )
            if term or trunc:
                self._env_ended[i] = True
            if (
                len(self.replay_buffer) >= self.min_buffer_size
                and self._env_steps % self.train_every == 0
            ):
                self._optimize_step()

    def _to_tensor(self, states: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(states).to(self.device, dtype=torch.float32) / 255.0

    def pick_action(self, current_state, exploration_factor: float = 0.0) -> int:
        frame = self._preprocess(current_state)
        self._last_state_ref = current_state
        self._last_frame = frame
        self._push_online_frame(frame)
        if random.random() < exploration_factor:
            return int(self.action_space.sample())
        with torch.no_grad():
            q_values = self.online_net(self._to_tensor(self._online_stack[:1]))
        return int(torch.argmax(q_values, dim=1).item())

    def _optimize_step(self) -> float:
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        states_t = self._to_tensor(states)
        next_states_t = self._to_tensor(next_states)
        actions_t = torch.from_numpy(actions).to(self.device).unsqueeze(1)
        rewards_t = torch.from_numpy(rewards).to(self.device).unsqueeze(1)
        dones_t = torch.from_numpy(dones).to(self.device).unsqueeze(1)

        q_values = self.online_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.online_net(next_states_t).argmax(
                    dim=1, keepdim=True
                )
                next_q = self.target_net(next_states_t).gather(1, next_actions)
            else:
                next_q = self.target_net(next_states_t).max(dim=1, keepdim=True).values
            targets = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.num_updates += 1
        if self.num_updates % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        loss_value = float(loss.item())
        self.last_loss = loss_value
        self.loss_history.append(loss_value)
        return loss_value

    def update_policy(
        self,
        old_state,
        action,
        new_state,
        reward,
        done: bool = False,
        truncated: bool = False,
    ) -> None:
        self._env_steps += 1
        if old_state is self._last_state_ref and self._last_frame is not None:
            s = self._last_frame
        else:
            s = self._preprocess(old_state)
        episode_end = bool(done or truncated)
        self.replay_buffer.push(
            s, int(action), float(reward), bool(done), episode_end=episode_end
        )
        if episode_end:
            self.reset_episode()

        if (
            len(self.replay_buffer) >= self.min_buffer_size
            and self._env_steps % self.train_every == 0
        ):
            self._optimize_step()

    def save(
        self,
        path: str | Path,
        metadata: dict | None = None,
        include_optimizer: bool = True,
    ) -> Path:
        """Persist model weights (and optionally target/optimizer state) to a checkpoint file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "online_net": self.online_net.state_dict(),
            "num_updates": self.num_updates,
            "env_steps": self._env_steps,
            "config": {
                "arch": self.arch,
                "dueling": self.dueling,
                "double_dqn": self.double_dqn,
                "n_actions": self.n_actions,
                "frame_stack": self.frame_stack,
                "use_roi": self.use_roi,
                "include_next_piece": self.include_next_piece,
            },
            "metadata": metadata or {},
        }
        if include_optimizer:
            payload["target_net"] = self.target_net.state_dict()
            payload["optimizer"] = self.optimizer.state_dict()
        torch.save(payload, out)
        return out

    def load(self, path: str | Path, load_optimizer: bool = True) -> dict:
        """Load model weights (and optionally optimizer state) from a checkpoint file."""
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.online_net.load_state_dict(payload["online_net"])
        if "target_net" in payload:
            self.target_net.load_state_dict(payload["target_net"])
        else:
            self.target_net.load_state_dict(self.online_net.state_dict())
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.num_updates = int(payload.get("num_updates", 0))
        self._env_steps = int(payload.get("env_steps", 0))
        return payload.get("metadata", {})
