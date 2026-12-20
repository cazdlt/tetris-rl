import gymnasium as gym
import numpy as np
import torch
from torch import nn

from .agent import find_dimension

OBS_SIZE = 84
OBS_SHAPE = (OBS_SIZE, OBS_SIZE)
BOARD_ROI = (48, 208, 96, 176)  # (y0, y1, x0, x1): 20x10 tiles of 8x8 px
NEXT_PIECE_ROI = (112, 144, 192, 224)  # (y0, y1, x0, x1): 4x4 tiles next box

_RESIZE_INDEX_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def select_device(device: str | None = None) -> torch.device:
    """Select an explicit torch device, preferring MPS on Apple Silicon."""
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_n_actions(action_space: gym.Space) -> int:
    """Return the discrete action count for Discrete or MultiDiscrete spaces."""
    if isinstance(action_space, gym.spaces.MultiDiscrete):
        return int(action_space.nvec[0])
    return find_dimension(action_space)[0]


def rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 frame to uint8 grayscale using integer fixed-point math."""
    return (
        (
            frame[:, :, 0].astype(np.uint16) * 77
            + frame[:, :, 1].astype(np.uint16) * 150
            + frame[:, :, 2].astype(np.uint16) * 29
        )
        >> 8
    ).astype(np.uint8)


def resize_gray(gray: np.ndarray, size: tuple[int, int]) -> np.ndarray:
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


def preprocess_frame(
    state: np.ndarray,
    *,
    use_roi: bool = True,
    include_next_piece: bool = True,
) -> np.ndarray:
    """Convert an RGB frame to an (84, 84) uint8 grayscale array with optional ROI crop."""
    if not use_roi:
        return resize_gray(rgb_to_gray(state), OBS_SHAPE)

    by0, by1, bx0, bx1 = BOARD_ROI
    board_gray = rgb_to_gray(state[by0:by1, bx0:bx1])
    if not include_next_piece:
        return resize_gray(board_gray, OBS_SHAPE)

    canvas = np.zeros(OBS_SHAPE, dtype=np.uint8)
    canvas[:, :60] = resize_gray(board_gray, (OBS_SIZE, 60))
    ny0, ny1, nx0, nx1 = NEXT_PIECE_ROI
    next_gray = rgb_to_gray(state[ny0:ny1, nx0:nx1])
    canvas[:24, 60:OBS_SIZE] = resize_gray(next_gray, (24, 24))
    return canvas


class FrameStackState:
    """Per-environment online frame-stack buffer shared by pixel-based RL agents."""

    def __init__(
        self,
        num_envs: int,
        frame_stack: int = 4,
        *,
        use_roi: bool = True,
        include_next_piece: bool = True,
    ):
        self.num_envs = num_envs
        self.frame_stack = frame_stack
        self.use_roi = use_roi
        self.include_next_piece = include_next_piece
        self.buffer = np.empty((num_envs, frame_stack, *OBS_SHAPE), dtype=np.uint8)
        self.env_ended = np.ones(num_envs, dtype=np.bool_)

    def preprocess(self, state: np.ndarray) -> np.ndarray:
        """Preprocess a single RGB observation into (84, 84) uint8."""
        return preprocess_frame(
            state,
            use_roi=self.use_roi,
            include_next_piece=self.include_next_piece,
        )

    def reset_all(self) -> None:
        """Mark every environment slot as starting a new episode."""
        self.env_ended[:] = True

    def reset_env(self, env_idx: int) -> None:
        """Mark a single environment slot as starting a new episode."""
        self.env_ended[env_idx] = True

    def push_frame(self, frame: np.ndarray, env_idx: int = 0) -> None:
        """Push one preprocessed frame into slot `env_idx`, duplicating on episode start."""
        if self.env_ended[env_idx]:
            self.buffer[env_idx] = frame
            self.env_ended[env_idx] = False
        else:
            self.buffer[env_idx, :-1] = self.buffer[env_idx, 1:]
            self.buffer[env_idx, -1] = frame

    def push_obs_batch(
        self,
        obs_batch: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> list[np.ndarray | None]:
        """Preprocess and push observations for active environments only."""
        frames: list[np.ndarray | None] = [None] * self.num_envs
        for i in range(self.num_envs):
            if active_mask is not None and not active_mask[i]:
                continue
            frame = self.preprocess(obs_batch[i])
            frames[i] = frame
            self.push_frame(frame, env_idx=i)
        return frames

    def peek_obs_batch(
        self,
        obs_batch: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return stacked observations including `obs_batch` without mutating internal state."""
        out = self.buffer.copy()
        for i in range(self.num_envs):
            if active_mask is not None and not active_mask[i]:
                continue
            frame = self.preprocess(obs_batch[i])
            if self.env_ended[i]:
                out[i] = frame
            else:
                out[i, :-1] = out[i, 1:]
                out[i, -1] = frame
        return out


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


def to_normalized_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert a uint8 numpy image batch to float32 tensor scaled to [0, 1]."""
    return torch.from_numpy(arr).to(device, dtype=torch.float32) / 255.0


def validate_checkpoint_config(payload: dict, expected: dict[str, object]) -> None:
    """Fail fast if a checkpoint was saved with an incompatible agent config."""
    cfg = payload.get("config")
    if not isinstance(cfg, dict):
        return
    mismatches = [
        f"{k}: expected {v!r}, got {cfg[k]!r}"
        for k, v in expected.items()
        if k in cfg and cfg[k] != v
    ]
    if mismatches:
        raise ValueError("Incompatible checkpoint config: " + "; ".join(mismatches))
