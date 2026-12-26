"""On-policy Afterstate PPO agent (KataGo-style ResNet) for placement-level Tetris RL."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from rl.environments.placements import (
    BOARD_COLS,
    BOARD_ROWS,
    NUM_PIECE_TYPES,
    SPAWN_ORIENTATIONS,
    Placement,
    compute_line_reward,
    enumerate_placements,
    gravity_frames_for_level,
)

try:
    import tetris_rs as _tetris_rs

    _enumerate_placements_rs = getattr(_tetris_rs, "enumerate_placements_rs", None)
except ImportError:
    _enumerate_placements_rs = None

from .afterstate_agent import _one_hot_pieces, _ResBlock
from .runtime import (
    RuntimeConfig,
    apply_backend_flags,
    autocast_context,
    format_board_tensor,
    make_adam,
    prepare_module,
    resolve_runtime_config,
)
from .vision import validate_checkpoint_config

LEVEL_FEATURE_DIM = 2
_INV_GRAVITY_LUT = np.array(
    [1.0 / gravity_frames_for_level(lv) for lv in range(30)], dtype=np.float32
)


def _level_features_tensor(levels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Build observable `(N, 2)` level features: `(min(lvl, 29)/29, 1/gravity_frames)`."""
    clamped = np.clip(levels, 0, 29)
    lvl_norm = clamped.astype(np.float32) / 29.0
    inv_g = _INV_GRAVITY_LUT[clamped]
    arr = np.stack([lvl_norm, inv_g], axis=1)
    return torch.from_numpy(arr).to(device)


def hl_gauss_targets(
    targets: torch.Tensor,
    edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Project continuous targets onto categorical bin probabilities (Farebrother et al., 2024)."""
    low = edges[0]
    high = edges[-1]
    clipped = targets.clamp(low, high).unsqueeze(-1)
    cdf = torch.special.erf((edges.unsqueeze(0) - clipped) / (math.sqrt(2.0) * sigma))
    probs = 0.5 * (cdf[:, 1:] - cdf[:, :-1])
    probs = probs.clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


class AfterstateActorCritic(nn.Module):
    """KataGo-style ResNet backbone with separate scalar actor and critic afterstate heads."""

    def __init__(
        self,
        include_next_piece: bool = True,
        include_level_features: bool = False,
        channels: int = 64,
        num_blocks: int = 4,
        critic_mode: str = "smooth_l1",
        hl_num_bins: int = 61,
        hl_v_min: float = -10.0,
        hl_v_max: float = 300.0,
    ):
        super().__init__()
        if critic_mode not in ("smooth_l1", "hl_gauss"):
            raise ValueError(
                f"Unknown critic_mode {critic_mode!r}. Valid: smooth_l1, hl_gauss"
            )
        self.include_next_piece = include_next_piece
        self.include_level_features = include_level_features
        self.channels = channels
        self.num_blocks = num_blocks
        self.critic_mode = critic_mode
        self.hl_num_bins = hl_num_bins
        self.hl_v_min = hl_v_min
        self.hl_v_max = hl_v_max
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

        fc_in = (
            2 * channels
            + 8 * BOARD_ROWS
            + 8 * BOARD_COLS
            + 2 * BOARD_ROWS * BOARD_COLS
            + (NUM_PIECE_TYPES if include_next_piece else 0)
            + (LEVEL_FEATURE_DIM if include_level_features else 0)
        )
        critic_dim = hl_num_bins if critic_mode == "hl_gauss" else 1
        actor_out = nn.Linear(128, 1)
        critic_out = nn.Linear(128, critic_dim)
        # Small final init keeps initial policy close to uniform over legal placements.
        nn.init.orthogonal_(actor_out.weight, gain=0.01)
        nn.init.zeros_(actor_out.bias)
        nn.init.orthogonal_(
            critic_out.weight, gain=0.01 if critic_mode == "hl_gauss" else 1.0
        )
        nn.init.zeros_(critic_out.bias)
        self.actor_head = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            actor_out,
        )
        self.critic_head = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            critic_out,
        )
        if critic_mode == "hl_gauss":
            edges = torch.linspace(hl_v_min, hl_v_max, hl_num_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_width = (hl_v_max - hl_v_min) / hl_num_bins
            self.register_buffer("hl_edges", edges)
            self.register_buffer("hl_centers", centers)
            self.hl_sigma = 0.75 * bin_width
            # Center initial distribution near 0.0 instead of the midpoint of [v_min, v_max].
            with torch.no_grad():
                init_p = hl_gauss_targets(
                    torch.tensor([0.0]), edges, max(self.hl_sigma, 1e-3)
                )[0]
                critic_out.bias.copy_(torch.log(init_p.clamp_min(1e-6)))
        else:
            self.hl_sigma = 0.0

    def encode_boards(self, boards: torch.Tensor) -> torch.Tensor:
        """Extract board features independent of `next_pieces`."""
        x = self.blocks(self.stem(boards))
        g_mean = x.mean(dim=(2, 3))
        g_max = x.amax(dim=(2, 3))
        row_feat = self.row_proj(x.mean(dim=3)).flatten(start_dim=1)
        col_feat = self.col_proj(x.mean(dim=2)).flatten(start_dim=1)
        spatial_feat = self.spatial_proj(x).flatten(start_dim=1)
        return torch.cat([g_mean, g_max, row_feat, col_feat, spatial_feat], dim=1)

    def _concat_context(
        self,
        features: torch.Tensor,
        next_pieces: torch.Tensor | None,
        level_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [features]
        if self.include_next_piece:
            if next_pieces is None:
                raise ValueError("next_pieces is required when include_next_piece=True")
            parts.append(next_pieces)
        if self.include_level_features:
            if level_feats is None:
                raise ValueError(
                    "level_feats is required when include_level_features=True"
                )
            parts.append(level_feats)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def actor_from_features(
        self,
        features: torch.Tensor,
        next_pieces: torch.Tensor | None = None,
        level_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return scalar placement logits from encoded board features."""
        return self.actor_head(
            self._concat_context(features, next_pieces, level_feats)
        ).squeeze(-1)

    def _critic_scalar(self, raw: torch.Tensor) -> torch.Tensor:
        if self.critic_mode == "hl_gauss":
            probs = torch.softmax(raw.float(), dim=-1)
            centers = self.get_buffer("hl_centers").float()
            return (probs * centers).sum(dim=-1)
        return raw.squeeze(-1)

    def critic_from_features(
        self,
        features: torch.Tensor,
        next_pieces: torch.Tensor | None = None,
        level_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return scalar afterstate value estimates from encoded board features."""
        raw = self.critic_head(self._concat_context(features, next_pieces, level_feats))
        return self._critic_scalar(raw)

    def score_both_from_features(
        self,
        features: torch.Tensor,
        next_pieces: torch.Tensor | None = None,
        level_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logits, values)` in a single pass over shared head inputs."""
        inp = self._concat_context(features, next_pieces, level_feats)
        raw_v = self.critic_head(inp)
        return (
            self.actor_head(inp).squeeze(-1),
            self._critic_scalar(raw_v),
        )

    def score_both_raw_from_features(
        self,
        features: torch.Tensor,
        next_pieces: torch.Tensor | None = None,
        level_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(actor_logits, scalar_values, raw_critic_outputs)` in one pass."""
        inp = self._concat_context(features, next_pieces, level_feats)
        raw_v = self.critic_head(inp)
        return (
            self.actor_head(inp).squeeze(-1),
            self._critic_scalar(raw_v),
            raw_v,
        )

    def forward(
        self,
        boards: torch.Tensor,
        next_pieces: torch.Tensor | None = None,
        level_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode boards and return `(actor_logits, scalar_values, raw_critic_outputs)`."""
        feats = self.encode_boards(boards)
        return self.score_both_raw_from_features(feats, next_pieces, level_feats)


@dataclass(slots=True)
class RolloutStep:
    """Single placement-level on-policy decision stored for PPO updates."""

    cand_boards: np.ndarray  # (K, 20, 10) uint8
    next_piece: int
    action_idx: int
    old_log_prob: float
    value_before: float  # V_old(prev_state), independent of action_idx
    value_after: float  # V_old(chosen_afterstate, next_piece)
    reward: float
    done: bool
    level: int = 0


def compute_afterstate_gae(
    steps: list[RolloutStep],
    *,
    gamma: float,
    gae_lambda: float,
    last_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unbiased policy advantages and afterstate TD(lambda) critic targets.

    - Policy advantage for action `a_t`: uses `value_before` (which is strictly
      independent of `a_t`) and `value_after` / future rewards.
    - Critic target for chosen afterstate `(s'_t, n_t)`: discounted return
      accumulated strictly *after* step `t` (starting at `r_{t+1}`).
    """
    n = len(steps)
    advantages = np.zeros(n, dtype=np.float32)
    after_returns = np.zeros(n, dtype=np.float32)

    gae_after = 0.0
    for t in range(n - 1, -1, -1):
        s = steps[t]
        non_term = 0.0 if s.done else 1.0
        if s.done:
            # Terminal step: critic target is masked out during loss.
            after_returns[t] = 0.0
            advantages[t] = s.reward - s.value_before
            gae_after = 0.0
        else:
            if t == n - 1:
                after_ret_lam = last_value
                gae_after = 0.0
            else:
                r_next = steps[t + 1].reward
                nt_next = 0.0 if steps[t + 1].done else 1.0
                v_next_after = steps[t + 1].value_after
                delta_after = r_next + gamma * v_next_after * nt_next - s.value_after
                gae_after = delta_after + gamma * gae_lambda * nt_next * gae_after
                after_ret_lam = s.value_after + gae_after
            after_returns[t] = after_ret_lam
            # Advantage of choosing a_t uses V_before(t), strictly independent of a_t.
            advantages[t] = s.reward + gamma * after_ret_lam * non_term - s.value_before
    return advantages, after_returns


class AfterstatePPOAgent:
    """On-policy PPO agent scoring variable-length legal Tetris afterstates."""

    def __init__(
        self,
        *,
        channels: int = 64,
        num_blocks: int = 4,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 1.0,
        update_epochs: int = 4,
        minibatch_size: int = 16,
        vf_loss_beta: float = 10.0,
        critic_mode: str = "smooth_l1",
        hl_num_bins: int = 61,
        hl_v_min: float = -10.0,
        hl_v_max: float = 300.0,
        include_next_piece: bool = True,
        include_level_features: bool = False,
        line_weight: float = 2.0,
        reward_mode: str = "nes",
        survival_bonus: float = 0.01,
        device: str | None = None,
        runtime: RuntimeConfig | None = None,
    ):
        self.channels = channels
        self.num_blocks = num_blocks
        self.critic_mode = critic_mode
        self.hl_num_bins = hl_num_bins
        self.hl_v_min = hl_v_min
        self.hl_v_max = hl_v_max
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.include_next_piece = include_next_piece
        self.include_level_features = include_level_features
        self.line_weight = line_weight
        self.reward_mode = reward_mode
        self.survival_bonus = survival_bonus

        self.runtime = (
            runtime if runtime is not None else resolve_runtime_config(device)
        )
        self.device = self.runtime.device
        apply_backend_flags(self.runtime)

        net = AfterstateActorCritic(
            include_next_piece=include_next_piece,
            include_level_features=include_level_features,
            channels=channels,
            num_blocks=num_blocks,
            critic_mode=critic_mode,
            hl_num_bins=hl_num_bins,
            hl_v_min=hl_v_min,
            hl_v_max=hl_v_max,
        )
        raw_net, exec_net = prepare_module(net, self.runtime)
        self._raw_net: AfterstateActorCritic = cast(AfterstateActorCritic, raw_net)
        self.net: nn.Module = exec_net
        self.optimizer = make_adam(
            self._raw_net.parameters(), lr=learning_rate, cfg=self.runtime
        )
        self.vf_loss_fn = nn.SmoothL1Loss(beta=vf_loss_beta)

        self.num_updates = 0
        self.last_stats: dict[str, float] = {}

    def _immediate_reward(self, placement: Placement, level: int = 0) -> float:
        return self.survival_bonus + compute_line_reward(
            placement.lines_cleared,
            line_weight=self.line_weight,
            reward_mode=self.reward_mode,
            level=level,
        )

    def _immediate_rewards_from_lines(
        self, lines_cleared: np.ndarray, level: int = 0
    ) -> np.ndarray:
        """Vectorized immediate rewards for an array of `lines_cleared` values."""
        lut = np.array(
            [
                self.survival_bonus
                + compute_line_reward(
                    d,
                    line_weight=self.line_weight,
                    reward_mode=self.reward_mode,
                    level=level,
                )
                for d in range(5)
            ],
            dtype=np.float32,
        )
        return lut[np.clip(lines_cleared, 0, 4)]

    def _score_candidates(
        self, boards: np.ndarray, next_piece_type: int, current_level: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            b_t = torch.from_numpy(boards[:, None, :, :]).to(
                self.device, dtype=torch.float32
            )
            b_t = format_board_tensor(b_t, self.runtime)
            n_t = (
                _one_hot_pieces(
                    np.full(len(boards), next_piece_type, dtype=np.int64), self.device
                )
                if self.include_next_piece
                else None
            )
            lvl_t = (
                _level_features_tensor(
                    np.full(len(boards), current_level, dtype=np.int64), self.device
                )
                if self.include_level_features
                else None
            )
            with autocast_context(self.runtime):
                logits, values, _ = self.net(b_t, n_t, lvl_t)
            return logits.float().cpu().numpy(), values.float().cpu().numpy()

    def _score_expected_next_values(
        self, boards: np.ndarray, prev_piece_type: int, current_level: int = 0
    ) -> np.ndarray:
        """Expect critic `V(s'', next)` over NES 1-reroll 3rd-piece probabilities."""
        n_boards = len(boards)
        with torch.no_grad():
            b_t = torch.from_numpy(boards[:, None, :, :]).to(
                self.device, dtype=torch.float32
            )
            b_t = format_board_tensor(b_t, self.runtime)
            lvl_t_1 = (
                _level_features_tensor(
                    np.full(n_boards, current_level, dtype=np.int64), self.device
                )
                if self.include_level_features
                else None
            )
            with autocast_context(self.runtime):
                feats = self._raw_net.encode_boards(b_t)
                if not self.include_next_piece:
                    vals_1 = self._raw_net.critic_from_features(feats, None, lvl_t_1)
                    return vals_1.float().cpu().numpy()
                feats_7 = feats.repeat(NUM_PIECE_TYPES, 1)
                lvl_t_7 = (
                    lvl_t_1.repeat(NUM_PIECE_TYPES, 1) if lvl_t_1 is not None else None
                )
                piece_ids = torch.arange(
                    NUM_PIECE_TYPES, device=self.device, dtype=torch.int64
                ).repeat_interleave(n_boards)
                piece_oh = torch.nn.functional.one_hot(
                    piece_ids, num_classes=NUM_PIECE_TYPES
                ).to(torch.float32)
                vals = self._raw_net.critic_from_features(
                    feats_7, piece_oh, lvl_t_7
                ).view(NUM_PIECE_TYPES, n_boards)
            weights = torch.full(
                (NUM_PIECE_TYPES, 1),
                8.0 / 49.0,
                device=self.device,
                dtype=torch.float32,
            )
            weights[prev_piece_type, 0] = 1.0 / 49.0
            return (vals.float() * weights).sum(dim=0).cpu().numpy()

    def select_placement(
        self,
        placements: list[Placement],
        next_piece_type: int,
        *,
        greedy: bool = False,
        current_level: int = 0,
        cand_boards: np.ndarray | None = None,
    ) -> tuple[Placement, int, float, float, float]:
        """Select a placement and return `(placement, idx, log_prob, value_before, value_after)`."""
        if not placements:
            raise ValueError("Cannot select from empty placements list.")

        boards = (
            cand_boards
            if cand_boards is not None
            else np.stack([p.board for p in placements], axis=0)
        )
        logits_np, values_np = self._score_candidates(
            boards, next_piece_type, current_level=current_level
        )
        imm_np = np.array(
            [self._immediate_reward(p, level=current_level) for p in placements],
            dtype=np.float32,
        )

        # Shift for numerical stability.
        shifted = logits_np - logits_np.max()
        exp_l = np.exp(shifted)
        probs = exp_l / exp_l.sum()
        # Policy-weighted before-state value baseline (strictly independent of sampled action).
        value_before = float(np.sum(probs * (imm_np + self.gamma * values_np)))

        if greedy:
            action_idx = int(np.argmax(logits_np))
            log_prob = float(np.log(max(probs[action_idx], 1e-12)))
        else:
            dist = Categorical(logits=torch.from_numpy(logits_np))
            act_t = dist.sample()
            action_idx = int(act_t.item())
            log_prob = float(dist.log_prob(act_t).item())

        return (
            placements[action_idx],
            action_idx,
            log_prob,
            value_before,
            float(values_np[action_idx]),
        )

    def select_placements_batch(
        self,
        boards_batch: list[np.ndarray],
        lines_cleared_batch: list[np.ndarray],
        next_piece_types: list[int],
        *,
        greedy: bool = False,
        current_levels: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score and sample placements across multiple environments in one forward pass.

        Returns `(action_indices, log_probs, values_before, values_after)` with dtypes
        `(int64, float32, float32, float32)` and shape `(N,)`.
        """
        n_envs = len(boards_batch)
        if n_envs == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )
        if len(lines_cleared_batch) != n_envs or len(next_piece_types) != n_envs:
            raise ValueError(
                "boards_batch, lines_cleared_batch, and next_piece_types must have the same length."
            )
        if current_levels is not None and len(current_levels) != n_envs:
            raise ValueError("current_levels must match boards_batch length.")

        counts = [len(b) for b in boards_batch]
        if any(c == 0 for c in counts):
            raise ValueError("Cannot select from empty placements batch entry.")

        levels_list = [0] * n_envs if current_levels is None else current_levels
        boards_flat = np.concatenate(boards_batch, axis=0)
        counts_arr = np.asarray(counts, dtype=np.int64)
        next_flat = np.repeat(np.asarray(next_piece_types, dtype=np.int64), counts_arr)
        levels_flat = np.repeat(np.asarray(levels_list, dtype=np.int64), counts_arr)

        with torch.no_grad():
            b_t = torch.from_numpy(boards_flat[:, None, :, :]).to(
                self.device, dtype=torch.float32
            )
            b_t = format_board_tensor(b_t, self.runtime)
            n_t = (
                _one_hot_pieces(next_flat, self.device)
                if self.include_next_piece
                else None
            )
            lvl_t = (
                _level_features_tensor(levels_flat, self.device)
                if self.include_level_features
                else None
            )
            with autocast_context(self.runtime):
                logits_t, values_t, _ = self.net(b_t, n_t, lvl_t)
            logits_flat = logits_t.float().cpu().numpy()
            values_flat = values_t.float().cpu().numpy()

        action_indices = np.empty(n_envs, dtype=np.int64)
        log_probs = np.empty(n_envs, dtype=np.float32)
        values_before = np.empty(n_envs, dtype=np.float32)
        values_after = np.empty(n_envs, dtype=np.float32)

        offset = 0
        for i, cnt in enumerate(counts):
            end = offset + cnt
            logits_i = logits_flat[offset:end]
            values_i = values_flat[offset:end]
            imm_i = self._immediate_rewards_from_lines(
                lines_cleared_batch[i], level=int(levels_list[i])
            )

            shifted = logits_i - logits_i.max()
            exp_l = np.exp(shifted)
            probs = exp_l / exp_l.sum()
            values_before[i] = float(np.sum(probs * (imm_i + self.gamma * values_i)))

            if greedy:
                action_idx = int(np.argmax(logits_i))
                log_prob = float(np.log(max(probs[action_idx], 1e-12)))
            else:
                dist = Categorical(logits=torch.from_numpy(logits_i))
                act_t = dist.sample()
                action_idx = int(act_t.item())
                log_prob = float(dist.log_prob(act_t).item())

            action_indices[i] = action_idx
            log_probs[i] = log_prob
            values_after[i] = float(values_i[action_idx])
            offset = end

        return action_indices, log_probs, values_before, values_after

    def select_placement_2ply(
        self,
        placements: list[Placement],
        next_piece_type: int,
        *,
        max_moves_per_drop: int = 1,
        gravity_frames: int | None = None,
        top_k: int = 16,
        game_over_penalty: float = 5.0,
        current_level: int = 0,
        prior_weight: float = 0.0,
    ) -> Placement:
        """2-ply lookahead ranking 1-ply candidates by actor logits and 2-ply leaves by critic V.

        When `prior_weight > 0`, combines standardized 2-ply Q-values with root actor
        log-probabilities (`z(Q_2ply) + prior_weight * log_pi(a1)`), keeping comparison
        strictly within the same root state (Gumbel AlphaZero / MuZero style).
        """
        if not placements:
            raise ValueError("Cannot select from empty placements list.")

        boards1 = np.stack([p.board for p in placements], axis=0)
        logits1, _ = self._score_candidates(
            boards1, next_piece_type, current_level=current_level
        )
        imm1 = np.array(
            [self._immediate_reward(p, level=current_level) for p in placements],
            dtype=np.float32,
        )
        k = min(top_k, len(placements))
        top_indices = np.argpartition(logits1, -k)[-k:]

        next_ori = SPAWN_ORIENTATIONS[next_piece_type]
        all_boards2_chunks: list[np.ndarray] = []
        all_lines2_chunks: list[np.ndarray] = []
        group_slices: list[tuple[int, int, int]] = []
        offset2 = 0

        for idx in top_indices:
            p1 = placements[int(idx)]
            if _enumerate_placements_rs is not None and gravity_frames is not None:
                b2_chunk, l2_chunk, _, _ = _enumerate_placements_rs(
                    np.ascontiguousarray(p1.board, dtype=np.uint8),
                    next_ori,
                    5,
                    0,
                    int(gravity_frames),
                )
                n2 = int(b2_chunk.shape[0])
                if n2 > 0:
                    all_boards2_chunks.append(b2_chunk)
                    all_lines2_chunks.append(l2_chunk)
                group_slices.append((int(idx), offset2, offset2 + n2))
                offset2 += n2
            else:
                p2_list = enumerate_placements(
                    p1.board,
                    next_ori,
                    spawn_x=5,
                    spawn_y=0,
                    gravity_frames=gravity_frames,
                    max_moves_per_drop=None
                    if gravity_frames is not None
                    else max_moves_per_drop,
                )
                n2 = len(p2_list)
                if n2 > 0:
                    all_boards2_chunks.append(
                        np.stack([p2.board for p2 in p2_list], axis=0).astype(
                            np.uint8, copy=False
                        )
                    )
                    all_lines2_chunks.append(
                        np.array([p2.lines_cleared for p2 in p2_list], dtype=np.uint8)
                    )
                group_slices.append((int(idx), offset2, offset2 + n2))
                offset2 += n2

        if offset2 > 0:
            b2_arr = np.concatenate(all_boards2_chunks, axis=0)
            l2_arr = np.concatenate(all_lines2_chunks, axis=0)
            v2 = self._score_expected_next_values(
                b2_arr, next_piece_type, current_level=current_level
            )
            imm2_arr = self._immediate_rewards_from_lines(l2_arr, level=current_level)
            tot2 = imm2_arr + self.gamma * v2
        else:
            tot2 = np.empty(0, dtype=np.float32)

        q_scores = np.empty(len(group_slices), dtype=np.float32)
        cand_indices = np.empty(len(group_slices), dtype=np.int64)
        for pos, (idx, start, end) in enumerate(group_slices):
            cand_indices[pos] = idx
            if start == end:
                q_scores[pos] = float(imm1[idx]) - self.gamma * game_over_penalty
            else:
                q_scores[pos] = float(imm1[idx]) + self.gamma * float(
                    tot2[start:end].max()
                )

        if prior_weight > 0.0 and len(q_scores) > 1:
            q_std = float(q_scores.std())
            q_norm = (
                (q_scores - float(q_scores.mean())) / (q_std + 1e-8)
                if q_std > 1e-6
                else np.zeros_like(q_scores)
            )
            shifted = logits1 - logits1.max()
            log_pi1 = shifted - np.log(np.exp(shifted).sum())
            combined = q_norm + prior_weight * log_pi1[cand_indices]
            best_idx = int(cand_indices[int(np.argmax(combined))])
        else:
            best_idx = int(cand_indices[int(np.argmax(q_scores))])
        return placements[best_idx]

    def update(
        self,
        steps: list[RolloutStep] | list[list[RolloutStep]],
        last_value: float | list[float] = 0.0,
    ) -> dict[str, float]:
        """Run PPO epochs over a single-env or multi-env collected rollout."""
        if not steps:
            return {}

        if isinstance(steps[0], list):
            trajectories = cast(list[list[RolloutStep]], steps)
            if isinstance(last_value, list):
                if len(last_value) != len(trajectories):
                    raise ValueError(
                        "last_value list length must match number of trajectories."
                    )
                last_values = [float(v) for v in last_value]
            else:
                last_values = [float(last_value)] * len(trajectories)
        else:
            trajectories = [cast(list[RolloutStep], steps)]
            last_values = [
                float(last_value[0])
                if isinstance(last_value, list)
                else float(last_value)
            ]

        flat_steps: list[RolloutStep] = []
        adv_parts: list[np.ndarray] = []
        ret_parts: list[np.ndarray] = []
        for traj, lv in zip(trajectories, last_values, strict=True):
            if not traj:
                continue
            adv_i, ret_i = compute_afterstate_gae(
                traj,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                last_value=lv,
            )
            flat_steps.extend(traj)
            adv_parts.append(adv_i)
            ret_parts.append(ret_i)

        n = len(flat_steps)
        if n == 0:
            return {}

        advantages = np.concatenate(adv_parts, axis=0)
        after_returns = np.concatenate(ret_parts, axis=0)
        if n > 1:
            adv_std = float(advantages.std())
            advantages = (advantages - float(advantages.mean())) / (adv_std + 1e-8)
        else:
            advantages = np.zeros_like(advantages)

        # Upload rollout buffers ONCE as uint8/compact tensors (zero H2D inside epochs).
        counts_np = np.array([len(s.cand_boards) for s in flat_steps], dtype=np.int64)
        offsets_np = np.empty(n, dtype=np.int64)
        offsets_np[0] = 0
        if n > 1:
            np.cumsum(counts_np[:-1], out=offsets_np[1:])

        all_boards_np = np.concatenate([s.cand_boards for s in flat_steps], axis=0)
        all_boards_t = torch.from_numpy(all_boards_np).to(
            self.device, dtype=torch.uint8
        )
        counts_t = torch.from_numpy(counts_np).to(self.device)
        offsets_t = torch.from_numpy(offsets_np).to(self.device)

        step_next_oh_t = (
            _one_hot_pieces(
                np.array([s.next_piece for s in flat_steps], dtype=np.int64),
                self.device,
            )
            if self.include_next_piece
            else None
        )
        step_lvl_t = (
            _level_features_tensor(
                np.array([s.level for s in flat_steps], dtype=np.int64),
                self.device,
            )
            if self.include_level_features
            else None
        )

        old_log_probs_np = np.array(
            [s.old_log_prob for s in flat_steps], dtype=np.float32
        )
        dones_np = np.array(
            [1.0 if s.done else 0.0 for s in flat_steps], dtype=np.float32
        )
        actions_np = np.array([s.action_idx for s in flat_steps], dtype=np.int64)

        old_log_probs_t = torch.from_numpy(old_log_probs_np).to(self.device)
        advantages_t = torch.from_numpy(advantages).to(self.device)
        after_returns_t = torch.from_numpy(after_returns).to(self.device)
        non_term_t = torch.from_numpy(1.0 - dones_np).to(self.device)
        actions_t = torch.from_numpy(actions_np).to(self.device)

        pg_loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        v_loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        ent_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        kl_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        clip_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        gn_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        val_sum = torch.zeros((), device=self.device, dtype=torch.float32)
        num_mb = 0

        hl_edges = (
            self._raw_net.get_buffer("hl_edges").float()
            if self.critic_mode == "hl_gauss"
            else None
        )

        indices = np.arange(n, dtype=np.int64)
        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            indices_t = torch.from_numpy(indices).to(self.device)
            for start in range(0, n, self.minibatch_size):
                end = min(start + self.minibatch_size, n)
                mb_len = end - start
                if mb_len == 0:
                    continue

                mb_idx_np = indices[start:end]
                mb_idx_t = indices_t[start:end]
                mb_counts_np = counts_np[mb_idx_np]
                k_max = int(mb_counts_np.max())
                mb_total_k = int(mb_counts_np.sum())

                mb_counts_t = counts_t[mb_idx_t]
                mb_src_offsets_t = offsets_t[mb_idx_t]
                mb_dst_offsets_t = torch.cumsum(mb_counts_t, dim=0) - mb_counts_t

                step_ids = torch.repeat_interleave(
                    torch.arange(mb_len, device=self.device, dtype=torch.int64),
                    mb_counts_t,
                    output_size=mb_total_k,
                )
                slot_ids = (
                    torch.arange(mb_total_k, device=self.device, dtype=torch.int64)
                    - mb_dst_offsets_t[step_ids]
                )
                flat_gather_idx = mb_src_offsets_t[step_ids] + slot_ids

                # Gather ONLY active candidate boards (zero padding before Conv2d).
                b_t = all_boards_t[flat_gather_idx].unsqueeze(1).to(dtype=torch.float32)
                b_t = format_board_tensor(b_t, self.runtime)
                n_t = (
                    step_next_oh_t[mb_idx_t][step_ids]
                    if step_next_oh_t is not None
                    else None
                )
                lvl_t = (
                    step_lvl_t[mb_idx_t][step_ids] if step_lvl_t is not None else None
                )

                with autocast_context(self.runtime):
                    logits_flat, vals_flat, raw_v_flat = self.net(b_t, n_t, lvl_t)

                # Keep scatter, log_softmax, entropy, HL-Gauss, and PPO math in float32.
                logits_flat = logits_flat.float()
                vals_flat = vals_flat.float()
                raw_v_flat = raw_v_flat.float()

                padded_logits = torch.full(
                    (mb_len, k_max),
                    float("-inf"),
                    device=self.device,
                    dtype=torch.float32,
                )
                padded_logits[step_ids, slot_ids] = logits_flat
                valid_mask = torch.arange(
                    k_max, device=self.device, dtype=torch.int64
                ).unsqueeze(0) < mb_counts_t.unsqueeze(1)

                log_probs = F.log_softmax(padded_logits, dim=1)
                probs = torch.exp(log_probs)
                mb_actions_t = actions_t[mb_idx_t]
                row_arange = torch.arange(mb_len, device=self.device, dtype=torch.int64)
                new_lp = log_probs[row_arange, mb_actions_t]
                safe_log_probs = log_probs.where(valid_mask, 0.0)
                safe_probs = probs.where(valid_mask, 0.0)
                ent = -(safe_probs * safe_log_probs).sum(dim=1)

                chosen_flat_idx = mb_dst_offsets_t + mb_actions_t
                chosen_v = vals_flat[chosen_flat_idx]
                chosen_raw_v = raw_v_flat[chosen_flat_idx]

                old_lp = old_log_probs_t[mb_idx_t]
                adv_t = advantages_t[mb_idx_t]
                ret_t = after_returns_t[mb_idx_t]
                non_term = non_term_t[mb_idx_t]

                log_ratio = new_lp - old_lp
                ratio = torch.exp(log_ratio)

                pg1 = -adv_t * ratio
                pg2 = -adv_t * torch.clamp(
                    ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                )
                pg_loss = torch.max(pg1, pg2).mean()

                # Only supervise critic on non-terminal afterstates (terminal step ended episode).
                if bool(np.any(dones_np[mb_idx_np] < 0.5)):
                    mask = non_term > 0.5
                    if self.critic_mode == "hl_gauss":
                        assert hl_edges is not None
                        tgt_probs = hl_gauss_targets(
                            ret_t[mask], hl_edges, self._raw_net.hl_sigma
                        )
                        log_q = F.log_softmax(chosen_raw_v[mask], dim=-1)
                        v_loss = -(tgt_probs * log_q).sum(dim=-1).mean()
                    else:
                        v_loss = self.vf_loss_fn(chosen_v[mask], ret_t[mask])
                else:
                    v_loss = torch.zeros((), device=self.device, dtype=torch.float32)

                ent_loss = ent.mean()
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * ent_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(
                    self._raw_net.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.clip_coef).float().mean()
                    pg_loss_sum += pg_loss.detach()
                    v_loss_sum += v_loss.detach()
                    ent_sum += ent_loss.detach()
                    kl_sum += approx_kl
                    clip_sum += clip_frac
                    gn_sum += gn.detach().float()
                    val_sum += chosen_v.detach().mean()
                    num_mb += 1

        self.num_updates += 1
        denom = float(max(num_mb, 1))
        stats = {
            "update": float(self.num_updates),
            "pg_loss": float(pg_loss_sum.item()) / denom,
            "v_loss": float(v_loss_sum.item()) / denom,
            "entropy": float(ent_sum.item()) / denom,
            "kl": float(kl_sum.item()) / denom,
            "clipfrac": float(clip_sum.item()) / denom,
            "grad_norm": float(gn_sum.item()) / denom,
            "mean_v": float(val_sum.item()) / denom,
            "mean_ret": float(np.mean(after_returns[dones_np < 0.5]))
            if np.any(dones_np < 0.5)
            else 0.0,
            "max_ret": float(np.max(after_returns[dones_np < 0.5]))
            if np.any(dones_np < 0.5)
            else 0.0,
        }
        self.last_stats = stats
        return stats

    def save(
        self,
        path: str | Path,
        metadata: dict | None = None,
        include_optimizer: bool = True,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cfg = {
            "algo": "afterstate_ppo",
            "channels": self.channels,
            "num_blocks": self.num_blocks,
            "include_next_piece": self.include_next_piece,
            "include_level_features": self.include_level_features,
            "critic_mode": self.critic_mode,
        }
        if self.critic_mode == "hl_gauss":
            cfg["hl_num_bins"] = self.hl_num_bins
            cfg["hl_v_min"] = self.hl_v_min
            cfg["hl_v_max"] = self.hl_v_max
        payload = {
            "net": self._raw_net.state_dict(),
            "num_updates": self.num_updates,
            "config": cfg,
            "metadata": metadata or {},
        }
        if include_optimizer:
            payload["optimizer"] = self.optimizer.state_dict()
        torch.save(payload, out)
        return out

    def load(self, path: str | Path, load_optimizer: bool = True) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        saved_cfg = payload.get("config", {})
        # Backward compatibility for Exp. 19-22 checkpoints.
        patched_cfg = dict(saved_cfg)
        patched_cfg.setdefault("critic_mode", "smooth_l1")
        patched_cfg.setdefault("include_level_features", False)
        payload = {**payload, "config": patched_cfg}
        expected: dict[str, object] = {
            "algo": "afterstate_ppo",
            "channels": self.channels,
            "num_blocks": self.num_blocks,
            "include_next_piece": self.include_next_piece,
            "include_level_features": self.include_level_features,
            "critic_mode": self.critic_mode,
        }
        if self.critic_mode == "hl_gauss":
            expected["hl_num_bins"] = self.hl_num_bins
            expected["hl_v_min"] = self.hl_v_min
            expected["hl_v_max"] = self.hl_v_max
        validate_checkpoint_config(payload, expected)
        self._raw_net.load_state_dict(payload["net"])
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        num_upd = payload.get("num_updates", 0)
        self.num_updates = int(num_upd) if isinstance(num_upd, (int, float)) else 0
        return payload.get("metadata", {})
