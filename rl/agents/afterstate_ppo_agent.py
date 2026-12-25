"""On-policy Afterstate PPO agent (KataGo-style ResNet) for placement-level Tetris RL."""

import math
from dataclasses import dataclass
from pathlib import Path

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

from .afterstate_agent import _one_hot_pieces, _ResBlock
from .vision import select_device, validate_checkpoint_config

LEVEL_FEATURE_DIM = 2


def _level_features_tensor(levels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Build observable `(N, 2)` level features: `(min(lvl, 29)/29, 1/gravity_frames)`."""
    lvl_norm = np.minimum(levels, 29).astype(np.float32) / 29.0
    inv_g = np.array(
        [1.0 / gravity_frames_for_level(int(lv)) for lv in levels], dtype=np.float32
    )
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
            probs = torch.softmax(raw, dim=-1)
            centers = self.get_buffer("hl_centers")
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

        self.device = select_device(device)
        self.net = AfterstateActorCritic(
            include_next_piece=include_next_piece,
            include_level_features=include_level_features,
            channels=channels,
            num_blocks=num_blocks,
            critic_mode=critic_mode,
            hl_num_bins=hl_num_bins,
            hl_v_min=hl_v_min,
            hl_v_max=hl_v_max,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)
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

    def _score_candidates(
        self, boards: np.ndarray, next_piece_type: int, current_level: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            b_t = torch.from_numpy(boards[:, None, :, :]).to(
                self.device, dtype=torch.float32
            )
            feats = self.net.encode_boards(b_t)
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
            logits, values = self.net.score_both_from_features(feats, n_t, lvl_t)
            return logits.cpu().numpy(), values.cpu().numpy()

    def _score_expected_next_values(
        self, boards: np.ndarray, prev_piece_type: int, current_level: int = 0
    ) -> np.ndarray:
        """Expect critic `V(s'', next)` over NES 1-reroll 3rd-piece probabilities."""
        n_boards = len(boards)
        with torch.no_grad():
            b_t = torch.from_numpy(boards[:, None, :, :]).to(
                self.device, dtype=torch.float32
            )
            feats = self.net.encode_boards(b_t)
            lvl_t_1 = (
                _level_features_tensor(
                    np.full(n_boards, current_level, dtype=np.int64), self.device
                )
                if self.include_level_features
                else None
            )
            if not self.include_next_piece:
                return self.net.critic_from_features(feats, None, lvl_t_1).cpu().numpy()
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
            vals = self.net.critic_from_features(feats_7, piece_oh, lvl_t_7).view(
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
        *,
        greedy: bool = False,
        current_level: int = 0,
    ) -> tuple[Placement, int, float, float, float]:
        """Select a placement and return `(placement, idx, log_prob, value_before, value_after)`."""
        if not placements:
            raise ValueError("Cannot select from empty placements list.")

        boards = np.stack([p.board for p in placements], axis=0)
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
                gravity_frames=gravity_frames,
                max_moves_per_drop=None
                if gravity_frames is not None
                else max_moves_per_drop,
            )
            start = len(all_boards2)
            for p2 in p2_list:
                all_boards2.append(p2.board)
                all_imm2.append(self._immediate_reward(p2, level=current_level))
            group_slices.append((int(idx), start, len(all_boards2)))

        if all_boards2:
            b2_arr = np.stack(all_boards2, axis=0)
            v2 = self._score_expected_next_values(
                b2_arr, next_piece_type, current_level=current_level
            )
            imm2_arr = np.array(all_imm2, dtype=np.float32)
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
        self, steps: list[RolloutStep], last_value: float = 0.0
    ) -> dict[str, float]:
        """Run PPO epochs over a collected rollout of placement decisions."""
        n = len(steps)
        if n == 0:
            return {}

        advantages, after_returns = compute_afterstate_gae(
            steps,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            last_value=last_value,
        )
        if n > 1:
            adv_std = float(advantages.std())
            advantages = (advantages - float(advantages.mean())) / (adv_std + 1e-8)
        else:
            advantages = np.zeros_like(advantages)

        old_log_probs = np.array([s.old_log_prob for s in steps], dtype=np.float32)
        dones = np.array([1.0 if s.done else 0.0 for s in steps], dtype=np.float32)
        actions = np.array([s.action_idx for s in steps], dtype=np.int64)

        pg_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []
        grad_norms: list[float] = []
        all_values: list[float] = []

        indices = np.arange(n)
        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.minibatch_size):
                mb_idx = indices[start : start + self.minibatch_size]
                if len(mb_idx) == 0:
                    continue

                # Flatten all candidate boards in this minibatch for a single GPU forward pass.
                counts = [len(steps[int(i)].cand_boards) for i in mb_idx]
                boards_flat = np.concatenate(
                    [steps[int(i)].cand_boards for i in mb_idx], axis=0
                )
                next_flat = np.concatenate(
                    [
                        np.full(
                            len(steps[int(i)].cand_boards),
                            steps[int(i)].next_piece,
                            dtype=np.int64,
                        )
                        for i in mb_idx
                    ],
                    axis=0,
                )

                b_t = torch.from_numpy(boards_flat[:, None, :, :]).to(
                    self.device, dtype=torch.float32
                )
                n_t = (
                    _one_hot_pieces(next_flat, self.device)
                    if self.include_next_piece
                    else None
                )
                lvl_t = (
                    _level_features_tensor(
                        np.concatenate(
                            [
                                np.full(
                                    len(steps[int(i)].cand_boards),
                                    steps[int(i)].level,
                                    dtype=np.int64,
                                )
                                for i in mb_idx
                            ],
                            axis=0,
                        ),
                        self.device,
                    )
                    if self.include_level_features
                    else None
                )
                feats = self.net.encode_boards(b_t)
                logits_flat, vals_flat, raw_v_flat = (
                    self.net.score_both_raw_from_features(feats, n_t, lvl_t)
                )

                # Compute per-step log_prob, entropy, and chosen-afterstate value.
                new_log_probs_l = []
                ent_l = []
                chosen_vals_l = []
                chosen_raw_v_l = []
                offset = 0
                for local_k, idx in enumerate(mb_idx):
                    cnt = counts[local_k]
                    l_i = logits_flat[offset : offset + cnt]
                    v_i = vals_flat[offset : offset + cnt]
                    rv_i = raw_v_flat[offset : offset + cnt]
                    a_i = int(actions[int(idx)])
                    log_probs_i = torch.log_softmax(l_i, dim=0)
                    probs_i = torch.exp(log_probs_i)
                    new_log_probs_l.append(log_probs_i[a_i])
                    ent_l.append(-(probs_i * log_probs_i).sum())
                    chosen_vals_l.append(v_i[a_i])
                    chosen_raw_v_l.append(rv_i[a_i])
                    offset += cnt

                new_lp = torch.stack(new_log_probs_l)
                ent = torch.stack(ent_l)
                chosen_v = torch.stack(chosen_vals_l)
                chosen_raw_v = torch.stack(chosen_raw_v_l)

                old_lp = torch.from_numpy(old_log_probs[mb_idx]).to(self.device)
                adv_t = torch.from_numpy(advantages[mb_idx]).to(self.device)
                ret_t = torch.from_numpy(after_returns[mb_idx]).to(self.device)
                non_term = torch.from_numpy(1.0 - dones[mb_idx]).to(self.device)

                log_ratio = new_lp - old_lp
                ratio = torch.exp(log_ratio)

                pg1 = -adv_t * ratio
                pg2 = -adv_t * torch.clamp(
                    ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                )
                pg_loss = torch.max(pg1, pg2).mean()

                # Only supervise critic on non-terminal afterstates (terminal step ended episode).
                if float(non_term.sum().item()) > 0.0:
                    mask = non_term > 0.5
                    if self.critic_mode == "hl_gauss":
                        edges = self.net.get_buffer("hl_edges")
                        tgt_probs = hl_gauss_targets(
                            ret_t[mask], edges, self.net.hl_sigma
                        )
                        log_q = F.log_softmax(chosen_raw_v[mask], dim=-1)
                        v_loss = -(tgt_probs * log_q).sum(dim=-1).mean()
                    else:
                        v_loss = self.vf_loss_fn(chosen_v[mask], ret_t[mask])
                else:
                    v_loss = torch.zeros((), device=self.device)

                ent_loss = ent.mean()
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * ent_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.clip_coef).float().mean()
                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent_loss.item()))
                    approx_kls.append(float(approx_kl.item()))
                    clip_fracs.append(float(clip_frac.item()))
                    grad_norms.append(float(gn.item()))
                    all_values.append(float(chosen_v.mean().item()))

        self.num_updates += 1
        stats = {
            "update": float(self.num_updates),
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "kl": float(np.mean(approx_kls)),
            "clipfrac": float(np.mean(clip_fracs)),
            "grad_norm": float(np.mean(grad_norms)),
            "mean_v": float(np.mean(all_values)),
            "mean_ret": float(np.mean(after_returns[dones < 0.5]))
            if np.any(dones < 0.5)
            else 0.0,
            "max_ret": float(np.max(after_returns[dones < 0.5]))
            if np.any(dones < 0.5)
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
            "net": self.net.state_dict(),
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
        self.net.load_state_dict(payload["net"])
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        num_upd = payload.get("num_updates", 0)
        self.num_updates = int(num_upd) if isinstance(num_upd, (int, float)) else 0
        return payload.get("metadata", {})
