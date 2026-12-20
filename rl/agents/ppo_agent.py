from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .agent import Agent
from .vision import (
    OBS_SIZE,
    FrameStackState,
    ImpalaConvSequence,
    extract_n_actions,
    select_device,
    to_normalized_tensor,
    validate_checkpoint_config,
)


def _layer_init(
    layer: nn.Conv2d | nn.Linear,
    std: float = float(np.sqrt(2)),
    bias_const: float = 0.0,
) -> nn.Conv2d | nn.Linear:
    """Apply orthogonal initialization commonly used in PPO."""
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCriticNet(nn.Module):
    """Shared CNN trunk (Nature or IMPALA) with separate Actor and Critic heads."""

    def __init__(self, n_actions: int, in_channels: int = 4, arch: str = "nature"):
        super().__init__()
        self.arch = arch
        if arch == "nature":
            self.conv = nn.Sequential(
                _layer_init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)),
                nn.ReLU(),
                _layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
                nn.ReLU(),
                _layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
                nn.ReLU(),
            )
            self.fc = nn.Sequential(
                _layer_init(nn.Linear(64 * 7 * 7, 512)),
                nn.ReLU(),
            )
            feat_dim = 512
        elif arch == "impala":
            self.conv = nn.Sequential(
                ImpalaConvSequence(in_channels, 16),
                ImpalaConvSequence(16, 32),
                ImpalaConvSequence(32, 32),
                nn.ReLU(),
            )
            self.fc = nn.Sequential(
                _layer_init(nn.Linear(32 * 11 * 11, 256)),
                nn.ReLU(),
            )
            feat_dim = 256
        else:
            raise ValueError(f"Unknown arch {arch!r}. Valid: nature, impala")

        self.actor = _layer_init(nn.Linear(feat_dim, n_actions), std=0.01)
        self.critic = _layer_init(nn.Linear(feat_dim, 1), std=1.0)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(start_dim=1))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._features(x)).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._features(x)
        logits = self.actor(feat)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return (
            action,
            dist.log_prob(action),
            dist.entropy(),
            self.critic(feat).squeeze(-1),
        )

    def get_greedy_action(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.actor(self._features(x))
        return torch.argmax(logits, dim=1)


class PPOAgent(Agent):
    """Vectorized PPO agent with GAE, clipped surrogate loss, and entropy bonus."""

    def __init__(
        self,
        env: gym.Env,
        arch: str = "nature",
        learning_rate: float = 2.5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 256,
        frame_stack: int = 4,
        use_roi: bool = True,
        include_next_piece: bool = True,
        num_envs: int = 1,
        device: str | None = None,
    ):
        self.action_space = env.action_space
        self.n_actions = extract_n_actions(self.action_space)

        self.arch = arch
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.frame_stack = frame_stack
        self.use_roi = use_roi
        self.include_next_piece = include_next_piece
        self.num_envs = num_envs
        self.device = select_device(device)

        self.net = ActorCriticNet(
            self.n_actions, in_channels=frame_stack, arch=arch
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.net.parameters(), lr=learning_rate, eps=1e-5
        )

        self._stack = FrameStackState(
            num_envs,
            frame_stack,
            use_roi=use_roi,
            include_next_piece=include_next_piece,
        )
        self.num_updates = 0
        self.last_stats: dict[str, float] = {}
        self.stats_history: list[dict[str, float]] = []

    def reset_episode(self) -> None:
        self._stack.reset_all()

    def reset_env(self, env_idx: int) -> None:
        self._stack.reset_env(env_idx)

    def push_obs_batch(
        self,
        obs_batch: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Preprocess and push frames for active envs, returning a copy of the stacked obs."""
        self._stack.push_obs_batch(obs_batch, active_mask=active_mask)
        return self._stack.buffer.copy()

    def bootstrap_values(
        self,
        next_obs: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Estimate V(s) for `next_obs` without mutating internal frame-stack state."""
        stacked = self._stack.peek_obs_batch(next_obs, active_mask=active_mask)
        return self.value_batch(stacked)

    def act_batch(
        self, stacked_obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample actions and compute log_probs and values for a batch of stacked obs."""
        with torch.no_grad():
            actions, log_probs, _, values = self.net.get_action_and_value(
                to_normalized_tensor(stacked_obs, self.device)
            )
        return (
            actions.cpu().numpy().astype(np.int64),
            log_probs.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    def value_batch(self, stacked_obs: np.ndarray) -> np.ndarray:
        """Estimate state values V(s) for bootstrapping at the end of a rollout."""
        with torch.no_grad():
            values = self.net.get_value(to_normalized_tensor(stacked_obs, self.device))
        return values.cpu().numpy().astype(np.float32)

    def pick_action(self, state, exploration_factor: float = 0.0) -> int:
        """Select a single action (greedy if exploration_factor == 0, else stochastic)."""
        self._stack.push_frame(self._stack.preprocess(state), env_idx=0)
        with torch.no_grad():
            x = to_normalized_tensor(self._stack.buffer[:1], self.device)
            if exploration_factor <= 0.0:
                action = self.net.get_greedy_action(x)
            else:
                action, _, _, _ = self.net.get_action_and_value(x)
        return int(action.item())

    def update_policy(
        self,
        old_state,
        action,
        new_state,
        reward,
        done: bool = False,
        truncated: bool = False,
    ) -> None:
        """PPO updates in rollout batches via update(); single-step updates are no-ops."""
        return

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        next_value: np.ndarray,
        next_done: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Compute GAE advantages and perform clipped PPO epochs over valid rollout steps."""
        num_steps, num_envs = rewards.shape
        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = np.zeros(num_envs, dtype=np.float32)
        valid = (
            np.ones((num_steps, num_envs), dtype=np.bool_)
            if valid_mask is None
            else valid_mask
        )

        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                next_nonterminal = 1.0 - next_done
                next_val = next_value
            else:
                next_nonterminal = 1.0 - dones[t + 1]
                next_val = values[t + 1]
            delta = rewards[t] + self.gamma * next_val * next_nonterminal - values[t]
            raw_gae = delta + self.gamma * self.gae_lambda * next_nonterminal * last_gae
            step_valid = valid[t]
            last_gae = np.where(step_valid, raw_gae, 0.0)
            advantages[t] = last_gae

        returns = advantages + values

        flat_valid = valid.reshape(-1)
        b_obs = obs.reshape(-1, self.frame_stack, OBS_SIZE, OBS_SIZE)[flat_valid]
        b_actions = torch.from_numpy(actions.reshape(-1)[flat_valid]).to(self.device)
        b_logprobs = torch.from_numpy(log_probs.reshape(-1)[flat_valid]).to(self.device)
        b_advantages = torch.from_numpy(advantages.reshape(-1)[flat_valid]).to(
            self.device
        )
        b_returns = torch.from_numpy(returns.reshape(-1)[flat_valid]).to(self.device)
        b_values = torch.from_numpy(values.reshape(-1)[flat_valid]).to(self.device)

        batch_size = b_actions.shape[0]
        if batch_size == 0:
            raise ValueError("PPO rollout has no valid transitions to update on.")
        # Normalize across the full valid rollout to avoid NaN when a trailing minibatch has size 1.
        if batch_size > 1:
            b_advantages = (b_advantages - b_advantages.mean()) / (
                b_advantages.std(correction=0) + 1e-8
            )
        else:
            b_advantages = torch.zeros_like(b_advantages)
        inds = np.arange(batch_size)
        pg_losses, v_losses, entropies, approx_kls, clipfracs = [], [], [], [], []

        for _ in range(self.update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, self.minibatch_size):
                mb_inds = inds[start : start + self.minibatch_size]
                mb_obs = to_normalized_tensor(b_obs[mb_inds], self.device)
                mb_actions = b_actions[mb_inds]
                mb_logprobs = b_logprobs[mb_inds]
                mb_adv = b_advantages[mb_inds]
                mb_ret = b_returns[mb_inds]
                mb_val = b_values[mb_inds]

                _, new_logprob, entropy, new_value = self.net.get_action_and_value(
                    mb_obs, mb_actions
                )
                logratio = new_logprob - mb_logprobs
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean().item()
                    clipfrac = (
                        ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()
                    )

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(
                    ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss_unclipped = (new_value - mb_ret) ** 2
                v_clipped = mb_val + torch.clamp(
                    new_value - mb_val, -self.clip_coef, self.clip_coef
                )
                v_loss_clipped = (v_clipped - mb_ret) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(entropy_loss.item()))
                approx_kls.append(float(approx_kl))
                clipfracs.append(float(clipfrac))

        self.num_updates += 1
        stats = {
            "update": float(self.num_updates),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clipfrac": float(np.mean(clipfracs)),
        }
        self.last_stats = stats
        self.stats_history.append(stats)
        return stats

    def save(
        self,
        path: str | Path,
        metadata: dict | None = None,
        include_optimizer: bool = True,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "net": self.net.state_dict(),
            "num_updates": self.num_updates,
            "config": {
                "arch": self.arch,
                "n_actions": self.n_actions,
                "frame_stack": self.frame_stack,
                "use_roi": self.use_roi,
                "include_next_piece": self.include_next_piece,
            },
            "metadata": metadata or {},
        }
        if include_optimizer:
            payload["optimizer"] = self.optimizer.state_dict()
        torch.save(payload, out)
        return out

    def load(self, path: str | Path, load_optimizer: bool = True) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        validate_checkpoint_config(
            payload,
            {
                "arch": self.arch,
                "n_actions": self.n_actions,
                "frame_stack": self.frame_stack,
                "use_roi": self.use_roi,
                "include_next_piece": self.include_next_piece,
            },
        )
        self.net.load_state_dict(payload["net"])
        if load_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.num_updates = int(payload.get("num_updates", 0))
        return payload.get("metadata", {})
