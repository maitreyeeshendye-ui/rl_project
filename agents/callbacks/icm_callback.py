"""
Intrinsic Curiosity Module (ICM) as an SB3 BaseCallback.

ICM adds an intrinsic reward bonus proportional to the prediction error of a learned
forward model: given (state, action) -> predict next state. When the agent visits
unfamiliar (state, action) pairs the error is high, encouraging exploration.

Architecture (lightweight, CPU-friendly):
  - Encoder φ  : obs_dim -> latent_dim (Linear + ReLU)
  - Forward net : concat(φ(s), action_onehot) -> φ(s') prediction
  - Inverse net : concat(φ(s), φ(s')) -> action logits (auxiliary, keeps φ grounded)

The bonus is added to the collected rollout rewards before PPO's update step.

References: Pathak et al. (2017) "Curiosity-driven Exploration by Self-Supervised Prediction"

Wire up:
    from agents.callbacks.icm_callback import ICMCallback
    cb = ICMCallback(cfg, obs_dim, n_actions)
    model.learn(..., callback=[MetricsCallback(cfg), cb])
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from stable_baselines3.common.callbacks import BaseCallback


class _ICMNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, latent_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, latent_dim), nn.ReLU()
        )
        self.forward_net = nn.Sequential(
            nn.Linear(latent_dim + n_actions, latent_dim), nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.inverse_net = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim), nn.ReLU(),
            nn.Linear(latent_dim, n_actions),
        )

    def forward(self, obs, next_obs, action_onehot):
        phi   = self.encoder(obs)
        phi_n = self.encoder(next_obs)
        # Forward prediction
        pred_phi_n = self.forward_net(torch.cat([phi, action_onehot], dim=-1))
        # Inverse prediction (auxiliary task — keeps φ action-relevant)
        action_logits = self.inverse_net(torch.cat([phi, phi_n], dim=-1))
        return pred_phi_n, phi_n, action_logits


class ICMCallback(BaseCallback):
    """Adds ICM intrinsic bonus to rollout rewards before each PPO update.

    Parameters
    ----------
    cfg          : project config dict (reads ppo.icm_beta, ppo.total_timesteps)
    obs_dim      : flattened observation dimension (env.observation_space.shape[0])
    n_actions    : total number of discrete actions (product of MultiDiscrete nvec)
    latent_dim   : encoder hidden size
    lr           : ICM learning rate (separate from policy lr)
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        obs_dim: int,
        n_actions: int,
        latent_dim: int = 64,
        lr: float = 3e-4,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._beta = float(cfg["ppo"].get("icm_beta", 0.01))
        self._obs_dim = obs_dim
        self._n_actions = n_actions
        self._latent_dim = latent_dim
        self._lr = lr
        self._net: _ICMNet | None = None
        self._optim: optim.Adam | None = None

    def _on_training_start(self) -> None:
        device = self.model.device
        self._net = _ICMNet(self._obs_dim, self._n_actions, self._latent_dim).to(device)
        self._optim = optim.Adam(self._net.parameters(), lr=self._lr)

    def _on_rollout_end(self) -> None:
        """Compute ICM bonus over the just-collected rollout and add to rewards."""
        buf = self.model.rollout_buffer
        device = self.model.device
        net = self._net

        # Extract numpy arrays from rollout buffer
        obs_np   = buf.observations.reshape(-1, self._obs_dim)         # (T, obs_dim)
        acts_np  = buf.actions.reshape(-1)                             # (T,)
        # next_obs: shift by 1, last row duplicated (terminal doesn't matter much)
        next_obs_np = np.concatenate([obs_np[1:], obs_np[-1:]], axis=0)

        obs_t      = torch.FloatTensor(obs_np).to(device)
        next_obs_t = torch.FloatTensor(next_obs_np).to(device)
        # One-hot encode actions
        acts_int   = acts_np.astype(np.int64) % self._n_actions       # guard clamp
        act_onehot = torch.zeros(len(acts_int), self._n_actions, device=device)
        act_onehot.scatter_(1, torch.LongTensor(acts_int).unsqueeze(1).to(device), 1.0)

        pred_phi_n, phi_n, action_logits = net(obs_t, next_obs_t, act_onehot)

        # Forward loss: MSE on latent next-state prediction
        fwd_loss = 0.5 * ((pred_phi_n - phi_n.detach()) ** 2).mean(dim=-1)  # (T,)
        # Inverse loss: cross-entropy over action logits (auxiliary)
        inv_loss = nn.functional.cross_entropy(
            action_logits, torch.LongTensor(acts_int).to(device), reduction="mean"
        )

        # Update ICM network
        total_loss = fwd_loss.mean() + 0.2 * inv_loss
        self._optim.zero_grad()
        total_loss.backward()
        self._optim.step()

        # Intrinsic reward bonus = beta * forward prediction error (detached)
        with torch.no_grad():
            bonus = self._beta * fwd_loss.detach().cpu().numpy()  # (T,)

        # Add to rollout buffer rewards (reshaped to match buffer layout)
        T, N = buf.rewards.shape   # T = n_steps, N = n_envs (1 for non-VecEnv)
        bonus_reshaped = bonus.reshape(T, N)
        buf.rewards += bonus_reshaped

        # Log ICM metrics
        self.logger.record("icm/intrinsic_reward_mean", float(bonus.mean()))
        self.logger.record("icm/forward_loss",          float(fwd_loss.mean().item()))
        self.logger.record("icm/inverse_loss",          float(inv_loss.item()))

    def _on_step(self) -> bool:
        return True
