"""
algorithms/mappo/actor.py
-------------------------
Stochastic categorical actor π_θ(a | o).

Two variants, selectable via `use_rnn`:
  MLPActor  — fully-connected, O(1) inference
  RNNActor  — GRU trunk + linear head; maintains a hidden state across
              the steps of an episode for partial observability support.

Both expose the same interface:
  forward(obs)           → Categorical distribution
  act(obs, hidden, det)  → (action, log_prob, entropy, next_hidden)
  init_hidden(batch)     → zero hidden state tensor
"""

from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical


def _build_fc(in_dim: int, out_dim: int, hidden: int, depth: int) -> nn.Sequential:
    sizes  = [in_dim] + [hidden] * depth + [out_dim]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def _orthogonal_init(module: nn.Module, gain: float = 1.0):
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.GRUCell)):
            if hasattr(m, "weight_hh"):
                nn.init.orthogonal_(m.weight_hh, gain=gain)
            if hasattr(m, "weight_ih"):
                nn.init.orthogonal_(m.weight_ih, gain=gain)
            if hasattr(m, "weight"):
                nn.init.orthogonal_(m.weight, gain=gain)
            for name, p in m.named_parameters():
                if "bias" in name:
                    nn.init.zeros_(p)


# ── MLP Actor ────────────────────────────────────────────────────────────────

class MLPActor(nn.Module):
    """
    Feedforward actor.
    Input  : (B, obs_dim)
    Output : Categorical over n_actions
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int, depth: int):
        super().__init__()
        self.trunk = _build_fc(obs_dim, n_actions, hidden, depth)
        _orthogonal_init(self, gain=0.01)

    def forward(self, obs: torch.Tensor) -> Categorical:
        obs = torch.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return Categorical(logits=self.trunk(obs))

    def act(
        self,
        obs:   torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        dist    = self(obs)
        action  = dist.mode if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()
        return action, log_prob, entropy, None   # hidden stays None for MLP

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (log_prob, entropy) for given actions — used in PPO update."""
        dist     = self(obs)
        log_prob = dist.log_prob(actions)
        entropy  = dist.entropy()
        return log_prob, entropy

    def init_hidden(self, batch_size: int, device: torch.device) -> None:
        return None


# ── RNN Actor ────────────────────────────────────────────────────────────────

class RNNActor(nn.Module):
    """
    GRU-based actor for partial observability.
    A linear embedding maps obs → rnn_input before the GRU cell.
    The GRU hidden state must be threaded through the episode.

    Input  : obs (B, obs_dim), hidden (B, rnn_hidden)
    Output : Categorical, next_hidden (B, rnn_hidden)
    """

    def __init__(
        self,
        obs_dim:    int,
        n_actions:  int,
        hidden:     int,
        depth:      int,
        rnn_hidden: int,
    ):
        super().__init__()
        self.embed  = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ELU()
        )
        self.gru    = nn.GRUCell(hidden, rnn_hidden)
        self.head   = nn.Linear(rnn_hidden, n_actions)
        _orthogonal_init(self)

    def forward(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[Categorical, torch.Tensor]:
        e           = self.embed(obs)
        next_hidden = self.gru(e, hidden)
        logits      = self.head(next_hidden)
        return Categorical(logits=logits), next_hidden

    def act(
        self,
        obs:           torch.Tensor,
        hidden:        torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, next_hidden = self(obs, hidden)
        action   = dist.mode if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy  = dist.entropy()
        return action, log_prob, entropy, next_hidden

    def evaluate_actions(
        self,
        obs:     torch.Tensor,
        actions: torch.Tensor,
        hidden:  torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist, _ = self(obs, hidden)
        return dist.log_prob(actions), dist.entropy()

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.gru.hidden_size, device=device)


# ── Factory ───────────────────────────────────────────────────────────────────

def make_actor(obs_dim: int, n_actions: int, cfg: dict) -> nn.Module:
    if cfg.get("use_rnn"):
        return RNNActor(
            obs_dim, n_actions,
            hidden=cfg["hidden_units"],
            depth=cfg["hidden_layers"],
            rnn_hidden=cfg["rnn_hidden"],
        )
    return MLPActor(obs_dim, n_actions, cfg["hidden_units"], cfg["hidden_layers"])
