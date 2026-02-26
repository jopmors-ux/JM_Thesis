"""
algorithms/qmix/agent_net.py
----------------------------
Per-agent action-value network.

Two variants:
  AgentQNet  — standard DQN: o_i → Q(o_i, ·)
  AgentDRQN  — recurrent  DQN: (o_i, h_{t-1}) → Q(o_i, ·), h_t
               Uses a GRU cell; hidden state is threaded through episodes.

Both output Q-values for every action simultaneously, which is
required by the QMIX monotonic mixer.

Dueling architecture (optional, enabled via `use_dueling`):
  Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)
"""

from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn


def _mlp(in_dim: int, out_dim: int, hidden: int, depth: int) -> nn.Sequential:
    sizes  = [in_dim] + [hidden] * depth + [out_dim]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def _orthogonal_init(m: nn.Module):
    for layer in m.modules():
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.GRUCell):
            nn.init.orthogonal_(layer.weight_hh)
            nn.init.orthogonal_(layer.weight_ih)
            nn.init.zeros_(layer.bias_hh)
            nn.init.zeros_(layer.bias_ih)


# ── Standard DQN ─────────────────────────────────────────────────────────────

class AgentQNet(nn.Module):
    """
    Feedforward DQN with optional dueling heads.
    Input  : (B, obs_dim)
    Output : (B, n_actions)
    """

    def __init__(
        self,
        obs_dim:     int,
        n_actions:   int,
        hidden:      int,
        depth:       int,
        use_dueling: bool = True,
    ):
        super().__init__()
        self.use_dueling = use_dueling
        self.trunk       = _mlp(obs_dim, hidden, hidden, depth - 1)

        if use_dueling:
            self.value_head     = nn.Linear(hidden, 1)
            self.advantage_head = nn.Linear(hidden, n_actions)
        else:
            self.q_head = nn.Linear(hidden, n_actions)

        _orthogonal_init(self)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = torch.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        features = self.trunk(obs)
        if self.use_dueling:
            v = self.value_head(features)
            a = self.advantage_head(features)
            return v + a - a.mean(dim=-1, keepdim=True)
        return self.q_head(features)

    @torch.no_grad()
    def greedy_action(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward(obs).argmax(dim=-1)

    def init_hidden(self, batch_size: int, device: torch.device) -> None:
        return None


# ── Recurrent DRQN ───────────────────────────────────────────────────────────

class AgentDRQN(nn.Module):
    """
    GRU-based DRQN with optional dueling heads.
    The GRU hidden state must be threaded through the episode.

    Input  : obs (B, obs_dim), hidden (B, rnn_hidden)
    Output : Q-values (B, n_actions), next_hidden (B, rnn_hidden)
    """

    def __init__(
        self,
        obs_dim:     int,
        n_actions:   int,
        hidden:      int,
        rnn_hidden:  int,
        use_dueling: bool = True,
    ):
        super().__init__()
        self.use_dueling = use_dueling
        self.embed = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ELU()
        )
        self.gru   = nn.GRUCell(hidden, rnn_hidden)

        if use_dueling:
            self.value_head     = nn.Linear(rnn_hidden, 1)
            self.advantage_head = nn.Linear(rnn_hidden, n_actions)
        else:
            self.q_head = nn.Linear(rnn_hidden, n_actions)

        _orthogonal_init(self)

    def forward(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e    = self.embed(obs)
        h    = self.gru(e, hidden)
        if self.use_dueling:
            v = self.value_head(h)
            a = self.advantage_head(h)
            q = v + a - a.mean(dim=-1, keepdim=True)
        else:
            q = self.q_head(h)
        return q, h

    @torch.no_grad()
    def greedy_action(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q, h = self.forward(obs, hidden)
        return q.argmax(dim=-1), h

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.gru.hidden_size, device=device)


# ── Factory ───────────────────────────────────────────────────────────────────

def make_agent_net(obs_dim: int, n_actions: int, cfg: dict) -> nn.Module:
    if cfg.get("use_rnn"):
        return AgentDRQN(
            obs_dim, n_actions,
            hidden=cfg["hidden_units"],
            rnn_hidden=cfg["rnn_hidden"],
        )
    return AgentQNet(obs_dim, n_actions, cfg["hidden_units"], cfg["hidden_layers"])
