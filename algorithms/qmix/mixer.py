"""
algorithms/qmix/mixer.py
------------------------
QMIX monotonic mixing network (Rashid et al., 2018).

The MixingNetwork takes individual agent Q-values and a global state,
and produces a single Q_tot via a monotonic function:

    Q_tot = f(Q_1, …, Q_n ; s)
    ∂Q_tot / ∂Q_i ≥ 0   for all i   (monotonicity)

Monotonicity is enforced by making the mixing-network weights
non-negative (via absolute value).  This preserves the IGM
(Individual-Global-Max) property:

    argmax_u Q_tot(s, u) = (argmax Q_1, …, argmax Q_n)

Architecture
~~~~~~~~~~~~
State s → HyperNetwork → weights W1, b1, W2, b2 (all non-negative except b2)

Forward pass:
    h  = ELU( |W1| · [Q_1, …, Q_n] + b1 )   shape: (B, embed_dim)
    Q_tot = |W2| · h + b2                     shape: (B,)

The bias b2 is unconstrained to allow the total value to be centred.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _orthogonal_init(m: nn.Module):
    for layer in m.modules():
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)


# ── Hyper-network ─────────────────────────────────────────────────────────────

class HyperNetwork(nn.Module):
    """
    Generates mixing-network weights conditioned on the global state.

    Outputs:
      W1 (non-negative) : (B, embed_dim, n_agents)
      b1                : (B, embed_dim)
      W2 (non-negative) : (B, 1, embed_dim)
      b2                : (B, 1)
    """

    def __init__(
        self,
        state_dim:    int,
        n_agents:     int,
        embed_dim:    int,
        hypernet_embed: int,
    ):
        super().__init__()
        # W1: state → (n_agents × embed_dim)
        self.hw1 = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed),
            nn.ReLU(),
            nn.Linear(hypernet_embed, n_agents * embed_dim),
        )
        # b1: state → embed_dim
        self.hb1 = nn.Linear(state_dim, embed_dim)

        # W2: state → embed_dim
        self.hw2 = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed),
            nn.ReLU(),
            nn.Linear(hypernet_embed, embed_dim),
        )
        # b2: state → 1  (unconstrained, 2-layer)
        self.hb2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

        _orthogonal_init(self)

        self.embed_dim = embed_dim
        self.n_agents  = n_agents

    def forward(self, state: torch.Tensor):
        B = state.shape[0]
        W1 = torch.abs(self.hw1(state)).view(B, self.embed_dim, self.n_agents)
        b1 = self.hb1(state).unsqueeze(1)                  # (B, 1, embed_dim)
        W2 = torch.abs(self.hw2(state)).view(B, 1, self.embed_dim)
        b2 = self.hb2(state).view(B, 1, 1)
        return W1, b1, W2, b2


# ── Mixing network ────────────────────────────────────────────────────────────

class MixingNetwork(nn.Module):
    """
    Monotonic two-layer mixing network.
    """

    def __init__(
        self,
        state_dim:      int,
        n_agents:       int,
        embed_dim:      int,
        hypernet_embed: int,
    ):
        super().__init__()
        self.hyper = HyperNetwork(state_dim, n_agents, embed_dim, hypernet_embed)

    def forward(
        self,
        agent_qs: torch.Tensor,   # (B, n_agents)
        state:    torch.Tensor,   # (B, state_dim)
    ) -> torch.Tensor:            # (B,)
        B        = agent_qs.shape[0]
        W1, b1, W2, b2 = self.hyper(state)

        # Layer 1: (B, 1, n_agents) × (B, n_agents, embed)^T ... reordered
        # agent_qs as (B, 1, n_agents)
        x = agent_qs.unsqueeze(1)                           # (B, 1, n_agents)
        # W1 is (B, embed_dim, n_agents) → transpose last two dims
        x = torch.bmm(x, W1.permute(0, 2, 1))              # (B, 1, embed_dim)
        x = torch.nn.functional.elu(x + b1)                 # (B, 1, embed_dim)

        # Layer 2: (B, 1, embed_dim) × (B, embed_dim, 1)
        x = torch.bmm(x, W2.permute(0, 2, 1))              # (B, 1, 1)
        x = x + b2                                           # (B, 1, 1)
        return x.squeeze(-1).squeeze(-1)                    # (B,)
