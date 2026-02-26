"""
algorithms/mappo/critic.py
--------------------------
Centralised value function V_φ(s).

In CTDE (Centralised Training, Decentralised Execution), the critic
has access to the global state during training.  Here it receives the
same observation vector used by actors (or a concatenation of all
agents' observations if provided by the caller).

CentralisedCritic
  forward(state) → scalar value estimate  (B,)

Can optionally be shared across all agents (single set of weights)
or per-agent (separate value function for each agent).
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn


def _build_mlp(in_dim: int, hidden: int, depth: int) -> nn.Sequential:
    layers = []
    sizes  = [in_dim] + [hidden] * depth
    for i in range(len(sizes) - 1):
        layers += [
            nn.Linear(sizes[i], sizes[i + 1]),
            nn.ELU(),
        ]
    return nn.Sequential(*layers)


def _orthogonal_init(module: nn.Module, gain: float = 1.0):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=gain)
            nn.init.zeros_(m.bias)


class CentralisedCritic(nn.Module):
    """
    MLP value network V(s) → scalar.

    Parameters
    ----------
    state_dim : dimensionality of the (global) state input
    hidden    : width of hidden layers
    depth     : number of hidden layers
    """

    def __init__(self, state_dim: int, hidden: int, depth: int):
        super().__init__()
        self.trunk = _build_mlp(state_dim, hidden, depth)
        self.head  = nn.Linear(hidden, 1)
        _orthogonal_init(self, gain=1.0)
        # Value head should have small initialisation
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        state = torch.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        return self.head(self.trunk(state)).squeeze(-1)
