"""
algorithms/coma/critic.py
-------------------------
Counterfactual Q-critic for COMA (Foerster et al., 2018).

Inputs
~~~~~~
  state          : global observation  (B, state_dim)
  other_actions  : one-hot actions of all agents except the focal one
                   concatenated in agent-index order               (B, (n_agents-1)*n_actions)
  agent_id_onehot: which agent is focal                            (B, n_agents)

Concatenated input dim = state_dim + (n_agents-1)*n_actions + n_agents

Output
~~~~~~
  Q(s, a_{-i}, ·) for every possible a_i  →  (B, n_actions)

The counterfactual advantage is then:
  A_i(s, u) = Q(s, u) - Σ_{a'} π_i(a'|o_i) · Q(s, (a', u_{-i}))
            = Q_taken - baseline

A separate target network is maintained for stable TD targets.
"""

from __future__ import annotations
import copy

import torch
import torch.nn as nn


def _build_mlp(in_dim: int, hidden: int, depth: int, out_dim: int) -> nn.Sequential:
    sizes  = [in_dim] + [hidden] * depth + [out_dim]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def _orthogonal_init(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight)
            nn.init.zeros_(m.bias)


class CounterfactualCritic(nn.Module):
    """
    Centralised critic conditioned on the global state, all other agents'
    one-hot actions, and the focal agent's one-hot ID.

    Output: Q-value for every action the focal agent could take.
    """

    def __init__(
        self,
        state_dim:  int,
        n_actions:  int,
        n_agents:   int,
        hidden:     int,
        depth:      int,
    ):
        super().__init__()
        # Input: [state | other_actions_onehot | agent_id_onehot]
        other_dim = (n_agents - 1) * n_actions
        in_dim    = state_dim + other_dim + n_agents

        self.net = _build_mlp(in_dim, hidden, depth, n_actions)
        _orthogonal_init(self)

    def forward(
        self,
        state:          torch.Tensor,
        other_acts_oh:  torch.Tensor,
        agent_id_oh:    torch.Tensor,
    ) -> torch.Tensor:
        state         = torch.nan_to_num(state,        nan=0.0, posinf=1.0, neginf=-1.0)
        other_acts_oh = torch.nan_to_num(other_acts_oh, nan=0.0)
        x = torch.cat([state, other_acts_oh, agent_id_oh], dim=-1)
        return self.net(x)


class COMAQNet(nn.Module):
    """
    Wrapper holding one CounterfactualCritic plus a hard-copy target network.

    call .sync_target() every `target_update_every` gradient steps.
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        n_agents:  int,
        hidden:    int,
        depth:     int,
    ):
        super().__init__()
        self.online = CounterfactualCritic(state_dim, n_actions, n_agents, hidden, depth)
        self.target = copy.deepcopy(self.online)
        for p in self.target.parameters():
            p.requires_grad = False

    def forward(self, state, other_acts_oh, agent_id_oh) -> torch.Tensor:
        return self.online(state, other_acts_oh, agent_id_oh)

    def target_forward(self, state, other_acts_oh, agent_id_oh) -> torch.Tensor:
        return self.target(state, other_acts_oh, agent_id_oh)

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def parameters(self, **kwargs):
        return self.online.parameters(**kwargs)
