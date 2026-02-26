"""
algorithms/coma/buffer.py
--------------------------
EpisodeStore for COMA.

Holds one episode's joint timesteps and computes TD(λ) targets
for the counterfactual critic.

TD(λ) return (forward-view):
    G_t^λ = (1-λ) Σ_{n≥1} λ^{n-1} G_t^{(n)}
           ≈  δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + …   (backward sweep)

where δ_t = r_t + γ V(s_{t+1})(1-d_t) - V(s_t).

The buffer also builds the `other_agents_onehot` tensors required by the
CounterfactualCritic.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from dataset import JointStep


class COMAEpisodeStore:
    """
    Stores the joint steps of one episode and pre-computes all tensors
    needed for the COMA critic/actor update.
    """

    def __init__(
        self,
        joint_steps: List[JointStep],
        n_agents:    int,
        n_actions:   int,
        gamma:       float,
        td_lambda:   float,
    ):
        self.n_agents  = n_agents
        self.n_actions = n_actions
        self._gamma    = gamma
        self._lam      = td_lambda

        T   = len(joint_steps)
        sd  = joint_steps[0].states.shape[1]

        # ── Raw tensors ───────────────────────────────────────────────────
        self.states      = np.stack([js.states      for js in joint_steps])  # (T, n, sd)
        self.next_states = np.stack([js.next_states for js in joint_steps])  # (T, n, sd)
        self.actions     = np.stack([js.actions     for js in joint_steps])  # (T, n)
        self.rewards     = np.stack([js.rewards     for js in joint_steps])  # (T, n)
        self.dones       = np.stack([js.dones       for js in joint_steps])  # (T, n)  bool
        self.present     = np.stack([js.present     for js in joint_steps])  # (T, n)  bool
        self.T           = T

    # ── One-hot helpers ───────────────────────────────────────────────────

    def other_actions_onehot(self, focal: int) -> np.ndarray:
        """
        Build (T, (n_agents-1)*n_actions) one-hot tensor of other agents' actions.
        Missing agents (not present) are encoded as all-zeros.
        """
        T      = self.T
        others = [i for i in range(self.n_agents) if i != focal]
        out    = np.zeros((T, len(others) * self.n_actions), dtype=np.float32)
        for slot, other in enumerate(others):
            for t in range(T):
                if self.present[t, other] and self.actions[t, other] >= 0:
                    a = int(self.actions[t, other])
                    out[t, slot * self.n_actions + a] = 1.0
        return out

    def agent_id_onehot(self, focal: int) -> np.ndarray:
        """(T, n_agents) one-hot for the focal agent index — broadcast over T."""
        out = np.zeros((self.T, self.n_agents), dtype=np.float32)
        out[:, focal] = 1.0
        return out

    def action_onehot_all(self) -> np.ndarray:
        """(T, n_agents, n_actions) one-hot of every agent's action at every step."""
        oh = np.zeros((self.T, self.n_agents, self.n_actions), dtype=np.float32)
        for t in range(self.T):
            for ag in range(self.n_agents):
                if self.present[t, ag] and self.actions[t, ag] >= 0:
                    oh[t, ag, int(self.actions[t, ag])] = 1.0
        return oh

    # ── TD(λ) targets ─────────────────────────────────────────────────────

    def compute_td_lambda_targets(
        self,
        values:      np.ndarray,   # (T, n_agents) — V(s_t) from critic
        last_values: np.ndarray,   # (n_agents,)   — V(s_T) bootstrap
    ) -> np.ndarray:               # (T, n_agents) — TD(λ) targets
        """
        Backward-sweep TD(λ) return computation.
        For missing agents the target is simply the reward (no bootstrap).
        """
        T      = self.T
        targets = np.zeros((T, self.n_agents), dtype=np.float32)
        g      = last_values.copy()   # running return

        for t in reversed(range(T)):
            mask  = (~self.dones[t]).astype(np.float32)   # (n_agents,)
            delta = self.rewards[t] + self._gamma * g * mask - values[t]
            g     = values[t] + delta + self._gamma * self._lam * mask * (g - values[t])
            targets[t] = g
        return targets

    # ── Mini-batch access ──────────────────────────────────────────────────

    def get_focal_tensors(
        self, focal: int, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        """
        Return all tensors for one focal agent, ready for GPU.
        """
        pres = self.present[:, focal]                    # (T,) bool
        idx  = np.where(pres)[0]
        if len(idx) == 0:
            return {}

        def _t(arr):
            return torch.as_tensor(arr[idx], dtype=torch.float32, device=device)

        actions_focal = self.actions[idx, focal]
        valid_actions = actions_focal >= 0
        idx = idx[valid_actions]
        if len(idx) == 0:
            return {}

        def _t(arr):
            return torch.as_tensor(arr[idx], dtype=torch.float32, device=device)

        return dict(
            state          = _t(self.states[:, focal, :]),
            next_state     = _t(self.next_states[:, focal, :]),
            action         = torch.as_tensor(
                                self.actions[idx, focal], dtype=torch.long, device=device
                             ),
            reward         = _t(self.rewards[:, focal]),
            done           = torch.as_tensor(
                                self.dones[idx, focal], dtype=torch.float32, device=device
                             ),
            other_acts_oh  = torch.as_tensor(
                                self.other_actions_onehot(focal)[idx],
                                dtype=torch.float32, device=device
                             ),
            agent_id_oh    = torch.as_tensor(
                                self.agent_id_onehot(focal)[idx],
                                dtype=torch.float32, device=device
                             ),
        )
