"""
algorithms/mappo/buffer.py
--------------------------
RolloutBuffer for MAPPO.

Stores a full episode's worth of transitions for one agent, then
computes Generalised Advantage Estimation (GAE) and returns before
exposing mini-batch iterators for PPO.

GAE (Schulman et al., 2015):
    δ_t  = r_t + γ V(s_{t+1})(1-d_t) - V(s_t)
    A_t  = Σ_{l≥0} (γλ)^l δ_{t+l}   (truncated at episode end)
    R_t  = A_t + V(s_t)               (TD(λ) return)
"""

from __future__ import annotations
from typing import Generator, List, Optional, Tuple

import numpy as np
import torch


class RolloutBuffer:
    """
    Stores one agent's rollout (sequence of steps within an episode)
    and provides GAE-computed advantages and mini-batch iterators.
    """

    def __init__(self, gamma: float, gae_lambda: float):
        self._gamma  = gamma
        self._lam    = gae_lambda
        self._clear()

    def _clear(self):
        self.obs:       List[np.ndarray] = []
        self.actions:   List[int]        = []
        self.log_probs: List[float]      = []
        self.rewards:   List[float]      = []
        self.values:    List[float]      = []
        self.dones:     List[bool]       = []
        # Computed by compute_returns()
        self.returns:    Optional[np.ndarray] = None
        self.advantages: Optional[np.ndarray] = None

    def push(
        self,
        obs:      np.ndarray,
        action:   int,
        log_prob: float,
        reward:   float,
        value:    float,
        done:     bool,
    ):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_returns(self, last_value: float = 0.0):
        """
        Run GAE to fill self.returns and self.advantages.
        `last_value` : bootstrap V(s_T) — 0 if episode is complete.
        """
        T          = len(self.rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae        = 0.0
        next_val   = last_value

        for t in reversed(range(T)):
            mask      = 0.0 if self.dones[t] else 1.0
            delta     = self.rewards[t] + self._gamma * next_val * mask - self.values[t]
            gae       = delta + self._gamma * self._lam * mask * gae
            advantages[t] = gae
            next_val  = self.values[t]

        self.advantages = advantages
        self.returns    = advantages + np.array(self.values, dtype=np.float32)

    def size(self) -> int:
        return len(self.rewards)

    def clear(self):
        self._clear()


# ── Multi-agent rollout collector ─────────────────────────────────────────────

class MultiAgentRolloutBuffer:
    """
    Manages one RolloutBuffer per agent and merges them into a flat
    dataset for PPO updates.

    After calling compute_all_returns() you can iterate with
    get_mini_batches().
    """

    def __init__(self, n_agents: int, gamma: float, gae_lambda: float):
        self.n_agents = n_agents
        self.buffers  = [RolloutBuffer(gamma, gae_lambda) for _ in range(n_agents)]

    def push(
        self,
        agent_id: int,
        obs:      np.ndarray,
        action:   int,
        log_prob: float,
        reward:   float,
        value:    float,
        done:     bool,
    ):
        self.buffers[agent_id].push(obs, action, log_prob, reward, value, done)

    def compute_all_returns(self, last_values: Optional[List[float]] = None):
        """
        Compute GAE for every agent.
        last_values : V(s_T) per agent for bootstrap; defaults to 0.
        """
        if last_values is None:
            last_values = [0.0] * self.n_agents
        for i, buf in enumerate(self.buffers):
            if buf.size() > 0:
                buf.compute_returns(last_values[i])

    def total_size(self) -> int:
        return sum(b.size() for b in self.buffers)

    def get_tensors(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, ...]:
        """
        Concatenate all agents' rollouts into flat tensors.
        Returns: obs, actions, old_log_probs, returns, advantages, agent_ids
        """
        obs_lst, act_lst, lp_lst, ret_lst, adv_lst, aid_lst = [], [], [], [], [], []

        for i, buf in enumerate(self.buffers):
            if buf.size() == 0 or buf.advantages is None:
                continue
            n = buf.size()
            obs_lst.append(np.stack(buf.obs))
            act_lst.append(np.array(buf.actions, dtype=np.int64))
            lp_lst.append(np.array(buf.log_probs, dtype=np.float32))
            ret_lst.append(buf.returns)
            adv_lst.append(buf.advantages)
            aid_lst.append(np.full(n, i, dtype=np.int64))

        if not obs_lst:
            return tuple(torch.zeros(0, device=device) for _ in range(6))

        to = lambda a: torch.as_tensor(np.concatenate(a), device=device)
        return (
            to(obs_lst),
            to(act_lst),
            to(lp_lst),
            to(ret_lst),
            to(adv_lst),
            to(aid_lst),
        )

    def get_mini_batches(
        self,
        num_mini_batches: int,
        device:           torch.device,
        seed:             int = 0,
    ) -> Generator[Tuple[torch.Tensor, ...], None, None]:
        """
        Shuffle the flat rollout and yield `num_mini_batches` equal chunks.
        Each yielded tuple: (obs, actions, old_log_probs, returns, advantages, agent_ids)
        """
        obs, acts, lps, rets, advs, aids = self.get_tensors(device)
        N = obs.shape[0]
        if N == 0:
            return

        rng = torch.Generator().manual_seed(seed)
        idx = torch.randperm(N, generator=rng)
        batch_size = max(N // num_mini_batches, 1)

        for start in range(0, N, batch_size):
            i = idx[start: start + batch_size]
            yield obs[i], acts[i], lps[i], rets[i], advs[i], aids[i]

    def clear_all(self):
        for buf in self.buffers:
            buf.clear()
