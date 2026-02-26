"""
algorithms/qmix/buffer.py
--------------------------
Prioritized Experience Replay (PER) for QMIX.
(Schaul et al., 2015 — "Prioritized Experience Replay")

Data structure
~~~~~~~~~~~~~~
  SumTree  — binary tree that enables O(log N) weighted sampling and
             O(log N) priority update.

  PERBuffer — wraps the SumTree with:
    • push(transition)         — add with max priority
    • sample(batch_size)       — proportional sampling + IS weights
    • update_priorities(...)   — after TD-error computation
    • load_episode(episode)    — bulk-insert all steps of an offline episode

Importance-Sampling (IS) correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  To correct for the sampling bias introduced by prioritisation:
    w_i = (1 / N · 1 / P(i))^β
  Weights are normalised by max(w) so the maximum weight is 1.
  β is annealed from β_start → 1 during training.

Stored transition fields (flat numpy arrays inside SumTree):
  state, next_state : float32  (state_dim,)
  action            : int64
  reward            : float32
  done              : float32  (0/1)
  agent_id          : int64
"""

from __future__ import annotations
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# SumTree
# ─────────────────────────────────────────────────────────────────────────────

class SumTree:
    """
    Binary sum tree.
    Leaves store priorities; internal nodes store sums.
    Indices: internal [0, capacity-2], leaves [capacity-1, 2*capacity-2].

    Capacity is rounded up to the nearest power of 2 for efficient indexing.
    """

    def __init__(self, capacity: int):
        # Round up to power of 2
        self._capacity = 1
        while self._capacity < capacity:
            self._capacity <<= 1

        self._tree    = np.zeros(2 * self._capacity, dtype=np.float64)
        self._n_items = 0
        self._write   = 0   # next leaf position (cyclic)

    # ── Core operations ────────────────────────────────────────────────────

    def _propagate(self, leaf_idx: int, delta: float):
        """Update all ancestor nodes after a leaf change."""
        node = leaf_idx
        while node > 0:
            parent         = (node - 1) // 2
            self._tree[parent] += delta
            node           = parent

    def _retrieve(self, node: int, target: float) -> int:
        """Find the leaf index whose cumulative priority covers `target`."""
        while True:
            left  = 2 * node + 1
            right = left + 1
            if left >= len(self._tree):
                return node
            if target <= self._tree[left]:
                node = left
            else:
                target -= self._tree[left]
                node    = right

    # ── Public API ─────────────────────────────────────────────────────────

    def total(self) -> float:
        return float(self._tree[0])

    def update(self, leaf_idx: int, priority: float):
        delta                  = priority - self._tree[leaf_idx]
        self._tree[leaf_idx]   = priority
        self._propagate(leaf_idx, delta)

    def add(self, priority: float) -> int:
        """
        Store `priority` at the next write position.
        Returns the leaf index for later updates.
        """
        leaf_idx = self._capacity - 1 + self._write
        self.update(leaf_idx, priority)
        self._write    = (self._write + 1) % self._capacity
        self._n_items  = min(self._n_items + 1, self._capacity)
        return leaf_idx

    def sample(self, target: float) -> Tuple[int, float]:
        """
        Sample one leaf proportionally.
        Returns (leaf_idx, priority).
        """
        leaf_idx = self._retrieve(0, target)
        return leaf_idx, self._tree[leaf_idx]

    def min_priority(self) -> float:
        """Min non-zero priority in the tree (needed for IS weight normalisation)."""
        leaves = self._tree[self._capacity - 1: self._capacity - 1 + self._n_items]
        nonzero = leaves[leaves > 0]
        return float(nonzero.min()) if len(nonzero) > 0 else 1.0

    @property
    def n_items(self) -> int:
        return self._n_items

    @property
    def capacity(self) -> int:
        return self._capacity

    def leaf_to_data_idx(self, leaf_idx: int) -> int:
        """Convert leaf index to data array index."""
        return leaf_idx - (self._capacity - 1)


# ─────────────────────────────────────────────────────────────────────────────
# PERBuffer
# ─────────────────────────────────────────────────────────────────────────────

class Batch(NamedTuple):
    states:      np.ndarray   # (B, state_dim)
    next_states: np.ndarray   # (B, state_dim)
    actions:     np.ndarray   # (B,)
    rewards:     np.ndarray   # (B,)
    dones:       np.ndarray   # (B,)
    agent_ids:   np.ndarray   # (B,)
    weights:     np.ndarray   # (B,)  IS weights
    leaf_indices: np.ndarray  # (B,)  for priority update


class PERBuffer:
    """
    Prioritized Replay Buffer backed by a SumTree.

    Parameters
    ----------
    capacity  : maximum number of transitions
    state_dim : dimensionality of a single observation
    alpha     : priority exponent  (0 = uniform, 1 = fully prioritised)
    beta      : IS-weight exponent (annealed toward 1 over training)
    eps       : small constant added to priorities to avoid zero
    """

    def __init__(
        self,
        capacity:  int,
        state_dim: int,
        alpha:     float = 0.6,
        beta:      float = 0.4,
        eps:       float = 1e-6,
    ):
        self._tree     = SumTree(capacity)
        self._capacity = capacity
        self._alpha    = alpha
        self._beta     = beta
        self._eps      = eps

        # Pre-allocate data arrays
        self._states      = np.zeros((capacity, state_dim), dtype=np.float32)
        self._next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self._actions     = np.zeros(capacity,              dtype=np.int64)
        self._rewards     = np.zeros(capacity,              dtype=np.float32)
        self._dones       = np.zeros(capacity,              dtype=np.float32)
        self._agent_ids   = np.zeros(capacity,              dtype=np.int64)

        self._max_priority = 1.0   # new transitions get max priority

    # ── Push ──────────────────────────────────────────────────────────────

    def push(
        self,
        state:      np.ndarray,
        next_state: np.ndarray,
        action:     int,
        reward:     float,
        done:       bool,
        agent_id:   int,
    ):
        priority = (self._max_priority + self._eps) ** self._alpha
        leaf_idx = self._tree.add(priority)
        data_idx = self._tree.leaf_to_data_idx(leaf_idx) % self._capacity

        self._states[data_idx]      = state
        self._next_states[data_idx] = next_state
        self._actions[data_idx]     = action
        self._rewards[data_idx]     = reward
        self._dones[data_idx]       = float(done)
        self._agent_ids[data_idx]   = agent_id

    def load_episode(self, episode, norm_obs=None, norm_reward=None, reward_clip=10.0):
        """
        Bulk-insert all steps of an EpisodeBuffer.
        Applies normalisation if normaliser objects are provided.
        """
        from dataset import EpisodeBuffer
        for steps in episode.steps.values():
            for step in steps:
                s  = norm_obs.normalize(step.state)  if norm_obs    else step.state.astype(np.float32)
                ns = norm_obs.normalize(step.next_state) if norm_obs else step.next_state.astype(np.float32)
                r  = step.reward
                if norm_reward is not None:
                    norm_reward.update(np.array([r]))
                    r = float(np.clip(
                        norm_reward.normalize(np.array([r], dtype=np.float32)),
                        -reward_clip, reward_clip,
                    ))
                self.push(s, ns, step.action, r, step.done, step.agent_id)

    # ── Sample ────────────────────────────────────────────────────────────

    def sample(self, batch_size: int) -> Batch:
        N      = self._tree.n_items
        total  = self._tree.total()
        seg    = total / batch_size
        rng    = np.random.default_rng()

        leaf_indices = np.zeros(batch_size, dtype=np.int64)
        priorities   = np.zeros(batch_size, dtype=np.float64)

        for i in range(batch_size):
            lo      = seg * i
            hi      = seg * (i + 1)
            target  = rng.uniform(lo, hi)
            li, p   = self._tree.sample(target)
            leaf_indices[i] = li
            priorities[i]   = p

        data_indices = (leaf_indices - (self._tree.capacity - 1)) % self._capacity

        # IS weights
        probs   = priorities / (total + 1e-8)
        min_p   = self._tree.min_priority() / (total + 1e-8)
        max_w   = (min_p * N) ** (-self._beta)
        weights = ((probs * N) ** (-self._beta)) / max_w

        return Batch(
            states       = self._states[data_indices],
            next_states  = self._next_states[data_indices],
            actions      = self._actions[data_indices],
            rewards      = self._rewards[data_indices],
            dones        = self._dones[data_indices],
            agent_ids    = self._agent_ids[data_indices],
            weights      = weights.astype(np.float32),
            leaf_indices = leaf_indices,
        )

    # ── Priority update ───────────────────────────────────────────────────

    def update_priorities(self, leaf_indices: np.ndarray, td_errors: np.ndarray):
        """
        Update priorities after computing new TD errors.
        td_errors : absolute TD errors, shape (B,)
        """
        for li, err in zip(leaf_indices, td_errors):
            p = (float(abs(err)) + self._eps) ** self._alpha
            self._tree.update(int(li), p)
            self._max_priority = max(self._max_priority, p)

    # ── Beta annealing ────────────────────────────────────────────────────

    def set_beta(self, beta: float):
        self._beta = float(np.clip(beta, 0.0, 1.0))

    @property
    def size(self) -> int:
        return self._tree.n_items

    def __len__(self) -> int:
        return self._tree.n_items
