"""
algorithms/common/normalizer.py
-------------------------------
Online RunningMeanStd tracker — numerically stable Welford update.
Used for observation whitening and reward normalisation.

Design: LAZY initialisation.
  mean / var are not allocated until the first call to update() or
  normalize().  Shape is inferred from the first data sample, so
  mismatches between the dataset scan and the actual tensor shapes are
  impossible.

Usage
~~~~~
    norm = RunningMeanStd()        # no shape needed up front
    norm.update(batch)             # allocates on first call
    x_norm = norm.normalize(x)    # safe even before any update
    norm.save("norm.npz")
    norm.load("norm.npz")
"""

from __future__ import annotations
from typing import Optional

import numpy as np


class RunningMeanStd:
    """
    Lazily-initialised Welford running mean / variance.
    Shape is inferred from the first array passed to update() or normalize().
    """

    _EPS = 1e-4   # initial count — avoids div-by-zero on first call

    def __init__(self):
        self.mean:  Optional[np.ndarray] = None
        self.var:   Optional[np.ndarray] = None
        self.count: float                = self._EPS

    # ── Lazy init ─────────────────────────────────────────────────────────

    def _maybe_init(self, shape: tuple):
        if self.mean is None:
            self.mean  = np.zeros(shape, dtype=np.float64)
            self.var   = np.ones(shape,  dtype=np.float64)

    # ── Welford online update ──────────────────────────────────────────────

    def update(self, x: np.ndarray):
        """
        x : array of shape (batch, *feature) or (*feature,).
        Works for scalars (shape=()), vectors, and 2-D batches.
        """
        x = np.asarray(x, dtype=np.float64)

        # Ensure batch dimension exists
        if x.ndim == 0:
            x = x.reshape(1)
        if x.ndim == 1 and x.shape[0] > 1:
            # Could be a batch of scalars or a single vector.
            # Treat as batch of scalars only if shape() normaliser;
            # otherwise treat as (1, feature_dim).
            # We disambiguate by checking what was initialised.
            if self.mean is None or self.mean.ndim == 0 or self.mean.shape == ():
                # scalar normaliser — each element is a sample
                x = x.reshape(-1)
            else:
                # vector normaliser — the whole array is one sample
                x = x[np.newaxis]
        elif x.ndim >= 2:
            pass   # already (batch, *feature)
        else:
            x = x[np.newaxis]   # single sample → (1, *feature)

        feature_shape = x.shape[1:]
        self._maybe_init(feature_shape)

        batch_mean  = x.mean(axis=0)
        batch_var   = x.var(axis=0)
        batch_count = x.shape[0]

        total = self.count + batch_count
        delta = batch_mean - self.mean

        self.mean  = self.mean + delta * batch_count / total
        m_a        = self.var  * self.count
        m_b        = batch_var * batch_count
        self.var   = (m_a + m_b + delta ** 2 * self.count * batch_count / total) / total
        self.count = total

    # ── Normalisation ─────────────────────────────────────────────────────

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.mean is None:
            # Never updated — return as-is (safe pass-through)
            return x
        mean = self.mean.astype(np.float32)
        std  = np.sqrt(self.var.astype(np.float32)) + 1e-8
        # Broadcast safely: if x has a leading batch dim that mean lacks, expand
        if x.ndim == mean.ndim + 1:
            mean = mean[np.newaxis]
            std  = std[np.newaxis]
        return np.clip((x - mean) / std, -clip, clip).astype(np.float32)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.mean is None:
            return x
        mean = self.mean.astype(np.float32)
        std  = np.sqrt(self.var.astype(np.float32))
        return x * std + mean

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str):
        if self.mean is not None:
            np.savez(path, mean=self.mean, var=self.var, count=self.count)

    def load(self, path: str):
        data       = np.load(path)
        self.mean  = data["mean"]
        self.var   = data["var"]
        self.count = float(data["count"])

    @property
    def std(self) -> Optional[np.ndarray]:
        return None if self.var is None else np.sqrt(self.var).astype(np.float32)

    @property
    def initialised(self) -> bool:
        return self.mean is not None
