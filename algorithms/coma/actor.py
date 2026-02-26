"""
algorithms/coma/actor.py
------------------------
Per-agent categorical policy for COMA.

Identical interface to the MAPPO actor — reuses make_actor() from
mappo/actor.py — but kept as a separate module so COMA-specific
extensions (e.g. action masking, temperature scaling) can be added
without touching the MAPPO code.

The actor receives only local observations (o_i) and outputs a
Categorical distribution π_i(a | o_i).
"""

from __future__ import annotations
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

# Reuse the same actor architectures defined for MAPPO
from algorithms.mappo.actor import MLPActor, RNNActor


def make_coma_actor(obs_dim: int, n_actions: int, cfg: dict) -> nn.Module:
    if cfg.get("use_rnn"):
        return RNNActor(
            obs_dim,
            n_actions,
            hidden=cfg["hidden_units"],
            depth=cfg["hidden_layers"],
            rnn_hidden=cfg["rnn_hidden"],
        )
    return MLPActor(obs_dim, n_actions, cfg["hidden_units"], cfg["hidden_layers"])
