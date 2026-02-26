"""
dataset.py
----------
Offline dataset loader.

  CSV     — full scan per episode (slow fallback)
  Parquet — uses pyarrow predicate pushdown + metadata.json.
            No full file load ever. Startup is instant.
            Episode loading is batched for efficiency.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Step:
    timestep:       int
    agent_id:       int
    state:          np.ndarray
    next_state:     np.ndarray
    action:         int
    reward:         float
    done:           bool
    correct_action: int


@dataclass
class JointStep:
    timestep:    int
    states:      np.ndarray
    actions:     np.ndarray
    rewards:     np.ndarray
    next_states: np.ndarray
    dones:       np.ndarray
    present:     np.ndarray


@dataclass
class EpisodeBuffer:
    episode_id: int
    n_agents:   int
    steps: Dict[int, List[Step]] = field(default_factory=dict)

    def all_steps(self) -> List[Step]:
        return [s for agent_steps in self.steps.values() for s in agent_steps]

    def agent_steps(self, agent_id: int) -> List[Step]:
        return self.steps.get(agent_id, [])

    def joint_steps(self) -> List[JointStep]:
        if not self.steps:
            return []
        ts_to_agent: Dict[int, Dict[int, Step]] = {}
        for aid, agent_steps in self.steps.items():
            for s in agent_steps:
                ts_to_agent.setdefault(s.timestep, {})[aid] = s

        sample    = next(iter(next(iter(self.steps.values()))))
        state_dim = sample.state.shape[0]
        joint     = []

        for ts in sorted(ts_to_agent.keys()):
            agent_map   = ts_to_agent[ts]
            states      = np.zeros((self.n_agents, state_dim), dtype=np.float32)
            next_states = np.zeros((self.n_agents, state_dim), dtype=np.float32)
            actions     = np.full(self.n_agents, -1, dtype=np.int64)
            rewards     = np.zeros(self.n_agents, dtype=np.float32)
            dones       = np.zeros(self.n_agents, dtype=bool)
            present     = np.zeros(self.n_agents, dtype=bool)

            for aid, step in agent_map.items():
                if aid >= self.n_agents:
                    continue
                states[aid]      = step.state
                next_states[aid] = step.next_state
                actions[aid]     = step.action
                rewards[aid]     = step.reward
                dones[aid]       = step.done
                present[aid]     = True

            joint.append(JointStep(
                timestep=ts, states=states, next_states=next_states,
                actions=actions, rewards=rewards, dones=dones, present=present,
            ))
        return joint

    @property
    def length(self) -> int:
        return max((len(v) for v in self.steps.values()), default=0)


# ─────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_vec(raw: str, target_dim: int = 0) -> np.ndarray:
    vec = np.fromstring(str(raw).strip(), sep=",", dtype=np.float32)
    if target_dim <= 0 or len(vec) == target_dim:
        return vec
    out = np.zeros(target_dim, dtype=np.float32)
    n   = min(len(vec), target_dim)
    out[:n] = vec[:n]
    return out


def _df_to_episodes(
    df:         pd.DataFrame,
    n_agents:   int,
    state_dim:  int,
    act_to_idx: Dict,
    c:          Dict[str, str],
) -> List[EpisodeBuffer]:
    """Convert a DataFrame containing multiple episodes into EpisodeBuffers."""
    if df.empty:
        return []

    # Vectorise column extraction once for the whole batch
    ep_ids      = df[c["ep"]].values
    agent_ids   = df[c["ag"]].astype(int).values
    timesteps   = df[c["ts"]].astype(int).values
    actions     = [act_to_idx.get(int(v), 0) for v in df[c["a"]].values]
    correct     = [act_to_idx.get(int(v), 0) for v in df[c["ca"]].values]
    rewards     = df[c["r"]].astype(float).values
    dones       = df[c["d"]].astype(bool).values
    states      = [_parse_vec(str(v), state_dim) for v in df[c["s"]].values]
    next_states = [_parse_vec(str(v), state_dim) for v in df[c["ns"]].values]

    buffers: Dict[int, EpisodeBuffer] = {}
    for i in range(len(df)):
        eid = int(ep_ids[i])
        aid = int(agent_ids[i])
        if eid not in buffers:
            buffers[eid] = EpisodeBuffer(episode_id=eid, n_agents=n_agents)
        buffers[eid].steps.setdefault(aid, []).append(Step(
            timestep       = int(timesteps[i]),
            agent_id       = aid,
            state          = states[i],
            next_state     = next_states[i],
            action         = actions[i],
            reward         = float(rewards[i]),
            done           = bool(dones[i]),
            correct_action = correct[i],
        ))
    return list(buffers.values())


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class OfflineDataset:

    def __init__(self, cfg: dict):
        self._cfg   = cfg
        self._path  = cfg["data_path"]
        self._chunk = cfg.get("chunk_size", 500_000)
        self._c = {
            "ep":  cfg["col_episode"],
            "ts":  cfg["col_timestep"],
            "ag":  cfg["col_agent"],
            "s":   cfg["col_state"],
            "ns":  cfg["col_next_state"],
            "a":   cfg["col_action"],
            "r":   cfg["col_reward"],
            "d":   cfg["col_done"],
            "ca":  cfg["col_correct_action"],
        }
        self._is_parquet = self._path.endswith(".parquet")

        if self._is_parquet:
            self._init_parquet(cfg)
        else:
            self._init_csv()

        print(
            f"[dataset] backend={'parquet' if self._is_parquet else 'csv'}  "
            f"episodes={self.n_episodes}  state_dim={self.state_dim}  "
            f"n_actions={self.n_actions}  n_agents={self.n_agents}"
        )

    # ── Parquet backend ───────────────────────────────────────────────────────

    def _init_parquet(self, cfg: dict):
        import pyarrow.dataset as ds

        print("[dataset] Opening Parquet dataset …")
        self._ds     = ds.dataset(self._path, format="parquet")
        self._ep_col = self._c["ep"]

        # Try to load metadata.json (written by preprocess.py)
        meta_path = os.path.join(os.path.dirname(self._path), "metadata.json")
        if os.path.exists(meta_path):
            print(f"[dataset] Loading metadata from {meta_path} …")
            with open(meta_path) as fh:
                meta = json.load(fh)

            self.all_episode_ids = [int(e) for e in meta["episode_ids"]]
            self.n_episodes      = len(self.all_episode_ids)
            self.n_actions       = int(meta["n_actions"])
            self.n_agents        = int(cfg.get("n_agents") or meta["n_agents"])
            self.state_dim       = int(cfg.get("state_dim") or meta["state_dim"])

            raw_vocab            = meta["act_to_idx"]
            self._act_to_idx     = {int(k): int(v) for k, v in raw_vocab.items()}
            self._idx_to_act     = {v: k for k, v in self._act_to_idx.items()}

        else:
            # Fallback: scan only lightweight columns (slow, but correct)
            print("[dataset] metadata.json not found — run preprocess.py for fast startup")
            print("[dataset] Scanning action/agent/episode columns …")
            tbl          = self._ds.to_table(columns=[self._ep_col, self._c["a"], self._c["ag"]])
            df_light     = tbl.to_pandas()
            sorted_acts  = sorted(df_light[self._c["a"]].unique().tolist())
            agent_ids    = df_light[self._c["ag"]].unique().tolist()

            self.all_episode_ids = sorted(df_light[self._ep_col].unique().tolist())
            self.n_episodes      = len(self.all_episode_ids)
            self._act_to_idx     = {a: i for i, a in enumerate(sorted_acts)}
            self._idx_to_act     = {i: a for a, i in self._act_to_idx.items()}
            self.n_actions       = len(sorted_acts)
            self.n_agents        = int(cfg.get("n_agents") or len(agent_ids))

            # Infer state_dim from small sample
            sample = self._ds.head(500).to_pandas()
            self._infer_state_dim(sample)

    def _infer_state_dim(self, sample_df: pd.DataFrame):
        if self._cfg.get("state_dim"):
            self.state_dim = self._cfg["state_dim"]
            return
        counts: Dict[int, int] = {}
        for raw in sample_df[self._c["s"]].dropna().head(200):
            d = len(_parse_vec(str(raw)))
            counts[d] = counts.get(d, 0) + 1
        self.state_dim = max(counts, key=counts.get)
        if len(counts) > 1:
            print(f"[dataset] WARNING: variable state lengths. Using {self.state_dim}.")

    # ── CSV backend ───────────────────────────────────────────────────────────

    def _init_csv(self):
        print("[dataset] Scanning CSV (slow — run preprocess.py for speedup) …")
        episode_ids, action_ids, agent_ids = set(), set(), set()
        state_dim_counts: Dict[int, int] = {}

        for chunk in pd.read_csv(self._path, chunksize=self._chunk, low_memory=False):
            episode_ids.update(chunk[self._c["ep"]].tolist())
            action_ids.update(chunk[self._c["a"]].tolist())
            agent_ids.update(chunk[self._c["ag"]].tolist())
            for raw in chunk[self._c["s"]].dropna().head(100):
                d = len(_parse_vec(str(raw)))
                state_dim_counts[d] = state_dim_counts.get(d, 0) + 1

        self.all_episode_ids = sorted(episode_ids)
        self.n_episodes      = len(self.all_episode_ids)
        sorted_actions       = sorted(action_ids)
        self._act_to_idx     = {a: i for i, a in enumerate(sorted_actions)}
        self._idx_to_act     = {i: a for a, i in self._act_to_idx.items()}
        self.n_actions       = len(sorted_actions)
        self.n_agents        = self._cfg.get("n_agents") or len(agent_ids)
        inferred             = max(state_dim_counts, key=state_dim_counts.get) if state_dim_counts else 0
        if len(state_dim_counts) > 1:
            print(f"[dataset] WARNING: variable state lengths. Using {inferred}.")
        self.state_dim       = self._cfg.get("state_dim") or inferred

    # ── Public API ────────────────────────────────────────────────────────────

    def split(self, n_train: int, n_eval: int, seed: int) -> Tuple[List[int], List[int]]:
        ids = list(self.all_episode_ids)
        random.Random(seed).shuffle(ids)
        return ids[:n_train], ids[n_train: n_train + n_eval]

    def load_episodes(self, episode_ids: List[int]) -> List[EpisodeBuffer]:
        """Load a batch of episodes in a single read (fast)."""
        if not episode_ids:
            return []
        if self._is_parquet:
            return self._load_parquet(episode_ids)
        return list(self._load_csv(episode_ids))

    def iter_episodes(self, episode_ids: List[int]) -> Generator[EpisodeBuffer, None, None]:
        yield from self.load_episodes(episode_ids)

    # ── Parquet loader ────────────────────────────────────────────────────────

    def _load_parquet(self, episode_ids: List[int]) -> List[EpisodeBuffer]:
        """
        Single predicate-pushdown read for the whole batch.
        Pyarrow reads only row groups containing these IDs.
        """
        import pyarrow.dataset as ds

        filt = ds.field(self._ep_col).isin(episode_ids)
        df   = self._ds.to_table(filter=filt).to_pandas()
        return _df_to_episodes(df, self.n_agents, self.state_dim, self._act_to_idx, self._c)

    # ── CSV loader ────────────────────────────────────────────────────────────

    def _load_csv(self, episode_ids: List[int]) -> Generator[EpisodeBuffer, None, None]:
        want    = set(episode_ids)
        partial: Dict[int, EpisodeBuffer] = {}

        for chunk in pd.read_csv(self._path, chunksize=self._chunk, low_memory=False):
            sub = chunk[chunk[self._c["ep"]].isin(want)]
            if sub.empty:
                continue
            for buf in _df_to_episodes(
                sub, self.n_agents, self.state_dim, self._act_to_idx, self._c
            ):
                eid = buf.episode_id
                if eid not in partial:
                    partial[eid] = buf
                else:
                    for aid, steps in buf.steps.items():
                        partial[eid].steps.setdefault(aid, []).extend(steps)

        yield from partial.values()
