"""
algorithms/qmix/trainer.py
--------------------------
QMIXTrainer

Offline training procedure:
  1. Pre-populate the PER buffer with all training episodes.
  2. Each training step:
       a. Sample a prioritised mini-batch from the buffer.
       b. Compute per-agent Q-values (online network).
       c. Double-Q target: online net selects action, target net evaluates.
       d. Mix individual Q-values into Q_tot via MixingNetwork.
       e. Compute weighted (IS) Huber loss, backprop, update priorities.
       f. Hard-copy target networks every `target_update_every` episodes.

The trainer trains for a fixed number of gradient steps per episode
(scaled by buffer size) rather than once per episode, since the buffer
is pre-filled offline.
"""

from __future__ import annotations
import copy
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import EpisodeBuffer
from algorithms.qmix.agent_net import make_agent_net
from algorithms.qmix.mixer import MixingNetwork
from algorithms.qmix.buffer import PERBuffer
from algorithms.common.normalizer import RunningMeanStd
from algorithms.common.scheduler import LinearSchedule


class QMIXTrainer:

    def __init__(
        self,
        obs_dim:   int,
        n_actions: int,
        n_agents:  int,
        cfg:       dict,
        device:    torch.device,
    ):
        self.obs_dim   = obs_dim
        self.n_actions = n_actions
        self.n_agents  = n_agents
        self.cfg       = cfg
        self.device    = device

        # ── Online agent networks ─────────────────────────────────────────
        self.agent_nets = nn.ModuleList(
            [make_agent_net(obs_dim, n_actions, cfg) for _ in range(n_agents)]
        ).to(device)

        # ── Online mixing network ─────────────────────────────────────────
        self.mixer = MixingNetwork(
            state_dim      = obs_dim,
            n_agents       = n_agents,
            embed_dim      = cfg["qmix_embed_dim"],
            hypernet_embed = cfg["qmix_hypernet_embed"],
        ).to(device)

        # ── Target networks (hard copy, no grad) ──────────────────────────
        self.target_agents = copy.deepcopy(self.agent_nets)
        self.target_mixer  = copy.deepcopy(self.mixer)
        for p in self.target_agents.parameters():
            p.requires_grad = False
        for p in self.target_mixer.parameters():
            p.requires_grad = False

        # ── Single optimiser over all online params ───────────────────────
        self.optimiser = torch.optim.Adam(
            list(self.agent_nets.parameters()) + list(self.mixer.parameters()),
            lr=cfg["qmix_lr"],
            eps=1e-5,
        )

        # ── Normalisers ───────────────────────────────────────────────────
        self.obs_norm: Optional[RunningMeanStd] = (
            RunningMeanStd() if cfg["normalise_obs"] else None
        )
        self.reward_norm: Optional[RunningMeanStd] = (
            RunningMeanStd() if cfg["normalise_reward"] else None
        )

        # ── PER replay buffer ─────────────────────────────────────────────
        self.buffer = PERBuffer(
            capacity  = cfg["qmix_buffer_capacity"],
            state_dim = obs_dim,
            alpha     = cfg["qmix_per_alpha"],
            beta      = cfg["qmix_per_beta_start"],
            eps       = cfg["qmix_per_eps"],
        )

        # ── Schedules ─────────────────────────────────────────────────────
        self.beta_schedule = LinearSchedule(
            start   = cfg["qmix_per_beta_start"],
            end     = cfg["qmix_per_beta_end"],
            n_steps = cfg["qmix_per_beta_decay_steps"],
        )

        self._gamma        = cfg["gamma"]
        self._double_q     = cfg["qmix_double_q"]
        self._grad_norm    = cfg["qmix_grad_norm"]
        self._target_every = cfg["qmix_target_update_every"]
        self._batch_size   = cfg["qmix_batch_size"]
        self._min_episodes = cfg["qmix_min_buffer_episodes"]
        self._reward_clip  = cfg["reward_clip"]

        self._episodes_loaded = 0
        self._train_steps     = 0

    # ── Buffer population ─────────────────────────────────────────────────

    def load_episode(self, episode: EpisodeBuffer):
        """
        Insert all transitions of one episode into the PER buffer.
        Call this during the pre-populate phase before training.
        """
        if self.obs_norm is not None:
            for steps in episode.steps.values():
                for s in steps:
                    self.obs_norm.update(s.state[np.newaxis])

        self.buffer.load_episode(
            episode,
            norm_obs    = self.obs_norm,
            norm_reward = self.reward_norm,
            reward_clip = self._reward_clip,
        )
        self._episodes_loaded += 1

    # ── Training step ─────────────────────────────────────────────────────

    def train_step(self) -> Optional[Dict[str, float]]:
        """
        Execute one gradient update from the PER buffer.
        Returns None if the buffer is not yet large enough.
        """
        if self._episodes_loaded < self._min_episodes:
            return None
        if len(self.buffer) < self._batch_size:
            return None

        # Anneal β
        beta = self.beta_schedule.step()
        self.buffer.set_beta(beta)

        batch = self.buffer.sample(self._batch_size)
        loss_info = self._update(batch)

        self._train_steps += 1
        if self._train_steps % self._target_every == 0:
            self._sync_targets()

        return loss_info

    # ── Core QMIX update ──────────────────────────────────────────────────

    def _update(self, batch) -> Dict[str, float]:
        s  = torch.as_tensor(batch.states,      device=self.device)  # (B, obs)
        ns = torch.as_tensor(batch.next_states,  device=self.device)
        a  = torch.as_tensor(batch.actions,      device=self.device, dtype=torch.long)
        r  = torch.as_tensor(batch.rewards,      device=self.device)
        d  = torch.as_tensor(batch.dones,        device=self.device)
        w  = torch.as_tensor(batch.weights,      device=self.device)
        ag = batch.agent_ids   # numpy

        B = s.shape[0]

        # ── Per-agent Q-values (online) ───────────────────────────────────
        q_online = self._all_agent_qs(s, use_target=False)      # (B, n, A)
        q_taken  = q_online.gather(
            2, a.view(B, 1, 1).expand(-1, self.n_agents, 1)
        ).squeeze(2)                                              # (B, n)
        # Only use Q for the agent that actually acted in this sample
        agent_mask = torch.zeros(B, self.n_agents, device=self.device)
        for i in range(self.n_agents):
            mask = torch.as_tensor(ag == i, dtype=torch.float32, device=self.device)
            agent_mask[:, i] = mask
        # Q_taken per sample: pick the one agent that acted
        q_taken_per_sample = (q_taken * agent_mask).sum(dim=1)   # (B,) — focal agent's Q

        # For mixing, fill all agent slots with their respective Q values
        # (present agents use real Q, absent agents get 0 — conservative)
        q_for_mixing = self._collect_agent_qs_for_mixing(s, a, ag, use_target=False)

        # ── Target Q-values (Double Q) ────────────────────────────────────
        with torch.no_grad():
            if self._double_q:
                q_next_online  = self._all_agent_qs(ns, use_target=False)
                best_actions   = q_next_online.argmax(dim=2)                # (B, n)
                q_next_target  = self._all_agent_qs(ns, use_target=True)
                q_next         = q_next_target.gather(
                    2, best_actions.unsqueeze(2)
                ).squeeze(2)                                                  # (B, n)
            else:
                q_next_target  = self._all_agent_qs(ns, use_target=True)
                q_next         = q_next_target.max(dim=2).values             # (B, n)

            q_next_for_mix = q_next  # (B, n)

            q_tot_target   = self.target_mixer(q_next_for_mix, ns)           # (B,)
            td_target      = r + self._gamma * q_tot_target * (1.0 - d)

        # ── Mix and compute loss ───────────────────────────────────────────
        q_tot = self.mixer(q_for_mixing, s)                                   # (B,)

        # Huber loss, weighted by IS weights
        td_error   = td_target - q_tot
        huber      = F.huber_loss(q_tot, td_target, reduction="none")
        loss       = (w * huber).mean()

        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.agent_nets.parameters()) + list(self.mixer.parameters()),
            self._grad_norm,
        )
        self.optimiser.step()

        # ── Update priorities ─────────────────────────────────────────────
        with torch.no_grad():
            td_errors = td_error.abs().cpu().numpy()
        self.buffer.update_priorities(batch.leaf_indices, td_errors)

        return dict(
            qmix_loss   = loss.item(),
            actor_loss  = loss.item(),
            critic_loss = 0.0,
            entropy     = 0.0,
            total_loss  = loss.item(),
            mean_td_error = float(td_errors.mean()),
        )

    # ── Network helpers ───────────────────────────────────────────────────

    def _all_agent_qs(
        self, obs: torch.Tensor, use_target: bool
    ) -> torch.Tensor:
        """(B, n_agents, n_actions) — every agent's Q-values on every sample."""
        nets  = self.target_agents if use_target else self.agent_nets
        parts = []
        for net in nets:
            if hasattr(net, 'gru'):   # DRQN
                h  = net.init_hidden(obs.shape[0], self.device)
                q, _ = net(obs, h)
            else:
                q = net(obs)
            parts.append(q.unsqueeze(1))
        return torch.cat(parts, dim=1)   # (B, n, A)

    def _collect_agent_qs_for_mixing(
        self,
        obs:      torch.Tensor,
        actions:  torch.Tensor,
        agent_ids: np.ndarray,
        use_target: bool,
    ) -> torch.Tensor:
        """
        Build (B, n_agents) tensor of Q values for mixing.
        Row i contains Q_j(o, a) where j is the acting agent for that sample.
        Other agents' Q values are filled from the same observation.
        """
        nets = self.target_agents if use_target else self.agent_nets
        all_qs = self._all_agent_qs(obs, use_target)    # (B, n, A)
        # For each sample, use the action taken to index into each agent's Q
        a_expanded = actions.view(-1, 1, 1).expand(-1, self.n_agents, 1)
        q_each_agent = all_qs.gather(2, a_expanded).squeeze(2)  # (B, n)
        return q_each_agent

    # ── Target sync ───────────────────────────────────────────────────────

    def _sync_targets(self):
        self.target_agents.load_state_dict(self.agent_nets.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    # ── Evaluation ────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, episodes: List[EpisodeBuffer]) -> Dict[str, float]:
        correct, total, total_reward = 0, 0, 0.0
        for ep in episodes:
            for aid, steps in ep.steps.items():
                if aid >= self.n_agents:
                    continue
                net    = self.agent_nets[aid]
                hidden = net.init_hidden(1, self.device) if hasattr(net, 'gru') else None

                for step in steps:
                    obs = self.obs_norm.normalize(step.state) if self.obs_norm else step.state
                    obs_t = torch.as_tensor(obs[np.newaxis], device=self.device)

                    if hidden is not None:
                        chosen, hidden = net.greedy_action(obs_t, hidden)
                    else:
                        chosen = net.greedy_action(obs_t)

                    correct      += int(chosen.item() == step.action)
                    total_reward += step.reward
                    total        += 1

        return dict(
            accuracy    = correct / max(total, 1),
            mean_reward = total_reward / max(total, 1),
        )

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str):
        torch.save(dict(
            agent_nets    = self.agent_nets.state_dict(),
            mixer         = self.mixer.state_dict(),
            target_agents = self.target_agents.state_dict(),
            target_mixer  = self.target_mixer.state_dict(),
        ), path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.agent_nets.load_state_dict(ckpt["agent_nets"])
        self.mixer.load_state_dict(ckpt["mixer"])
        self.target_agents.load_state_dict(ckpt["target_agents"])
        self.target_mixer.load_state_dict(ckpt["target_mixer"])
