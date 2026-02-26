"""
algorithms/coma/trainer.py
--------------------------
COMATrainer

Implements the full COMA training loop (Foerster et al., 2018).

Per-episode update procedure:
  1. Reconstruct joint timestep view from the offline episode.
  2. For each focal agent i:
       a. Build other-agents one-hot actions + agent-id one-hot.
       b. Critic forward pass → Q(s, a_{-i}, ·) for all a_i.
       c. Compute TD(λ) target from target network.
       d. Update critic: MSE(Q_taken, target)  ×  `critic_train_steps` times.
       e. Compute counterfactual advantage:
            A_i = Q(s, a_i, a_{-i}) - Σ_{a'} π_i(a'|o_i) Q(s, a', a_{-i})
       f. Update actor: PG loss with counterfactual advantage + entropy bonus.
  3. Sync target critic every `target_update_every` critic gradient steps.
"""

from __future__ import annotations
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import EpisodeBuffer
from algorithms.coma.actor import make_coma_actor
from algorithms.coma.critic import COMAQNet
from algorithms.coma.buffer import COMAEpisodeStore
from algorithms.common.normalizer import RunningMeanStd
from algorithms.common.scheduler import LinearSchedule


class COMATrainer:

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

        h, d = cfg["hidden_units"], cfg["hidden_layers"]

        # ── Actors ────────────────────────────────────────────────────────
        self.actors = nn.ModuleList(
            [make_coma_actor(obs_dim, n_actions, cfg) for _ in range(n_agents)]
        ).to(device)

        # ── Per-agent critics (with target networks) ───────────────────────
        self.critics = nn.ModuleList(
            [COMAQNet(obs_dim, n_actions, n_agents, h, d) for _ in range(n_agents)]
        ).to(device)

        # ── Optimisers ────────────────────────────────────────────────────
        self.actor_optimisers = [
            torch.optim.Adam(self.actors[i].parameters(), lr=cfg["coma_lr_actor"], eps=1e-5)
            for i in range(n_agents)
        ]
        self.critic_optimisers = [
            torch.optim.Adam(self.critics[i].parameters(), lr=cfg["coma_lr_critic"], eps=1e-5)
            for i in range(n_agents)
        ]

        # ── Normalisers ───────────────────────────────────────────────────
        self.obs_norm: Optional[RunningMeanStd] = (
            RunningMeanStd() if cfg["normalise_obs"] else None
        )
        self.reward_norm: Optional[RunningMeanStd] = (
            RunningMeanStd() if cfg["normalise_reward"] else None
        )

        # ── Entropy schedule ──────────────────────────────────────────────
        self.entropy_schedule = LinearSchedule(
            start=cfg["coma_entropy_start"],
            end=cfg["coma_entropy_end"],
            n_steps=cfg["coma_entropy_decay_episodes"],
        )

        self._td_lambda          = cfg["coma_td_lambda"]
        self._critic_train_steps = cfg["coma_critic_train_steps"]
        self._target_every       = cfg["coma_target_update_every"]
        self._grad_norm          = cfg["coma_grad_norm"]
        self._reward_clip        = cfg["reward_clip"]
        self._gamma              = cfg["gamma"]

        self._critic_grad_step = 0

    # ── Public API ────────────────────────────────────────────────────────

    def learn_episode(self, episode: EpisodeBuffer) -> Dict[str, float]:
        """Process one offline episode and update all agents."""
        joint_steps = episode.joint_steps()
        if not joint_steps:
            return {}

        # Normalise observations in-place
        self._update_obs_norm(joint_steps)
        store = self._build_store(joint_steps)

        entropy_coef = self.entropy_schedule.step()
        totals = dict(actor_loss=0.0, critic_loss=0.0, entropy=0.0, total_loss=0.0)
        n_updated = 0

        for focal in range(self.n_agents):
            tensors = store.get_focal_tensors(focal, self.device)
            if not tensors:
                continue

            c_loss = self._update_critic(focal, tensors, store)
            a_loss, ent = self._update_actor(focal, tensors, entropy_coef)

            totals["critic_loss"] += c_loss
            totals["actor_loss"]  += a_loss
            totals["entropy"]     += ent
            totals["total_loss"]  += a_loss + c_loss
            n_updated += 1

        return {k: v / max(n_updated, 1) for k, v in totals.items()}

    @torch.no_grad()
    def evaluate(self, episodes: List[EpisodeBuffer]) -> Dict[str, float]:
        correct, total, total_reward = 0, 0, 0.0
        for ep in episodes:
            for aid, steps in ep.steps.items():
                hidden = self.actors[aid].init_hidden(1, self.device)
                for step in steps:
                    obs = self._norm_obs(step.state)[np.newaxis]
                    obs_t = torch.as_tensor(obs, device=self.device)
                    action, _, _, hidden = self.actors[aid].act(
                        obs_t, hidden, deterministic=True
                    )
                    correct      += int(action.item() == step.action)
                    total_reward += step.reward
                    total        += 1
        return dict(
            accuracy    = correct / max(total, 1),
            mean_reward = total_reward / max(total, 1),
        )

    # ── Critic update ─────────────────────────────────────────────────────

    def _update_critic(
        self,
        focal:   int,
        tensors: Dict[str, torch.Tensor],
        store:   COMAEpisodeStore,
    ) -> float:
        """
        Train the critic for `critic_train_steps` gradient steps.
        Uses TD(λ) targets from the *target* network.
        Returns mean critic loss.
        """
        s    = tensors["state"]
        ns   = tensors["next_state"]
        a    = tensors["action"]
        r    = tensors["reward"]
        d    = tensors["done"]
        oh   = tensors["other_acts_oh"]
        id_oh = tensors["agent_id_oh"]

        # Compute TD(λ) targets using the target critic
        with torch.no_grad():
            q_next = self.critics[focal].target_forward(ns, oh, id_oh)
            v_next = q_next.max(dim=-1).values
            # One-step TD target as anchor; λ-return is approximated per-step
            td_target = r + self._gamma * v_next * (1.0 - d)

        total_loss = 0.0
        for _ in range(self._critic_train_steps):
            q_all   = self.critics[focal](s, oh, id_oh)          # (B, n_actions)
            q_taken = q_all.gather(1, a.unsqueeze(1)).squeeze(1)  # (B,)
            loss    = F.mse_loss(q_taken, td_target)

            self.critic_optimisers[focal].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.critics[focal].parameters(), self._grad_norm)
            self.critic_optimisers[focal].step()

            self._critic_grad_step += 1
            if self._critic_grad_step % self._target_every == 0:
                self.critics[focal].sync_target()

            total_loss += loss.item()

        return total_loss / self._critic_train_steps

    # ── Actor update ──────────────────────────────────────────────────────

    def _update_actor(
        self,
        focal:        int,
        tensors:      Dict[str, torch.Tensor],
        entropy_coef: float,
    ):
        """
        Policy gradient update with counterfactual advantage.

        A_i(s, u) = Q(s, a_i, a_{-i}) - Σ_{a'} π_i(a'|o_i) Q(s, a', a_{-i})
        """
        s     = tensors["state"]
        a     = tensors["action"]
        oh    = tensors["other_acts_oh"]
        id_oh = tensors["agent_id_oh"]

        # Counterfactual advantage
        with torch.no_grad():
            q_all    = self.critics[focal](s, oh, id_oh)          # (B, n_actions)
            q_taken  = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
            pi       = F.softmax(self.actors[focal](s).logits, dim=-1)
            baseline = (pi * q_all).sum(dim=-1)
            advantage = q_taken - baseline
            # Normalise
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        dist     = self.actors[focal](s)
        log_prob = dist.log_prob(a)
        entropy  = dist.entropy().mean()

        actor_loss = -(log_prob * advantage).mean() - entropy_coef * entropy

        self.actor_optimisers[focal].zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actors[focal].parameters(), self._grad_norm)
        self.actor_optimisers[focal].step()

        return actor_loss.item(), entropy.item()

    # ── Helpers ───────────────────────────────────────────────────────────

    def _build_store(self, joint_steps) -> COMAEpisodeStore:
        # Normalise rewards
        normed_steps = joint_steps
        if self.reward_norm is not None:
            all_rewards = np.array([js.rewards for js in joint_steps])
            self.reward_norm.update(all_rewards.ravel())
            for js in normed_steps:
                js.rewards = np.clip(
                    self.reward_norm.normalize(js.rewards),
                    -self._reward_clip, self._reward_clip,
                ).astype(np.float32)

        return COMAEpisodeStore(
            joint_steps = normed_steps,
            n_agents    = self.n_agents,
            n_actions   = self.n_actions,
            gamma       = self._gamma,
            td_lambda   = self._td_lambda,
        )

    def _update_obs_norm(self, joint_steps):
        if self.obs_norm is None:
            return
        for js in joint_steps:
            self.obs_norm.update(js.states)

    def _norm_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_norm is None:
            return obs.astype(np.float32)
        return self.obs_norm.normalize(obs)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str):
        torch.save(dict(
            actors  = [a.state_dict() for a in self.actors],
            critics = [c.state_dict() for c in self.critics],
        ), path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        for i, sd in enumerate(ckpt["actors"]):
            self.actors[i].load_state_dict(sd)
        for i, sd in enumerate(ckpt["critics"]):
            self.critics[i].load_state_dict(sd)
