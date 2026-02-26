"""
algorithms/mappo/trainer.py
---------------------------
MAPPOTrainer

Orchestrates the offline MAPPO training loop:
  1. Load an episode from the offline dataset.
  2. Feed each timestep through actors (collecting log-probs and values).
  3. Compute GAE advantages and returns.
  4. Run `ppo_epochs` of mini-batch PPO updates.
  5. Optionally evaluate on held-out episodes.

PPO update details
~~~~~~~~~~~~~~~~~~
  • Clipped surrogate loss (actor)
  • Optional value-function clipping (critic)
  • Entropy bonus with linear annealing
  • Gradient norm clipping
  • Normalise advantages within each mini-batch (zero-mean, unit-std)
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from dataset import EpisodeBuffer
from algorithms.mappo.actor import make_actor
from algorithms.mappo.critic import CentralisedCritic
from algorithms.mappo.buffer import MultiAgentRolloutBuffer
from algorithms.common.normalizer import RunningMeanStd
from algorithms.common.scheduler import LinearSchedule


class MAPPOTrainer:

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

        # ── Actors ────────────────────────────────────────────────────────
        self.actors = nn.ModuleList(
            [make_actor(obs_dim, n_actions, cfg) for _ in range(n_agents)]
        ).to(device)

        # ── Critic (shared or per-agent) ──────────────────────────────────
        if cfg["mappo_shared_critic"]:
            self.critics = nn.ModuleList(
                [CentralisedCritic(obs_dim, cfg["hidden_units"], cfg["hidden_layers"])]
            ).to(device)
            self._critic_for = lambda _: self.critics[0]
        else:
            self.critics = nn.ModuleList(
                [CentralisedCritic(obs_dim, cfg["hidden_units"], cfg["hidden_layers"])
                 for _ in range(n_agents)]
            ).to(device)
            self._critic_for = lambda i: self.critics[i]

        # ── Optimisers ────────────────────────────────────────────────────
        self.actor_optimisers = [
            torch.optim.Adam(
                self.actors[i].parameters(),
                lr=cfg["mappo_lr_actor"],
                eps=1e-5,
            )
            for i in range(n_agents)
        ]
        self.critic_optimiser = torch.optim.Adam(
            [p for c in self.critics for p in c.parameters()],
            lr=cfg["mappo_lr_critic"],
            eps=1e-5,
        )

        # ── Normalisers ───────────────────────────────────────────────────
        self.obs_norm:    Optional[RunningMeanStd] = (
            RunningMeanStd() if cfg["normalise_obs"] else None
        )
        self.reward_norm: Optional[RunningMeanStd] = (
            RunningMeanStd() if cfg["normalise_reward"] else None
        )

        # ── Entropy schedule ──────────────────────────────────────────────
        self.entropy_schedule = LinearSchedule(
            start   = cfg["mappo_entropy_start"],
            end     = cfg["mappo_entropy_end"],
            n_steps = cfg["mappo_entropy_decay_episodes"],
        )

        # ── Rollout buffer ────────────────────────────────────────────────
        self.buffer = MultiAgentRolloutBuffer(
            n_agents    = n_agents,
            gamma       = cfg["gamma"],
            gae_lambda  = cfg["mappo_gae_lambda"],
        )

        # Hyper-params
        self._clip          = cfg["mappo_clip_eps"]
        self._vf_clip       = cfg["mappo_value_clip_eps"] if cfg["mappo_value_clip"] else None
        self._vf_coef       = cfg["mappo_vf_coef"]
        self._grad_norm     = cfg["mappo_grad_norm"]
        self._ppo_epochs    = cfg["mappo_ppo_epochs"]
        self._n_mini_batch  = cfg["mappo_num_mini_batches"]
        self._eps_per_update = cfg.get("mappo_episodes_per_update", 1)
        self._reward_clip   = cfg["reward_clip"]

        self._train_step    = 0
        self._pending_episodes = 0   # episodes accumulated since last PPO update

    # ── Public API ────────────────────────────────────────────────────────

    def learn_episode(self, episode: EpisodeBuffer) -> Dict[str, float]:
        """
        Accumulate `mappo_episodes_per_update` episodes into the rollout buffer
        before running a PPO update.  Returns metrics on update steps, empty
        dict on accumulation-only steps.
        """
        self._populate_buffer(episode)
        self._pending_episodes += 1

        if self._pending_episodes < self._eps_per_update:
            return {}   # still accumulating

        # Enough episodes collected — compute returns and update
        self.buffer.compute_all_returns()
        metrics = self._ppo_update()
        self.buffer.clear_all()
        self._pending_episodes = 0
        self.entropy_schedule.step()
        return metrics

    @torch.no_grad()
    def evaluate(self, episodes: List[EpisodeBuffer]) -> Dict[str, float]:
        """Greedy-policy accuracy and mean reward over a list of episodes."""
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

    # ── Buffer population ─────────────────────────────────────────────────

    def _populate_buffer(self, episode: EpisodeBuffer):
        """Iterate over the episode and push each step into the buffer."""
        for aid, steps in episode.steps.items():
            if aid >= self.n_agents:
                continue
            hidden = self.actors[aid].init_hidden(1, self.device)
            for step in steps:
                # Update observation running stats BEFORE normalising
                if self.obs_norm is not None:
                    self.obs_norm.update(step.state[np.newaxis])

                obs    = self._norm_obs(step.state)
                reward = self._norm_reward(step.reward)

                # Forward pass: get value estimate and current log-prob
                obs_t = torch.as_tensor(obs[np.newaxis], device=self.device)
                with torch.no_grad():
                    action_t, log_prob_t, _, hidden = self.actors[aid].act(
                        obs_t, hidden, deterministic=False
                    )
                    value_t = self._critic_for(aid)(obs_t).squeeze()

                self.buffer.push(
                    agent_id = aid,
                    obs      = obs,
                    action   = step.action,       # use dataset action
                    log_prob = log_prob_t.item(),
                    reward   = reward,
                    value    = value_t.item(),
                    done     = step.done,
                )

    # ── AWR update (offline policy gradient) ─────────────────────────────

    def _ppo_update(self) -> Dict[str, float]:
        """
        Offline setting: use Advantage-Weighted Regression (AWR) instead of PPO.

        PPO ratio = exp(new_lp - old_lp) is always 1.0 in offline RL because
        old_lp was computed by the same policy on the same observation just
        moments ago.  This makes the surrogate loss zero after advantage
        normalisation — nothing learns.

        AWR actor loss:
            L = -mean( log π(a|s) * advantage )

        This directly maximises the log-probability of actions that led to
        above-average returns, which is exactly what we want.
        The critic is unchanged (still minimises MSE to GAE returns).
        """
        entropy_coef = self.entropy_schedule.value()
        totals = dict(
            actor_loss=0.0, critic_loss=0.0,
            entropy=0.0,    total_loss=0.0,
            approx_kl=0.0,  clip_frac=0.0,
        )
        n_updates = 0

        for _ in range(self._ppo_epochs):
            for batch in self.buffer.get_mini_batches(
                self._n_mini_batch, self.device, seed=self._train_step
            ):
                obs, acts, _, rets, advs, aids = batch   # old_lps ignored
                if advs.numel() > 1:
                    advs = (advs - advs.mean()) / (advs.std() + 1e-8)
                info = self._awr_update(obs, acts, rets, advs, aids, entropy_coef)
                for k, v in info.items():
                    totals[k] += v
                n_updates += 1
                self._train_step += 1

        return {k: v / max(n_updates, 1) for k, v in totals.items()}

    def _awr_update(
        self,
        obs:          torch.Tensor,
        actions:      torch.Tensor,
        returns:      torch.Tensor,
        advantages:   torch.Tensor,
        agent_ids:    torch.Tensor,
        entropy_coef: float,
    ) -> Dict[str, float]:

        total_al, total_cl, total_ent = 0.0, 0.0, 0.0
        n_agents_updated = 0

        for i in range(self.n_agents):
            mask = agent_ids == i
            if mask.sum() == 0:
                continue

            obs_i  = obs[mask]
            acts_i = actions[mask]
            adv_i  = advantages[mask]
            rets_i = returns[mask]

            if adv_i.numel() > 1:
                adv_i = (adv_i - adv_i.mean()) / (adv_i.std() + 1e-8)

            # ── Actor: AWR loss ───────────────────────────────────────────
            new_lp_i, ent_i = self.actors[i].evaluate_actions(obs_i, acts_i)
            entropy = ent_i.mean()
            # Weight log-probs by advantage — upweight good actions
            al = -(new_lp_i * adv_i.detach()).mean() - entropy_coef * entropy

            # ── Critic: MSE to GAE returns ────────────────────────────────
            vals = self._critic_for(i)(obs_i)
            cl   = 0.5 * ((vals - rets_i) ** 2).mean()

            loss = al + self._vf_coef * cl

            self.actor_optimisers[i].zero_grad()
            self.critic_optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actors[i].parameters(), self._grad_norm)
            nn.utils.clip_grad_norm_(
                [p for c in self.critics for p in c.parameters()], self._grad_norm
            )
            self.actor_optimisers[i].step()
            self.critic_optimiser.step()

            total_al  += al.item()
            total_cl  += cl.item()
            total_ent += entropy.item()
            n_agents_updated += 1

        n = max(n_agents_updated, 1)
        return dict(
            actor_loss  = total_al  / n,
            critic_loss = total_cl  / n,
            entropy     = total_ent / n,
            total_loss  = (total_al + self._vf_coef * total_cl) / n,
            approx_kl   = 0.0,   # not applicable for AWR
            clip_frac   = 0.0,
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    def _norm_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_norm is None:
            return obs.astype(np.float32)
        return self.obs_norm.normalize(obs)

    def _norm_reward(self, r: float) -> float:
        if self.reward_norm is None:
            return float(r)
        self.reward_norm.update(np.array([r]))
        normed = self.reward_norm.normalize(np.array([r], dtype=np.float32))
        return float(np.clip(normed[0], -self._reward_clip, self._reward_clip))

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
