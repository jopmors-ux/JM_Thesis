#!/usr/bin/env python
"""
run_coma.py
-----------
Train and evaluate COMA on the offline transition dataset.

Training procedure (episode-based):
  For each training episode:
    1. Load the episode and reconstruct the joint timestep view.
    2. COMATrainer.learn_episode() — for each focal agent:
         • Build other-agents one-hot encodings.
         • Update critic `critic_train_steps` times (TD(λ) targets).
         • Compute counterfactual advantage and update actor.
    3. Log metrics every `log_every` episodes.
    4. Evaluate every `eval_every` episodes.

Outputs → outputs/
  coma_{ts}_learning.csv
  coma_{ts}_eval.csv       (+ FINAL RESULTS block)
  coma_{ts}_config.json
  coma_{ts}_model.pt
"""

import random
import numpy as np
import torch

from config import CFG
from dataset import OfflineDataset
from algorithms.coma.trainer import COMATrainer
from utils.io import make_run_paths, write_config, LearningCSV, EvalCSV

ALGO = "coma"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    cfg    = CFG.copy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg["seed"])

    bar = "=" * 55
    print(f"\n{bar}")
    print(f"  COMA   |  device={device}")
    print(f"{bar}\n")

    # ── Dataset ───────────────────────────────────────────────────────────
    ds = OfflineDataset(cfg)
    cfg.update(state_dim=ds.state_dim, n_actions=ds.n_actions, n_agents=ds.n_agents)

    train_ids, eval_ids = ds.split(cfg["train_episodes"], cfg["eval_episodes"], cfg["seed"])
    print(f"  Train : {len(train_ids)} episodes")
    print(f"  Eval  : {len(eval_ids)}  episodes\n")

    # ── Outputs ───────────────────────────────────────────────────────────
    paths = make_run_paths(ALGO, cfg)
    write_config(paths["config"], cfg, runtime=dict(
        device=str(device), dataset_episodes=ds.n_episodes,
    ))
    learn_csv = LearningCSV(paths["learning"])
    eval_csv  = EvalCSV(paths["eval"])

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = COMATrainer(
        obs_dim   = ds.state_dim,
        n_actions = ds.n_actions,
        n_agents  = ds.n_agents,
        cfg       = cfg,
        device    = device,
    )

    # ── Pre-load eval episodes ────────────────────────────────────────────
    print("  Loading eval episodes …")
    eval_episodes = ds.load_episodes(eval_ids)

    # ── Training loop ─────────────────────────────────────────────────────
    n_train    = len(train_ids)
    eval_every = cfg["eval_every"]
    log_every  = cfg["log_every"]
    running_reward = 0.0

    for i, ep_id in enumerate(train_ids, start=1):
        eps = ds.load_episodes([ep_id])
        if not eps:
            continue
        ep = eps[0]

        ep_reward = sum(s.reward for s in ep.all_steps()) / max(len(ep.all_steps()), 1)
        running_reward = 0.95 * running_reward + 0.05 * ep_reward

        metrics = trainer.learn_episode(ep)
        if not metrics:
            continue
        metrics["mean_reward"] = ep_reward

        learn_csv.write(i, metrics)

        if i % log_every == 0:
            print(
                f"  [ep {i:>4}/{n_train}] "
                f"al={metrics.get('actor_loss', 0):.4f}  "
                f"cl={metrics.get('critic_loss', 0):.4f}  "
                f"ent={metrics.get('entropy', 0):.4f}  "
                f"r̄={running_reward:.4f}"
            )

        if i % eval_every == 0 or i == n_train:
            print(f"\n  ── Eval @ ep {i} ──")
            em = trainer.evaluate(eval_episodes)
            eval_csv.write(checkpoint=i, eval_ep=0, metrics=em)
            print(f"     acc={em['accuracy']:.4f}  r={em['mean_reward']:.4f}\n")

    # ── Finalise ──────────────────────────────────────────────────────────
    summary = eval_csv.write_final_results()
    learn_csv.close()
    eval_csv.close()

    if cfg.get("save_model"):
        trainer.save(paths["model"])
        print(f"  model   → {paths['model']}")

    print(f"\n{bar}")
    print(f"  COMA complete")
    print(f"  learning → {paths['learning']}")
    print(f"  eval     → {paths['eval']}")
    print(f"  config   → {paths['config']}")
    if summary:
        print(f"  final accuracy  : {summary['final_mean_accuracy']}")
        print(f"  final reward    : {summary['final_mean_reward']}")
    print(f"{bar}\n")


if __name__ == "__main__":
    main()
