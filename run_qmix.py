#!/usr/bin/env python
"""
run_qmix.py
-----------
Train and evaluate QMIX on the offline transition dataset.

QMIX training differs from MAPPO/COMA in that it uses an experience
replay buffer rather than on-policy rollouts:

  Phase 1 — Buffer pre-fill:
    Load all training episodes into the PER buffer before training begins.
    Observation and reward normalisers are updated during this pass.

  Phase 2 — Training:
    For each "episode" (iteration):
      • QMIXTrainer.train_step() — sample a prioritised mini-batch,
        compute Double-Q QMIX loss, update priorities.
      • Log metrics every `log_every` steps.
      • Evaluate every `eval_every` steps.
      • Hard-sync target networks every `qmix_target_update_every` steps.

Outputs → outputs/
  qmix_{ts}_learning.csv
  qmix_{ts}_eval.csv       (+ FINAL RESULTS block)
  qmix_{ts}_config.json
  qmix_{ts}_model.pt
"""

import random
import numpy as np
import torch

from config import CFG
from dataset import OfflineDataset
from algorithms.qmix.trainer import QMIXTrainer
from utils.io import make_run_paths, write_config, LearningCSV, EvalCSV

ALGO = "qmix"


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
    print(f"  QMIX   |  device={device}")
    print(f"{bar}\n")

    # ── Dataset ───────────────────────────────────────────────────────────
    ds = OfflineDataset(cfg)
    cfg.update(state_dim=ds.state_dim, n_actions=ds.n_actions, n_agents=ds.n_agents)

    train_ids, eval_ids = ds.split(cfg["train_episodes"], cfg["eval_episodes"], cfg["seed"])
    print(f"  Train : {len(train_ids)} episodes → {len(train_ids)} buffer fills")
    print(f"  Eval  : {len(eval_ids)}  episodes\n")

    # ── Outputs ───────────────────────────────────────────────────────────
    paths = make_run_paths(ALGO, cfg)
    write_config(paths["config"], cfg, runtime=dict(
        device=str(device), dataset_episodes=ds.n_episodes,
    ))
    learn_csv = LearningCSV(paths["learning"])
    eval_csv  = EvalCSV(paths["eval"])

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = QMIXTrainer(
        obs_dim   = ds.state_dim,
        n_actions = ds.n_actions,
        n_agents  = ds.n_agents,
        cfg       = cfg,
        device    = device,
    )

    # ── Pre-load eval episodes ────────────────────────────────────────────
    print("  Loading eval episodes …")
    eval_episodes = ds.load_episodes(eval_ids)

    # ── Phase 1: Fill replay buffer ────────────────────────────────────────
    print("  Pre-filling PER replay buffer …")
    for ep_id in train_ids:
        eps = ds.load_episodes([ep_id])
        if eps:
            trainer.load_episode(eps[0])
    print(f"  Buffer size: {len(trainer.buffer)} transitions\n")

    # ── Phase 2: Training gradient steps ──────────────────────────────────
    # Number of gradient steps = train_episodes (one conceptual "episode" per step)
    n_steps    = cfg["train_episodes"]
    eval_every = cfg["eval_every"]
    log_every  = cfg["log_every"]

    for step in range(1, n_steps + 1):
        metrics = trainer.train_step()

        if metrics is None:
            # Buffer not warm yet
            if step % log_every == 0:
                print(f"  [step {step:>4}/{n_steps}] warming up buffer …")
            continue

        learn_csv.write(step, metrics)

        if step % log_every == 0:
            print(
                f"  [step {step:>4}/{n_steps}] "
                f"loss={metrics.get('qmix_loss', 0):.4f}  "
                f"td_err={metrics.get('mean_td_error', 0):.4f}"
            )

        if step % eval_every == 0 or step == n_steps:
            print(f"\n  ── Eval @ step {step} ──")
            em = trainer.evaluate(eval_episodes)
            eval_csv.write(checkpoint=step, eval_ep=0, metrics=em)
            print(f"     acc={em['accuracy']:.4f}  r={em['mean_reward']:.4f}\n")

    # ── Finalise ──────────────────────────────────────────────────────────
    summary = eval_csv.write_final_results()
    learn_csv.close()
    eval_csv.close()

    if cfg.get("save_model"):
        trainer.save(paths["model"])
        print(f"  model   → {paths['model']}")

    print(f"\n{bar}")
    print(f"  QMIX complete")
    print(f"  learning → {paths['learning']}")
    print(f"  eval     → {paths['eval']}")
    print(f"  config   → {paths['config']}")
    if summary:
        print(f"  final accuracy  : {summary['final_mean_accuracy']}")
        print(f"  final reward    : {summary['final_mean_reward']}")
    print(f"{bar}\n")


if __name__ == "__main__":
    main()
