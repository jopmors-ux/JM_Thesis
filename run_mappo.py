#!/usr/bin/env python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import random
import numpy as np
import torch

from config import CFG
from dataset import OfflineDataset
from algorithms.mappo.trainer import MAPPOTrainer
from utils.io import make_run_paths, write_config, LearningCSV, EvalCSV

ALGO = "mappo"

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def main():
    cfg    = CFG.copy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg["seed"])

    bar = "=" * 55
    print(f"\n{bar}\n  MAPPO  |  device={device}\n{bar}\n")

    ds = OfflineDataset(cfg)
    cfg.update(state_dim=ds.state_dim, n_actions=ds.n_actions, n_agents=ds.n_agents)

    train_ids, eval_ids = ds.split(cfg["train_episodes"], cfg["eval_episodes"], cfg["seed"])
    eps_per_update      = cfg.get("mappo_episodes_per_update", 10)
    print(f"  Train : {len(train_ids)} episodes  ({len(train_ids)//eps_per_update} updates)")
    print(f"  Eval  : {len(eval_ids)} episodes\n")

    paths = make_run_paths(ALGO, cfg)
    write_config(paths["config"], cfg, runtime=dict(device=str(device)))
    learn_csv = LearningCSV(paths["learning"])
    eval_csv  = EvalCSV(paths["eval"])

    trainer = MAPPOTrainer(
        obs_dim=ds.state_dim, n_actions=ds.n_actions,
        n_agents=ds.n_agents, cfg=cfg, device=device,
    )

    print("  Loading eval episodes …")
    eval_episodes = ds.load_episodes(eval_ids)

    n_train    = len(train_ids)
    eval_every = cfg["eval_every"]
    log_every  = cfg["log_every"]
    running_reward = 0.0
    update_num     = 0

    # ── Batch episode loading by eps_per_update ────────────────────────────
    # Instead of loading one episode at a time (500 parquet reads),
    # load eps_per_update episodes together (1 parquet read per update).
    for batch_start in range(0, n_train, eps_per_update):
        batch_ids = train_ids[batch_start: batch_start + eps_per_update]
        episodes  = ds.load_episodes(batch_ids)   # ONE parquet read for all

        metrics = {}
        for ep in episodes:
            ep_reward = (
                sum(s.reward for s in ep.all_steps()) /
                max(len(ep.all_steps()), 1)
            )
            running_reward = 0.95 * running_reward + 0.05 * ep_reward
            metrics = trainer.learn_episode(ep)   # accumulates until threshold

        update_num += 1
        ep_num      = min(batch_start + eps_per_update, n_train)

        if metrics:
            metrics["mean_reward"] = running_reward
            learn_csv.write(ep_num, metrics)

        if update_num % log_every == 0:
            if metrics:
                print(
                    f"  [upd {update_num:>4} / ep {ep_num:>5}/{n_train}] "
                    f"al={metrics.get('actor_loss',0):.4f}  "
                    f"cl={metrics.get('critic_loss',0):.4f}  "
                    f"ent={metrics.get('entropy',0):.4f}  "
                    f"r̄={running_reward:.4f}"
                )
            else:
                print(f"  [ep {ep_num:>5}/{n_train}] accumulating …  r̄={running_reward:.4f}")

        if ep_num % eval_every == 0 or ep_num >= n_train:
            print(f"\n  ── Eval @ ep {ep_num} (update {update_num}) ──")
            em = trainer.evaluate(eval_episodes)
            eval_csv.write(checkpoint=ep_num, eval_ep=0, metrics=em)
            print(f"     acc={em['accuracy']:.4f}  r={em['mean_reward']:.4f}\n")

    summary = eval_csv.write_final_results()
    learn_csv.close(); eval_csv.close()

    if cfg.get("save_model"):
        trainer.save(paths["model"])
        print(f"  model → {paths['model']}")

    print(f"\n{bar}\n  MAPPO complete")
    print(f"  learning → {paths['learning']}")
    print(f"  eval     → {paths['eval']}")
    if summary:
        print(f"  final accuracy : {summary['final_mean_accuracy']}")
        print(f"  final reward   : {summary['final_mean_reward']}")
    print(f"{bar}\n")

if __name__ == "__main__":
    main()
