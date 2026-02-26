"""
utils/io.py
-----------
Standardised file output layer.

Every run produces exactly three files:
  {algo}_{ts}_learning.csv   — streaming per-episode training metrics
  {algo}_{ts}_eval.csv       — per-checkpoint eval rows + FINAL RESULTS block
  {algo}_{ts}_config.json    — full CFG + runtime-inferred dims
"""

import csv
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional


def make_run_paths(algo: str, cfg: dict) -> Dict[str, str]:
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = cfg.get("output_dir", "outputs")
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f"{algo}_{ts}")
    return dict(
        learning = f"{stem}_learning.csv",
        eval     = f"{stem}_eval.csv",
        config   = f"{stem}_config.json",
        model    = f"{stem}_model.pt",
    )


def write_config(path: str, cfg: dict, runtime: Optional[Dict[str, Any]] = None):
    payload = {**cfg}
    if runtime:
        payload["_runtime"] = runtime
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"  config  → {path}")


# ── Learning CSV ──────────────────────────────────────────────────────────────

_LEARN_COLS = [
    "episode", "actor_loss", "critic_loss", "entropy",
    "total_loss", "mean_reward", "approx_kl", "clip_frac",
    "mean_td_error",
]


class LearningCSV:

    def __init__(self, path: str):
        self.path = path
        self._fh  = open(path, "w", newline="")
        self._w   = csv.DictWriter(
            self._fh, fieldnames=_LEARN_COLS, extrasaction="ignore"
        )
        self._w.writeheader()

    def write(self, episode: int, metrics: Dict[str, float]):
        self._w.writerow({"episode": episode, **metrics})
        self._fh.flush()

    def close(self):
        self._fh.close()


# ── Eval CSV ──────────────────────────────────────────────────────────────────

_EVAL_COLS = ["checkpoint", "eval_ep", "accuracy", "mean_reward"]


class EvalCSV:

    def __init__(self, path: str):
        self.path  = path
        self._fh   = open(path, "w", newline="")
        self._w    = csv.DictWriter(
            self._fh, fieldnames=_EVAL_COLS, extrasaction="ignore"
        )
        self._w.writeheader()
        self._rows: List[Dict] = []

    def write(self, checkpoint: int, eval_ep: int, metrics: Dict[str, float]):
        row = {"checkpoint": checkpoint, "eval_ep": eval_ep, **metrics}
        self._rows.append(row)
        self._w.writerow(row)
        self._fh.flush()

    def write_final_results(self) -> Dict[str, Any]:
        if not self._rows:
            return {}

        accs    = [r["accuracy"]    for r in self._rows]
        rewards = [r["mean_reward"] for r in self._rows]
        cps     = sorted({r["checkpoint"] for r in self._rows})

        last_cp   = cps[-1]
        last_rows = [r for r in self._rows if r["checkpoint"] == last_cp]

        summary = dict(
            total_eval_episodes    = len(self._rows),
            eval_checkpoints       = len(cps),
            overall_mean_accuracy  = round(sum(accs)    / len(accs),    6),
            overall_mean_reward    = round(sum(rewards)  / len(rewards), 6),
            best_accuracy          = round(max(accs),    6),
            best_reward            = round(max(rewards), 6),
            final_checkpoint       = last_cp,
            final_mean_accuracy    = round(
                sum(r["accuracy"]    for r in last_rows) / len(last_rows), 6
            ),
            final_mean_reward      = round(
                sum(r["mean_reward"] for r in last_rows) / len(last_rows), 6
            ),
        )

        self._fh.write("\n")
        self._fh.write("FINAL RESULTS\n")
        fw = csv.DictWriter(self._fh, fieldnames=["metric", "value"])
        fw.writeheader()
        for k, v in summary.items():
            fw.writerow({"metric": k, "value": v})
        self._fh.flush()
        return summary

    def close(self):
        self._fh.close()
