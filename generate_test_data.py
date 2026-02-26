#!/usr/bin/env python
"""
generate_test_data.py
---------------------
Generates a small synthetic CSV dataset for fast testing.

The data has a simple learnable pattern:
  - If state[0] > 0.5  → correct action is in the first half of action space
  - If state[0] <= 0.5 → correct action is in the second half
  Reward = 1.0 if agent took correct action, else 0.0

This means a trained agent SHOULD reach ~100% accuracy,
making it easy to verify the training loop is working.

Usage
~~~~~
    python generate_test_data.py

Outputs
~~~~~~~
    data/test_transitions.csv   (~5 MB, loads in seconds)

Then in config.py set:
    "data_path": "data/test_transitions.csv"
"""

import os
import random
import numpy as np
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
N_EPISODES    = 200       # enough for train(100) + eval(50) split
N_AGENTS      = 3         # fewer agents = faster
N_TIMESTEPS   = 20        # steps per episode per agent
STATE_DIM     = 20        # small fixed state
N_ACTIONS     = 10        # small action space
OUT_PATH      = "data/test_transitions.csv"
SEED          = 42
# ─────────────────────────────────────────────────────────────────────────────

def main():
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    os.makedirs("data", exist_ok=True)

    rows = []
    for ep_id in range(N_EPISODES):
        for t in range(N_TIMESTEPS):
            for agent_id in range(N_AGENTS):
                state      = rng.uniform(0, 1, STATE_DIM).astype(np.float32)
                next_state = rng.uniform(0, 1, STATE_DIM).astype(np.float32)

                # Learnable rule: state[0] determines which half of actions is correct
                if state[0] > 0.5:
                    correct_action = int(rng.integers(0, N_ACTIONS // 2))
                else:
                    correct_action = int(rng.integers(N_ACTIONS // 2, N_ACTIONS))

                # Simulate a random (untrained) agent
                action = int(rng.integers(0, N_ACTIONS))
                reward = 1.0 if action == correct_action else 0.0
                done   = (t == N_TIMESTEPS - 1)

                rows.append({
                    "episode_id":     ep_id,
                    "timestep":       t,
                    "agent_id":       agent_id,
                    "state":          ",".join(f"{x:.4f}" for x in state),
                    "next_state":     ",".join(f"{x:.4f}" for x in next_state),
                    "action":         action,
                    "reward":         reward,
                    "done":           done,
                    "correct_action": correct_action,
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)

    n_rows = len(df)
    size_kb = os.path.getsize(OUT_PATH) / 1024
    print(f"Generated {n_rows:,} rows  →  {OUT_PATH}  ({size_kb:.0f} KB)")
    print(f"Episodes : {N_EPISODES}  |  Agents : {N_AGENTS}  |  "
          f"State dim : {STATE_DIM}  |  Actions : {N_ACTIONS}")
    print(f"\nUpdate config.py:")
    print(f'  "data_path":      "data/test_transitions.csv",')
    print(f'  "train_episodes": 100,')
    print(f'  "eval_episodes":  50,')
    print(f'  "state_dim":      {STATE_DIM},')
    print(f'  "n_actions":      {N_ACTIONS},')
    print(f'  "n_agents":       {N_AGENTS},')

if __name__ == "__main__":
    main()
