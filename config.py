"""
config.py
---------
Single source of truth for all hyperparameters.
All run_*.py scripts import CFG from here.
Algorithm-specific keys are namespaced (mappo_*, coma_*, qmix_*).
"""

CFG = {
    # ── Paths ─────────────────────────────────────────────────────────────
    "data_path":  "data/processed/experience_processed_b.csv",
    "output_dir": "outputs",

    # ── Dataset column names ───────────────────────────────────────────────
    "col_episode":        "episode_id",
    "col_timestep":       "timestep",
    "col_agent":          "agent_id",
    "col_state":          "state",
    "col_next_state":     "next_state",
    "col_action":         "action",
    "col_reward":         "reward",
    "col_done":           "done",
    "col_correct_action": "correct_action",

    # ── Problem dimensions (None = auto-inferred) ──────────────────────────
    "state_dim": None,
    "n_actions": None,
    "n_agents":  None,

    # ── Data loading ───────────────────────────────────────────────────────
    "chunk_size":       250_000,
    "train_episodes":   5000,
    "eval_episodes":    200,

    # ── Training (shared) ─────────────────────────────────────────────────
    "gamma":       0.99,
    "eval_every":  500,
    "seed":        0,
    "eval_greedy": True,

    # ── Normalisation ─────────────────────────────────────────────────────
    "normalise_obs":    True,
    "normalise_reward": True,
    "reward_clip":      10.0,    # clip normalised rewards to ±reward_clip

    # ── Network (shared) ──────────────────────────────────────────────────
    "hidden_units":  256,
    "hidden_layers": 2,
    "use_rnn":       False,      # swap MLP layers for a GRU trunk
    "rnn_hidden":    256,

    # ── MAPPO ─────────────────────────────────────────────────────────────
    "mappo_lr_actor":       1e-4,
    "mappo_lr_critic":      3e-4,
    "mappo_ppo_epochs":     4,
    "mappo_num_mini_batches": 1,
    "mappo_episodes_per_update": 10,  # accumulate this many episodes before AWR update
    "mappo_clip_eps":       0.2,
    "mappo_gae_lambda":     0.95,
    "mappo_entropy_start":  0.05,
    "mappo_entropy_end":    0.005,
    "mappo_entropy_decay_episodes": 400,
    "mappo_value_clip":     True,  # also clip value function loss
    "mappo_value_clip_eps": 0.2,
    "mappo_vf_coef":        0.5,
    "mappo_grad_norm":      0.5,
    "mappo_shared_critic":  True,  # single critic shared across agents

    # ── COMA ──────────────────────────────────────────────────────────────
    "coma_lr_actor":        5e-4,
    "coma_lr_critic":       1e-3,
    "coma_td_lambda":       0.8,
    "coma_critic_train_steps": 4,  # critic gradient steps per actor step
    "coma_entropy_start":   0.05,
    "coma_entropy_end":     0.005,
    "coma_entropy_decay_episodes": 400,
    "coma_grad_norm":       5.0,
    "coma_target_update_every": 200,  # hard-copy critic target every N steps

    # ── QMIX ──────────────────────────────────────────────────────────────
    "qmix_lr":                   5e-4,
    "qmix_embed_dim":            64,    # mixing network embedding width
    "qmix_hypernet_embed":       64,    # hyper-network hidden dim
    "qmix_double_q":             True,
    "qmix_grad_norm":            10.0,
    "qmix_target_update_every":  20,    # hard-copy target nets every N episodes
    "qmix_buffer_capacity":      50_000,
    "qmix_batch_size":           128,   # replay sample size (separate from rollout)
    "qmix_per_alpha":            0.6,   # PER priority exponent
    "qmix_per_beta_start":       0.4,   # IS weight annealing start
    "qmix_per_beta_end":         1.0,
    "qmix_per_beta_decay_steps": 100_000,
    "qmix_per_eps":              1e-6,  # small constant to avoid zero priority
    "qmix_eps_start":            1.0,   # ε-greedy (not used offline, kept for API)
    "qmix_eps_end":              0.05,
    "qmix_eps_decay_steps":      50_000,
    "qmix_min_buffer_episodes":  32,    # start training once buffer has this many episodes

    # ── Misc ──────────────────────────────────────────────────────────────
    "save_model":  True,
    "log_every":   50,           # print training stats every N updates
}
