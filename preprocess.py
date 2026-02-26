#!/usr/bin/env python
"""
preprocess.py
-------------
One-time CSV → Parquet conversion. Saves a metadata.json alongside it
so dataset.py never needs to scan the full file for vocab/episode list.

Outputs
~~~~~~~
  data/transitions.parquet   — compressed parquet, episode_id column indexed
  data/metadata.json         — action vocab, n_agents, all episode_ids

Usage
~~~~~
    pip install pyarrow
    python preprocess.py

Then update config.py:
    "data_path": "data/transitions.parquet"
"""

import json, os, sys, time
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── Edit if your paths differ ─────────────────────────────────────────────────
CSV_PATH     = "data/processed/experience_processed_b.csv"
PARQUET_OUT  = "data/transitions.parquet"
METADATA_OUT = "data/metadata.json"
CHUNK_SIZE   = 200_000
COL_EPISODE  = "episode_id"
COL_ACTION   = "action"
COL_AGENT    = "agent_id"
COL_STATE    = "state"
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: {CSV_PATH} not found.")
        sys.exit(1)
    try:
        import pyarrow
    except ImportError:
        print("ERROR: run  pip install pyarrow")
        sys.exit(1)

    os.makedirs(os.path.dirname(PARQUET_OUT) or ".", exist_ok=True)
    t0 = time.time()

    writer      = None
    total_rows  = 0
    chunk_num   = 0
    episode_ids = set()
    action_ids  = set()
    agent_ids   = set()
    state_dim_counts: dict = {}

    print(f"Pass 1 — streaming CSV → Parquet ({CHUNK_SIZE:,} rows/chunk) …")
    for chunk in pd.read_csv(CSV_PATH, chunksize=CHUNK_SIZE, low_memory=False):
        # Accumulate metadata
        episode_ids.update(chunk[COL_EPISODE].unique().tolist())
        action_ids.update(chunk[COL_ACTION].unique().tolist())
        agent_ids.update(chunk[COL_AGENT].unique().tolist())
        for raw in chunk[COL_STATE].dropna().iloc[:50]:
            import numpy as np
            v = len(np.fromstring(str(raw).strip(), sep=",", dtype=np.float32))
            state_dim_counts[v] = state_dim_counts.get(v, 0) + 1

        # Write parquet chunk
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(PARQUET_OUT, table.schema, compression="snappy")
        writer.write_table(table)
        total_rows += len(chunk)
        chunk_num  += 1
        del chunk, table

        if chunk_num % 5 == 0:
            print(f"  {total_rows:,} rows  ({time.time()-t0:.0f}s)", flush=True)

    if writer:
        writer.close()

    # Build metadata
    sorted_actions = sorted(action_ids)
    act_to_idx     = {int(a): i for i, a in enumerate(sorted_actions)}
    state_dim      = max(state_dim_counts, key=state_dim_counts.get) if state_dim_counts else 0
    if len(state_dim_counts) > 1:
        print(f"  WARNING: variable state lengths {state_dim_counts}, using {state_dim}")

    metadata = {
        "total_rows":    total_rows,
        "n_episodes":    len(episode_ids),
        "n_actions":     len(sorted_actions),
        "n_agents":      len(agent_ids),
        "state_dim":     state_dim,
        "act_to_idx":    act_to_idx,
        "episode_ids":   sorted(int(e) for e in episode_ids),
    }
    with open(METADATA_OUT, "w") as fh:
        json.dump(metadata, fh)

    size_gb = os.path.getsize(PARQUET_OUT) / 1e9
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min")
    print(f"  {total_rows:,} rows → {PARQUET_OUT} ({size_gb:.2f} GB)")
    print(f"  {len(episode_ids):,} episodes, {len(sorted_actions)} actions, {len(agent_ids)} agents")
    print(f"  Metadata → {METADATA_OUT}")
    print(f"\nUpdate config.py:  \"data_path\": \"{PARQUET_OUT}\"")

if __name__ == "__main__":
    main()
