# Hanabi Neural MAPPO Benchmark Integration

- **Branch:** `research/pr4-passive-mappo`
- **Active OC-MAPPO Gate:** **CLOSED (`DO_NOT_IMPLEMENT_ACTIVE_OPTIMIZER_YET`)**
- **Target Benchmark:** Two-player, 5-color, 5-rank Hanabi (`jaxmarl.make("hanabi")`, `obs_dim = 658`, `action_dim = 21`).

---

## 1. Environment Integration & Masking Invariants

Implemented in [`src/ia_mappo/mappo/wrappers.py`](../src/ia_mappo/mappo/wrappers.py) (`HanabiWorldStateWrapper`) and [`src/ia_mappo/mappo/baseline.py`](../src/ia_mappo/mappo/baseline.py):

1. **No privileged-information leakage into actors:** Individual actor observations `obs["agent_0"]` and `obs["agent_1"]` (`658` dims) are passed unmodified from JaxMARL Hanabi. Only `obs["world_state"]` (`2 * 658 + 2 = 1318` dims, concatenating both players' observations plus a 2-dim agent-ID one-hot) is passed to the centralized `CriticRNN`.
2. **Legal-action masking:** `HanabiWorldStateWrapper.get_avail_actions(state)` delegates to `env.get_legal_moves(state)`, masking illegal logits with `-1e10`.
3. **Acting-player loss masking (`MASK_INACTIVE_ACTOR_LOSS=True`):** On each Hanabi turn, the non-acting player has exactly one legal action (`noop`), so `active = (sum(avail > 0) > 1)` is `True` for only the acting player (`~50%` of transitions). Both `_actor_loss_fn` (advantage standardization, PPO clipped loss, entropy, KL, clip fraction) and passive surrogate diagnostics mask out inactive transitions.
4. **Verified invariants (`tests/test_hanabi_mappo.py`):**
   - Inactive players contribute zero action-ratio deviation (`|ratio - 1.0| < 1e-6`).
   - Same-timestep pairwise interaction statistics vanish (`raw_trans_pair == 0.0`, `raw_env_pair == 0.0`, `raw_ep_pair == 0.0` at `atol=1e-7`).

---

## 2. Deviations from Upstream Hanabi IPPO & Original MPE/SMAX MAPPO

- **vs. Upstream JaxMARL Hanabi IPPO:**
  - Actor & critic hidden width set to **`128`** (`FC_DIM_SIZE=128`, `GRU_HIDDEN_DIM=128`, `202,389` actor parameters) instead of `512` (configurable to `64, 128, 256`).
  - Uses a **centralized** `CriticRNN` over concatenated observations (`world_state`, `1318` dims) rather than a decentralized value head.
  - Explicitly masks inactive-player (`noop`) transitions out of PPO actor loss, advantage normalization, and entropy.
- **vs. Original MPE/SMAX MAPPO (`default_mpe_config`):**
  - `default_hanabi_config` uses upstream Hanabi PPO reference settings: `LR=5e-4`, `ANNEAL_LR=False`, `NUM_STEPS=128`, `UPDATE_EPOCHS=4`, `NUM_MINIBATCHES=4`, `GAMMA=0.99`, `GAE_LAMBDA=0.95`, `CLIP_EPS=0.2`, `ENT_COEF=0.01`, `VF_COEF=0.5`, `MAX_GRAD_NORM=0.5`, plus `USE_AVAIL_ACTIONS=True` and `MASK_INACTIVE_ACTOR_LOSS=True`.

---

## 3. Mixed-Checkpoint Compatibility, Cross-Play & OBL Evaluation

Implemented in [`src/ia_mappo/mappo/hanabi_eval.py`](../src/ia_mappo/mappo/hanabi_eval.py) and [`src/ia_mappo/mappo/hanabi_runner.py`](../src/ia_mappo/mappo/hanabi_runner.py):

- **Mixed-checkpoint evaluation (`eval_steps = 128` for 100% complete episodes):** Evaluates `J00 = (old, old)`, `J0k = (old, cand_k)`, `Jk0 = (cand_k, old)`, `Jkk = (cand_k, cand_k)` on paired deck seeds, reporting both:
  - `interaction_contrast = Jkk - Jk0 - J0k + J00`
  - `compatibility_gap = 0.5 * interaction_contrast`
- **Cross-play & OBL partner:** `evaluate_hanabi_crossplay` scores independently trained seeds in both `(A, B)` and `(B, A)` seatings; `evaluate_hanabi_obl_crossplay` integrates JaxMARL's `OBLAgentR2D2` (when `--obl_weights_path` is supplied).
- **Resumable H100 runner:** Saves/loads actor, critic, optimizer, env, and RNG state via `flax.serialization` (`--resume`), configured for PACE ICE H100 via [`scripts/pace_ice/hanabi_h100.sbatch`](../scripts/pace_ice/hanabi_h100.sbatch).

---

## 4. Local Hanabi Pilot Results (`configs/mappo/hanabi_pilot.json`)

- **Run:** `hanabi_pilot_w128_e4` (`seed=0`, `NUM_ENVS=32`, `NUM_STEPS=128`, `TOTAL_TIMESTEPS=131,072`, `32` updates, `eval_envs=16`, `eval_steps=128`, `100%` complete episodes).
- **Throughput & Learning:** `79.4s` wall time (`1650.1 steps/s` on local CPU); evaluation score `J00` rose from `0.000` (`u=0`, `life_exhaustion_rate = 1.000`) to `0.625` (`u=15`, `0.6875`) to `2.4375` (`u=31`, `0.1875`).
- **In-sample Optimism:** At `u=31`, `train_g1` climbed `+0.01126 -> +0.05338` across epochs `1..4` while held-out `ho_gae_g1` stayed `-0.00064 -> -0.00284` (`optimism_gae = +0.05622` at epoch 4).
- **Next Step:** Run [`configs/mappo/hanabi_dev_baseline.json`](../configs/mappo/hanabi_dev_baseline.json) (`3` seeds, `10M` steps) and [`configs/mappo/hanabi_scaling.json`](../configs/mappo/hanabi_scaling.json) on PACE ICE H100 via [`scripts/pace_ice/hanabi_h100.sbatch`](../scripts/pace_ice/hanabi_h100.sbatch).
