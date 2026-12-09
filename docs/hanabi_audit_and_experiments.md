# Neural Hanabi Baseline Audit, Experimental Infrastructure & Pilot Comparison

- **Branch:** `research/pr4-passive-mappo`
- **Scope:** Full-scale 2-player Hanabi (`5` colors, `5` ranks, `obs_dim=658`, `action_dim=21`), plus `3`- and `4`-player (`ENV_KWARGS={"num_agents": N}`) extensions, reproducible MAPPO/IPPO baselines, GPU-resident active optimizer comparison arms (`standard`, `kl_early_stop`, `heldout_g1`, `oc_mappo`), and PACE ICE H100 tooling.

---

## 1. Hanabi Baseline Audit Findings

Audited [`src/ia_mappo/mappo/wrappers.py`](../src/ia_mappo/mappo/wrappers.py), [`src/ia_mappo/mappo/baseline.py`](../src/ia_mappo/mappo/baseline.py), and [`src/ia_mappo/mappo/hanabi_eval.py`](../src/ia_mappo/mappo/hanabi_eval.py) against JaxMARL Hanabi (`HanabiEnv`, `HanabiGame`, `MultiAgentEnv`, `LogWrapper`) and original MAPPO (Yu et al., 2022):

1. **Bug Found & Fixed — Auto-Reset Masked `out_of_lives` on Terminal Steps:** `MultiAgentEnv.step` resets `env_state` back to `life_tokens=3` / `out_of_lives=False` on `done["__all__"] == True` before returning `next_es`. Reading `next_es.env_state.out_of_lives` after stepping missed bombed terminal episodes that had nonzero prior score. Fixed in [`hanabi_eval.py`](../src/ia_mappo/mappo/hanabi_eval.py) via exact pre-step state inspection (`pre_one_life & was_play & (rew_team <= 0.0) & done_env`), verified in `test_hanabi_exact_bombed_detection_under_autoreset`.
2. **Centralized Critic State (`concat_obs` vs. `agent_specific`) without Actor Leakage:** Actor observations `obs["agent_i"]` are passed unmodified from JaxMARL Hanabi (zero own-hand leakage). `HanabiWorldStateWrapper` now supports both `"concat_obs"` (JaxMARL-style concatenated observations + agent-ID one-hot: `1318` dims for `N=2`) and `"agent_specific"` (original MAPPO AS(s) style `obs[a] + all_hands_flat + agent_id`: `910` dims for `N=2`, `1334` for `N=3`, `1445` for `N=4`, avoiding `N * obs_dim` bloat for `N >= 3`).
3. **Legal-Action & Active-Player Masking:** `get_avail_actions` delegates to `env.get_legal_moves`; `_actor_loss_fn` masks advantage standardization, clipped surrogate loss, entropy, KL, and clip fraction with `tb_sub.active` (`sum(avail > 0) > 1`), while `_critic_loss_fn` remains unmasked across all game steps since both players receive team reward and state values at every turn. Inactive players have verified zero ratio deviation (`atol=1e-6`) and zero same-timestep pairwise interaction (`atol=1e-7`).
4. **Terminal GAE & Recurrent Processing:** `Transition.done` carries `last_done` matching rollout carry resets in `ScannedRNN`, and `_calculate_gae` zeros `next_val` and backward GAE carry on `global_done` (`1.0 - tr.global_done`).
5. **Differences vs. Upstream Reference Implementations:**
   - **Original MAPPO (Yu et al., 2022):** Uses `LR=7e-4`, `UPDATE_EPOCHS=15`, `NUM_MINIBATCHES=1`, `CRITIC_STATE_MODE="agent_specific"`, and our codebase retains JaxMARL's `CriticRNN` clipped value loss with `ReLU` + orthogonal init (`default_hanabi_original_mappo_config`, width `128`/`256`/`512`) instead of PopArt/ValueNorm/LayerNorm.
   - **JaxMARL Hanabi IPPO:** Upstream IPPO uses width `512` and decentralized local-observation critic; our controlled `default_hanabi_ippo_config` (`CRITIC_TYPE="decentralized"`) matches `ActorRNN`/`CriticRNN` and active masking directly against `default_hanabi_config`.
6. **Evaluation Action-Selection & Horizon:** Complete 2-player games with hints exceed `80` steps, so evaluation uses `eval_steps=128` (`require_complete_episodes=True`). Stochastic sampling (`deterministic=False`) matches training policy `pi`, with optional `deterministic=True` toggle.

---

## 2. GPU-Resident Active Optimizer Arms & Resumable Infrastructure

Implemented inside JIT-compiled `single_update_step` in [`baseline.py`](../src/ia_mappo/mappo/baseline.py) (zero per-step Python overhead, zero CPU parameter transfers):
- **`standard`**: Unmodified baseline PPO (`4` or `8` epochs, or tuned fixed depth).
- **`kl_early_stop`**: Evaluates all candidate epochs `0..K` in parallel via `jax.vmap` on GPU, rolls back to `argmax_{k: KL_k <= KL_LIMIT} train_gain_k` restoring `(params, opt_state, step)`.
- **`heldout_g1`**: Rolls out `VAL_ENVS` validation environments under `(old_actor, old_critic)` using Stream A's `(mean, std)` advantage scaling, charging `(NUM_ENVS + VAL_ENVS) * NUM_STEPS` per update against `TOTAL_TIMESTEPS`.
- **`oc_mappo`** (behind `OPTIMIZER_MODE="oc_mappo"`): Computes `score_k = train_gain_k - estimated_optimism_k` with epoch-0 fallback (`estimated_optimism_0 == 0.0`) and common `KL_LIMIT` safeguard, using matrix-free `jax.vmap(jax.grad)` cluster variance (`sgd_trace_heuristic` or `adam_precond_heuristic`, explicitly labeled **heuristic** for multi-epoch Adam), restoring actor `(params, opt_state, step)`.
- **Checkpointing & Profiling:** `flax.serialization` saves/restores `(actor_ts, critic_ts, env_state, obsv, last_done, hstates, rng, update_step)` via `--resume`. [`hanabi_runner.py`](../src/ia_mappo/mappo/hanabi_runner.py) separates lightweight per-update `hanabi_learning_curves.csv` from scheduled `hanabi_checkpoints.csv` (`J00, J0k, Jk0, Jkk, C_k`, `Stream B/C1/C2`, gradient covariance) and profiles `compile_wall_s`, `train_steps_per_sec`, `diag_overhead_s`, and `gpu_peak_memory_mb`.

---

## 3. Local Matched-Budget Pilot (`configs/mappo/hanabi_smoke.json`)

Executed locally on CPU (`131,072` interaction budget, width `128`, `202,389` actor params, seed `0`, `eval_steps=128`):

| Run ID | Optimizer Mode | Updates | Total Env Steps | Eval Score ± SE | AUC (Steps) | Mean Sel Epoch | Compile (s) | Train Steps/s | Diag Overhead (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoke_standard_4ep` | `standard` | 32 | 131,072 | `1.906 ± 0.282` | `0.535` | `4.00` | `11.85` | `3552.1` | `11.33` |
| `smoke_kl_early_stop` | `kl_early_stop` (`8ep`, `KL<=0.03`) | 32 | 131,072 | `1.500 ± 0.354` | `0.456` | `7.97` | `12.74` | `1786.3` | `14.23` |
| `smoke_heldout_g1` | `heldout_g1` (`8ep`, `VAL_ENVS=8`) | 25 | 128,000 | `0.906 ± 0.176` | `0.355` | `3.72` | `15.48` | `1830.6` | `14.73` |
| `smoke_oc_mappo` | `oc_mappo` (`8ep`, `sgd_trace_heuristic`) | 32 | 131,072 | `1.812 ± 0.340` | `0.456` | `8.00` | `14.76` | `1517.1` | `15.51` |

*Note:* These `131k`-step CPU smoke runs validate end-to-end correctness and budget parity only; 10M/100M-step H100 runs are required to evaluate convergence and competitive Hanabi scores (paper `23.89`). Notice `heldout_g1` completed `25` updates (`128,000` steps) vs `32` updates due to charging its `VAL_ENVS=8` validation budget, and `smoke_oc_mappo` kept `mean_selected_epoch = 8.00` under `sgd_trace_heuristic` (`LR=5e-4`).

### 3.1 PACE ICE GPU Verification (`7641330`, `NVIDIA L40S 46068 MiB`, `results/hanabi_gpu_smoke`)

Executed on PACE ICE `coc-gpu` (`jax devices: [CudaDevice(id=0)]`, wall time `00:10:39`, `0` errors, all `ckpt_*.bin` states saved):

| Run ID | Peak GPU Mem | Compile (s) | Train Steps/s | AUC (Steps) | Eval Score ± SE | Mean Sel Epoch |
|---|---:|---:|---:|---:|---:|---:|
| `smoke_standard_4ep` | `559.14 MiB` | `72.19` | `2285.6` | `0.376` | `0.688 ± 0.176` | `4.00` |
| `smoke_kl_early_stop` | `559.14 MiB` | `41.41` | `2014.8` | `0.563` | `1.688 ± 0.286` | `7.81` |
| `smoke_heldout_g1` | `559.14 MiB` | `47.39` | `1604.1` | `0.355` | `0.656 ± 0.177` | `4.24` |
| `smoke_oc_mappo` | `559.14 MiB` | `44.36` | `1859.1` | `0.505` | `1.094 ± 0.328` | `8.00` |

- **Queued 10M-Step Stage A H100 Arrays (`ice-gpu`):**
  - `7641331_[0-2]`: `hanabi_stage_a_baselines.json` (`PENDING`, Priority; released transient hold on task `0`).
  - `7641332_[0-2]`: `hanabi_stage_a_matched_budget.json` (`PENDING`, Priority).

---

## 4. Reproducible PACE ICE GPU Commands

From the repository root after `uv sync --frozen --extra mappo --extra cuda`:
*(Note: H100 nodes reside in `--partition=ice-gpu`; for faster turnaround on A100/L40S in `coc-gpu`, override `--partition=coc-gpu --gres=gpu:a100:1` or `--gres=gpu:1`.)*

1. **Single-seed smoke run:**
   ```bash
   RUN_DIR=$HOME/scratch/drl-mappo-runs/hanabi_smoke_$(date +%Y%m%d_%H%M%S)
   mkdir -p "$RUN_DIR/logs"
   sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_smoke.json" scripts/pace_ice/hanabi_h100.sbatch
   ```
2. **Three-seed Stage A baseline comparison (10M steps: JaxMARL MAPPO, Original MAPPO, IPPO, widths 128/256/512):**
   ```bash
   RUN_DIR=$HOME/scratch/drl-mappo-runs/hanabi_stage_a_base_$(date +%Y%m%d_%H%M%S)
   mkdir -p "$RUN_DIR/logs"
   sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_stage_a_baselines.json" scripts/pace_ice/hanabi_h100.sbatch
   ```
3. **Three-seed Stage A matched-budget 6-arm comparison (10M steps):**
   ```bash
   RUN_DIR=$HOME/scratch/drl-mappo-runs/hanabi_matched_10m_$(date +%Y%m%d_%H%M%S)
   mkdir -p "$RUN_DIR/logs"
   sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_stage_a_matched_budget.json" scripts/pace_ice/hanabi_h100.sbatch
   ```
4. **Resume an interrupted job (re-submit with same `RUN_DIR`):**
   ```bash
   sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_stage_a_matched_budget.json" scripts/pace_ice/hanabi_h100.sbatch
   ```
5. **Aggregate multi-seed learning curves & matched-budget tables:**
   ```bash
   uv run --frozen --extra mappo python -m ia_mappo.mappo.hanabi_runner aggregate --input "$RUN_DIR"
   ```
6. **Evaluate a saved checkpoint at high episode count (`eval_envs=512`):**
   ```bash
   uv run --frozen --extra mappo python -m ia_mappo.mappo.hanabi_runner eval-checkpoint \
     --checkpoint "$RUN_DIR/ckpt_arm6_oc_mappo_s0.bin" \
     --config configs/mappo/hanabi_stage_a_matched_budget.json \
     --run-id arm6_oc_mappo --seed 0 --eval-envs 512 --eval-steps 128
   ```
7. **Stage B (100M steps) and Multi-Player (3p/4p) configs:**
   - [`configs/mappo/hanabi_stage_b_100m.json`](../configs/mappo/hanabi_stage_b_100m.json)
   - [`configs/mappo/hanabi_multiplayer_3p4p.json`](../configs/mappo/hanabi_multiplayer_3p4p.json)
