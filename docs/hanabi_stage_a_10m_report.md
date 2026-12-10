# Neural Hanabi Stage A (10M-Step H100) Results Report

- **Hardware:** `NVIDIA H100 80GB HBM3` (`ice-gpu`, `CudaDevice(id=0)`), jobs `7641331_[0-2]` & `7641332_[0-2]`, `0` errors (`ExitCode 0:0`).
- **Budget:** `9,994,240` environment steps (`305` updates @ `NUM_ENVS=256, NUM_STEPS=128`; `244` updates @ `256+64` envs for `heldout_g1`) across `3` seeds (`0, 1, 2`).
- **Active OC-MAPPO Decision Gate:** **Remain PASSIVE / Iterate OC Estimator** — at 10M steps, `arm1_standard_4ep` (`4.934 [4.844, 5.023]`, `5.6%` bomb rate) outperforms `arm2_standard_8ep` (`4.600`, `20.7%` bomb rate) and all tested active arms because `sgd_trace_heuristic` (`arm6_oc_mappo`) and `KL_LIMIT=0.03` (`arm4_kl_early_stop`) failed to trigger early stopping, while `arm5_heldout_g1` paid a `20%` sample-budget tax.

---

## 1. Stage A Baselines & Architecture Scaling (`results/hanabi_stage_a_baselines`)

| Run ID | Critic | Width | Params | Peak GPU (MiB) | Train Steps/s | Eval Score [95% CI] | AUC (Steps) | Bomb Rate | Steps to 5.0 | Final `opt_gae` | `grad_noise_trace` | `adam_precond_trace` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `stage_a_jaxmarl_mappo_w128` | `centralized` (`concat_obs`) | 128 | 202,389 | 2075.5 | 70,702.7 | `4.698 [4.506, 4.889]` | `4.049` | `8.7%` | `5.88M` | `+0.01928` | `1.069` | `866.6` |
| `stage_a_original_mappo_w128` (`15ep, mb=1, LR=7e-4`) | `centralized` (`agent_specific`) | 128 | 202,389 | 2537.4 | 67,936.4 | `4.788 [4.320, 5.256]` | `3.954` | `17.3%` | `7.47M` | `+0.06172` | `1.999` | `3032.5` |
| `stage_a_ippo_w128` | `decentralized` | 128 | 202,389 | 2537.4 | 71,032.8 | `4.771 [4.569, 4.972]` | `3.955` | `9.0%` | `7.22M` | `+0.01889` | `1.015` | `836.8` |
| `stage_a_jaxmarl_mappo_w256` | `centralized` | 256 | 634,133 | 2957.5 | 63,945.6 | **`5.566 [4.165, 6.968]`** | **`4.150`** | `10.2%` | **`5.57M`** | `+0.03236` | `1.137` | `1486.1` |
| `stage_a_jaxmarl_mappo_w512` | `centralized` | 512 | 2,185,749 | 6785.2 | 51,341.1 | `5.094 [4.931, 5.257]` | `4.142` | `14.1%` | `7.59M` | `+0.07125` | `1.451` | `3659.3` |

### Key Width & Baseline Findings
1. **Larger actors exhibit sharply higher finite-sample optimism:** Going from width `128 -> 256 -> 512` (`202k -> 2.19M` params) increases final-epoch empirical optimism `opt_gae` **`3.70x`** (`+0.01928 -> +0.03236 -> +0.07125`) while held-out `ho_gae` stays near `+0.0007..+0.0009`.
2. **Adam preconditioning explains width scaling where raw SGD gradient variance fails:** Unpreconditioned `grad_noise_trace` increases only **`1.36x`** (`1.069 -> 1.451`) across `w=128..512`, whereas **`adam_precond_trace` jumps `4.22x` (`866.6 -> 1486.1 -> 3659.3`)**, closely tracking the `3.70x` optimism explosion.
3. **2-player 10M baseline:** Width `256` (`5.566`) leads at 10M steps; `original_mappo_w128` (`15` epochs) matches `w128` final score (`4.788` vs `4.698`) at the cost of doubled bomb rate (`17.3%` vs `8.7%`) and `+3.2x` higher optimism (`+0.06172` vs `+0.01928`).

---

## 2. Matched-Budget 6-Arm Comparison (`results/hanabi_matched_10m`)

| Arm | Mode | Depth (`Mean Sel Ep`) | Eval Score [95% CI] | AUC (Steps) | Bomb Rate | Train Steps/s | Notes |
|---|---|---|---|---:|---:|---:|---|
| `arm1_standard_4ep` | `standard` | `4.00` | **`4.934 [4.844, 5.023]`** | **`3.937`** | **`5.6%`** | `69,280.0` | **Best 10M arm** (`steps_to_5 = 7.82M`) |
| `arm2_standard_8ep` | `standard` | `8.00` | `4.600 [4.385, 4.815]` | `3.856` | `20.7%` | `47,101.7` | 8 epochs overfits (`3.7x` bomb rate) |
| `arm3_tuned_fixed_2ep` | `standard` | `2.00` | `3.849 [3.835, 3.863]` | `3.223` | `3.9%` | `104,518.8` | 2 epochs underfits at 10M steps |
| `arm4_kl_early_stop` | `kl_early_stop` (`KL<=0.03`) | `8.00` | `4.518 [4.462, 4.574]` | `3.856` | `23.0%` | `44,648.2` | `fwd_kl <= 0.0184`, never triggered |
| `arm5_heldout_g1` | `heldout_g1` (`VAL_ENVS=64`) | `3.82` | `4.501 [3.960, 5.042]` | `3.587` | `9.1%` | `46,039.1` | Stopped early & cut bombs (`9.1%`), but `-20%` update tax |
| `arm6_oc_mappo` | `oc_mappo` (`sgd_trace_heuristic`) | `8.00` | `4.633 [4.323, 4.942]` | `3.856` | `21.6%` | `42,450.7` | Penalty too small (`4.9e-5` vs `0.078` optimism) |

### Why `arm6_oc_mappo` (`sgd_trace_heuristic`) Failed to Stop & Why `adam_precond_heuristic` Is Required
Across all `3` seeds in `arm2_standard_8ep` (`LR=5e-4, B=256`):
- `train_g1` climbs from `+0.01259` (`ep=1`) to `+0.07838` (`ep=8`), while Stream B `ho_gae` stays flat (`+0.00100 -> +0.00042`), leaving `+0.07796` empirical optimism at epoch 8 (and degrading final score `-0.334` while raising bombing `5.6% -> 20.7%`).
- `sgd_trace_heuristic` predicts `8 * 5e-4 * 3.080 / 256 = 0.000048`, **~1,600x smaller** than actual Adam optimism (`0.07796`), so `arm6` followed the exact same trajectory as `arm2` (`final_train_return = 4.43099`, `AUC = 3.85601`).
- In contrast, `adam_precond_trace = 2743.8` yields `5e-4 * 2743.8 / 256 = 0.00536` per epoch (`0.0429` at `ep=8`), matching the empirical diminishing returns slope of `train_g1` (`+0.014 -> +0.005` per epoch) without sacrificing 20% of rollouts like `arm5_heldout_g1`.

---

## 3. Next Experiment Prepared
Added [`configs/mappo/hanabi_stage_a_oc_adam.json`](../configs/mappo/hanabi_stage_a_oc_adam.json) to test calibrated `adam_precond_heuristic` (`OC_COEF = 1.0, 2.0`) and tighter `kl_early_stop` (`KL_LIMIT = 0.012`) against `standard_4ep` and `standard_8ep` before committing to 100M-step Stage B.
