# PR #5.1 Neural OC-MAPPO Report

- Checkpoints logged (including epoch 0): **432**

## 1. Architecture, Gradient Covariance & Optimism Scaling

| Run ID | Arch | Width | Shared | Params | Envs | Epochs | LR | Final Optimism (GAE) | Final Optimism (MC) | Grad Noise Trace | Cross-Agent Cov Ratio | Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smax_2s3z_nom_g1_pred` | `gru` | 128 | 1 | 133002 | 32 | 8 | 0.002 | +0.10641 | +0.10635 | 8.3586e-01 | +0.000 | 7812.9 |
| `smax_2s3z_stress_g1_pred` | `gru` | 128 | 1 | 133002 | 32 | 8 | 0.006 | +0.33326 | +0.33136 | 1.4946e+00 | -0.006 | 7494.9 |

## 2. Optimism Correction Comparison (Epochs > 0)

| Estimator | vs Emp GAE (Bias / RMSE / r) | vs Emp MC (Bias / RMSE / r) | vs LOGO Ref (Bias / RMSE / r) |
|---|---|---|---|
| `opt_sgd_heuristic` | -0.15728 / 0.22518 / +0.950 | -0.15662 / 0.22401 / +0.948 | -0.01636 / 0.02117 / +0.958 |
| `opt_adam_precond` | +0.20595 / 0.40536 / +0.950 | +0.20692 / 0.40662 / +0.949 | +nan / nan / +nan |
| `opt_adam_influence` | -0.14032 / 0.20475 / +0.690 | -0.13966 / 0.20357 / +0.690 | -0.01503 / 0.01985 / +0.668 |

## 3. Unbiased Candidate-Selection Headroom (`Stream C1` Oracle -> `Stream C2` Eval)

### `smax_2s3z_nom_g1_pred` (n=24, final suboptimal C1=91.7%, earlier > final C2=79.2%, oracle headroom C2=+0.02078)

| Selector | Mean ΔJ (C2) | Gain vs Final (C2) | Regret vs Oracle (C2) | Headroom Recovery |
|---|---:|---:|---:|---:|
| `final_epoch` | -0.00254 | +0.00000 | +0.02078 | +0.0% |
| `uncorrected_g1` | -0.00254 | +0.00000 | +0.02078 | +0.0% |
| `heldout_gae_g1` | +0.00047 | +0.00300 | +0.01777 | +14.5% |
| `heldout_mc_g1` | -0.00083 | +0.00171 | +0.01907 | +8.2% |
| `oc_sgd_heuristic` | -0.00254 | +0.00000 | +0.02078 | +0.0% |
| `oc_adam_precond` | +0.00595 | +0.00849 | +0.01229 | +40.8% |
| `oc_adam_influence` | -0.00254 | +0.00000 | +0.02078 | +0.0% |

### `smax_2s3z_stress_g1_pred` (n=24, final suboptimal C1=87.5%, earlier > final C2=62.5%, oracle headroom C2=+0.00558)

| Selector | Mean ΔJ (C2) | Gain vs Final (C2) | Regret vs Oracle (C2) | Headroom Recovery |
|---|---:|---:|---:|---:|
| `final_epoch` | +0.00446 | +0.00000 | +0.00558 | +0.0% |
| `uncorrected_g1` | +0.00549 | +0.00103 | +0.00456 | +18.4% |
| `heldout_gae_g1` | -0.00007 | -0.00453 | +0.01011 | -81.1% |
| `heldout_mc_g1` | +0.00167 | -0.00279 | +0.00838 | -50.0% |
| `oc_sgd_heuristic` | +0.00549 | +0.00103 | +0.00456 | +18.4% |
| `oc_adam_precond` | +0.00358 | -0.00088 | +0.00647 | -15.8% |
| `oc_adam_influence` | +0.00549 | +0.00103 | +0.00456 | +18.4% |

