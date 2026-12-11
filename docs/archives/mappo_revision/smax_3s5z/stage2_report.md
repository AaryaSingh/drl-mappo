# Stage 2 Online JaxMARL MAPPO Benchmark: Split-Batch Peak-Rollback (`split_peak_g1`)

- Seed directories pooled: **3**; paired bootstrap resamples: **2000**.
- All 5 methods run at **identical `TOTAL_TIMESTEPS`** and matched linear LR annealing.

## Scenario: `smax_3s5z_nom_e32` (`n_seeds = 3`)

| Method | Eval Return (mean ± std) | Eval Win | Train AUC | Final 10% | Chosen Epoch | `e=0` Skip | Mean KL | `dEval` vs `fixed_e4` [95% CI] | `dEval` vs `hybrid_v25` [95% CI] | `dEval` vs `kl_003` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `fixed_e4` | 1.837 ± 0.036 | 85.2% | 1.151 | 1.850 | 4.00 | 0.0% | 0.0044 | +0.000 [+0.000, +0.000] | +0.461 [+0.290, +0.604] | +0.665 [+0.505, +0.809] |
| `kl_003` | 1.172 ± 0.188 | 31.0% | 0.765 | 1.109 | 7.70 | 0.0% | 0.0208 | -0.665 [-0.809, -0.505] | -0.204 [-0.321, -0.077] | +0.000 [+0.000, +0.000] |
| `hybrid_v25` | 1.376 ± 0.186 | 47.7% | 0.933 | 1.391 | 4.09 | 0.0% | 0.0090 | -0.461 [-0.604, -0.290] | +0.000 [+0.000, +0.000] | +0.204 [+0.077, +0.321] |
| `hybrid_v125` | 1.516 ± 0.118 | 58.6% | 0.955 | 1.500 | 4.10 | 0.0% | 0.0078 | -0.320 [-0.484, -0.208] | +0.140 [-0.195, +0.396] | +0.345 [+0.021, +0.540] |
| `hybrid_refit` | 1.390 ± 0.127 | 48.2% | 0.918 | 1.307 | 4.06 | 0.0% | 0.0080 | -0.447 [-0.555, -0.338] | +0.014 [-0.158, +0.266] | +0.218 [+0.058, +0.343] |

