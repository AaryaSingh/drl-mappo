# Hanabi Neural MAPPO vs. OC-MAPPO Report

Primary endpoint: complete-game evaluation score (Student's t 95% CI across independent training seeds).

| Run ID | Seeds | Mode | Critic | Width | N | Env Steps | Eval Score (mean ± std) [95% t-CI] | AUC | Mean Sel Ep | Steps/s | Diag (s) |
|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `stage_a_jaxmarl_mappo_w128` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 4.698 ± 0.169 [4.278, 5.118] | 4.049 | 4.00 | 70702.7 | 106.66 |
| `stage_a_original_mappo_w128` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 4.788 ± 0.413 [3.761, 5.815] | 3.954 | 15.00 | 67936.4 | 135.71 |
| `stage_a_ippo_w128` | 3 | `standard` | `decentralized` | 128 | 2 | 9994240 | 4.771 ± 0.178 [4.328, 5.213] | 3.955 | 4.00 | 71032.8 | 94.47 |
| `stage_a_jaxmarl_mappo_w256` | 3 | `standard` | `centralized` | 256 | 2 | 9994240 | 5.566 ± 1.238 [2.490, 8.643] | 4.150 | 4.00 | 63945.6 | 147.63 |
| `stage_a_jaxmarl_mappo_w512` | 3 | `standard` | `centralized` | 512 | 2 | 9994240 | 5.094 ± 0.144 [4.736, 5.451] | 4.142 | 4.00 | 51341.1 | 303.37 |

## Paired Seed Contrasts (Student's t + Holm-adjusted p)

| Treatment − Control | N | Mean Diff | 95% t-CI | p (raw) | p (Holm) |
|---|---:|---:|---:|---:|---:|
| `stage_a_original_mappo_w128` − `stage_a_jaxmarl_mappo_w128` | 3 | +0.090 | [-1.280, +1.460] | 0.8043 | 1.0000 |
| `stage_a_ippo_w128` − `stage_a_jaxmarl_mappo_w128` | 3 | +0.073 | [-0.725, +0.871] | 0.7321 | 1.0000 |
| `stage_a_jaxmarl_mappo_w256` − `stage_a_jaxmarl_mappo_w128` | 3 | +0.868 | [-2.322, +4.059] | 0.3622 | 1.0000 |
| `stage_a_jaxmarl_mappo_w512` − `stage_a_jaxmarl_mappo_w128` | 3 | +0.396 | [-0.359, +1.151] | 0.1526 | 0.6106 |
