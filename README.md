# Extending MAPPO: surrogate accuracy, optimization optimism, and adaptive rollout reuse

Research code for a controlled investigation of extensions to Multi-Agent Proximal Policy Optimization (MAPPO), from exact cooperative games to recurrent neural policies in JaxMARL.

**Authors:** Raymond Zeng, Aarya Singh, James Chen

**Status:** completed experimental investigation / negative results. The proposed corrections improve some diagnostic estimands, but the tested active optimizers do not outperform appropriately tuned fixed-depth MAPPO in the final controlled benchmarks. This repository is a research implementation, not a replacement for standard MAPPO.

Start with the [final experimental report](docs/mappo_revision_results_report.md) and [archived results](docs/archives/mappo_revision/). The results snapshot is [`85b3c66`](https://github.com/AaryaSingh/drl-mappo/tree/85b3c664d2ebaafa8105e760fef1a78899910278); the final training-code revision is `d11a284`.

## Research overview

1. **Interaction-aware surrogates:** exact one-step cooperative games, joint importance-ratio expansion, covariance-aware shrinkage, and temporal corrections in finite-horizon MDPs.
2. **Optimization optimism:** independent rollout diagnostics, gradient covariance, SGD and frozen-Adam trace estimators, and active optimism-corrected epoch selection (OC-MAPPO).
3. **Adaptive rollout reuse:** KL stopping, held-out first-order gain, environment-level split-batch selection, and full-rollout refitting. Evaluate against tuned fixed depths, smaller learning rates, validation placebos, and randomized depth.

The first-stage expanded test RMSE falls from 0.0358 (additive) to 0.0231 (pairwise) and 0.0225 (covariance-aware shrinkage). This does not establish improved neural return prediction. The final neural experiments investigate why the transfer fails.

### Selected final results

SMAX `2s3z`, ten fresh paired training seeds (10–19), 256 complete evaluation episodes per seed, 524,288 training environment steps per arm. Values are win rate (%), mean ± sample standard deviation across training seeds. Nominal: LR 0.002, clip 0.2; stress: LR 0.006, clip 0.3. The half-LR arm halves the LR within each regime. All arms use four critic epochs.

| Method | Nominal | Stress | Executed actor epochs/update |
|---|---:|---:|---:|
| Fixed 2 epochs | 94.02 ± 4.03 | 94.45 ± 4.19 | 2 |
| Fixed 4 epochs, half LR | 95.16 ± 2.80 | 92.70 ± 5.81 | 4 |
| Fixed 4 epochs | 95.12 ± 2.87 | 66.41 ± 11.75 | 4 |
| Fixed 1 epoch | 68.09 ± 11.04 | 76.25 ± 8.17 | 1 |
| Split 25% + refit | 84.84 ± 7.98 | 89.88 ± 4.02 | 16 |
| Split 25%, no refit | 79.34 ± 10.25 | 77.50 ± 9.01 | 8 |
| KL-gated uniform random depth | 75.62 ± 6.45 | 74.30 ± 5.99 | 8 |
| KL stopping | 61.88 ± 11.17 | 71.88 ± 11.80 | 8 |

Refit minus fixed-2 win-rate differences are −9.18 percentage points (95% paired Student's t CI [−15.75, −2.61], Holm p=0.0231) in nominal training and −4.57 pp ([−7.52, −1.62], Holm p=0.0202) under stress, as reported in the final analysis. Fixed-2 takes about 75 seconds versus 186 seconds for refit in the confirmatory runs; hardware-specific wall times are not portable performance guarantees. The five-setting development sweep also shows that four epochs can be preferable at the lowest LR.

Hanabi, two players, 9,994,240 steps per arm, three paired seeds in the active Adam-OC suite:

| Method | Complete-game score (mean ± s.d.) | Accepted epochs | Epoch-0 skip rate |
|---|---:|---:|---:|
| Fixed 4 epochs | 4.770 ± 0.207 | 4.00 | 0% |
| KL selection (0.012) | 4.673 ± 0.150 | 5.61 | 0% |
| Fixed 8 epochs | 4.512 ± 0.302 | 8.00 | 0% |
| SGD-trace OC | 4.480 ± 0.248 | 8.00 | 0% |
| Fixed 2 epochs | 3.714 ± 0.084 | 2.00 | 0% |
| Adam-OC, alpha=1 | 3.324 ± 0.065 | 0.39 | 88.1% |
| Adam-OC, alpha=2 | 0.746 ± 0.042 | 0.09 | 93.8% |
| Constant penalty (0.004/epoch) | 0.639 ± 0.068 | 0.03 | 97.5% |

In the earlier Hanabi matched-budget suite, eight-epoch MAPPO, KL selection and SGD-OC had identical final actor parameters and identical scores on paired reevaluation. Adam-OC does intervene, but the tested penalties frequently suppress actor learning. The four-stream SMAX predictive audit (432 candidate checkpoints) finds weak incremental ranking signal from held-out gain. The validation-placebo comparisons and harder `3s5z` map further constrain claims of adaptive improvement. These findings concern the tested estimators, tasks and hyperparameters, not all possible adaptive optimizers.

## Installation

### Requirements

- Git and [uv](https://docs.astral.sh/uv/).
- Python 3.10+ for exact-game/CPU analysis; **Python 3.11+ for neural MAPPO**. Python 3.12 is a convenient choice for the neural experiments.
- Linux with a compatible NVIDIA driver for the optional CUDA 12 JAX backend. CPU runs do not require CUDA. Cluster examples below assume Slurm and PACE ICE access.
- No external datasets or pretrained models are required for the documented training experiments.

Dependencies are declared in [pyproject.toml](pyproject.toml) and resolved in [uv.lock](uv.lock).

| Dependency group | Packages |
|---|---|
| Core | NumPy >=1.26,<3; Matplotlib >=3.8,<4 |
| `mappo` extra (Python >=3.11) | JAX >=0.4.25, JaxMARL >=0.2.0, Flax >=0.8.2, Optax >=0.2.2, Chex >=0.1.86, Distrax >=0.1.5 |
| `cuda` extra (Linux, Python >=3.11) | `jax[cuda12]>=0.4.25` |
| Development | pytest >=8,<10 (default uv dev group) |

These are declared version ranges; use the lockfile for the actual resolved versions.

~~~bash
git clone https://github.com/AaryaSingh/drl-mappo.git
cd drl-mappo
uv python install 3.12

# Core only (exact games and analysis)
uv sync --frozen --python 3.12

# Neural experiments on CPU
uv sync --frozen --python 3.12 --extra mappo

# OR: neural experiments on Linux NVIDIA GPUs
uv sync --frozen --python 3.12 --extra mappo --extra cuda
~~~

Use only the install command appropriate to your workload. On an already synchronized environment use `uv run --no-sync` (or `.venv/bin/python`) to avoid unintentionally dropping optional extras during a new sync.

~~~bash
# Verify the environment
uv run --no-sync python --version
uv run --no-sync python -c "import jax, jaxmarl, flax, optax; print(jax.devices())"

# GPU only: run inside a GPU allocation; do not run on a login node
nvidia-smi
uv run --no-sync python -c "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices())"

# Local regression tests (after installing mappo, including on CPU)
JAX_PLATFORMS=cpu uv run --no-sync pytest -q
~~~

The final experiment report records 97 passing local tests at the final code revision; this is historical, not a live CI status. If JAX is missing, check that Python is at least 3.11 and the `mappo` extra is installed. For GPU failures check the allocated device, driver, and Linux CUDA extra before launching full jobs. CPU training is suitable for smoke tests; use GPUs for the full neural suites.

## Quick start

All commands assume the repository root and an environment installed above. Use fresh output directories for distinct experiments.

~~~bash
# Exact-game smoke test (core dependencies only)
uv run --no-sync python -m ia_mappo.sweep --output results/smoke --agents 2 4 --topologies chain --couplings 0 1 --kl 0.02 0.1 --trials 4 --samples 512 --repeats 3

# Neural MAPPO smoke test (mappo extra)
JAX_PLATFORMS=cpu uv run --no-sync python -m ia_mappo.mappo.stage2_benchmark run --output results/neural_smoke --seed 0 --preset smoke_zst
JAX_PLATFORMS=cpu uv run --no-sync python -m ia_mappo.mappo.stage2_benchmark aggregate --input results/neural_smoke

# Optional Hanabi smoke test
JAX_PLATFORMS=cpu uv run --no-sync python -m ia_mappo.mappo.hanabi_runner train --config configs/mappo/hanabi_smoke.json --output-dir results/hanabi_smoke
~~~

Inspect command options via `--help` on the module or subcommand. Smoke tests exercise the implementation; they do not reproduce the research performance numbers.

## Reproducing the final neural experiments

### 1. SMAX: fixed-depth development, causal controls and confirmation

The stage-2 runner executes all methods/scenarios of a preset for one seed. The aggregator pools the resulting seed directories. Presets and method overrides live in [stage2_benchmark.py](src/ia_mappo/mappo/stage2_benchmark.py). Use the stated seed sets; do not pool development and confirmatory seeds.

| Preset | Seed IDs | Purpose |
|---|---|---|
| `smax_fixed_dev` | 0–2 | Five LR/clip settings; fixed 1/2/4/8 epochs and adaptive methods |
| `smax_causal` | 0–4 | Eleven arms: random depth, KL gate, fraction/refit and epoch-zero controls |
| `smax_confirmatory` | 10–19 | Frozen eight-arm nominal/stress comparison |
| `smax_3s5z` | 0–2 | Harder SMAX map |
| `mpe_zst`, `smax_zst`, `hanabi_zst` | 0–9 | Earlier short-run split/refit experiments |
| `hanabi_100m_nom`, `hanabi_100m_stress` | 0–2, 0–1 respectively | Earlier long Hanabi runs |

Example local/allocated-GPU run (one seed; remove any forced CPU setting for GPU use):

~~~bash
uv run --no-sync python -m ia_mappo.mappo.stage2_benchmark run --output results/smax_confirmatory --seed 10 --preset smax_confirmatory --code-version "$(git rev-parse HEAD)"
~~~

Repeat for all seeds in the preset. After completion:

~~~bash
uv run --no-sync python -m ia_mappo.mappo.stage2_benchmark aggregate --input results/smax_confirmatory --bootstrap 5000 --seed 0
~~~

Use separate output roots and substitute preset/seed ranges for other suites. The aggregate produces a report and CSV with seed-level summary statistics, paired contrasts and compute measures; consult the archived consolidated report for the final Holm-adjusted confirmatory contrasts. The historical short-run and 100M experiments predate the strict evaluator; reruns under the current implementation may differ.

### 2. Hanabi: baselines, matched budget, and active Adam-OC

| Configuration (in `configs/mappo/`) | Purpose |
|---|---|
| `hanabi_stage_a_baselines.json` | 10M architecture study, MAPPO/IPPO/original-style comparator |
| `hanabi_stage_a_matched_budget.json` | 10M six-arm comparison |
| `hanabi_stage_a_oc_adam.json` | 10M eight-arm active Adam-OC and constant penalty study |
| `hanabi_smoke.json` | Small functional test |

~~~bash
CONFIG=configs/mappo/hanabi_stage_a_oc_adam.json
RUN_DIR=results/hanabi_oc_adam
uv run --no-sync python -m ia_mappo.mappo.hanabi_runner train --config "$CONFIG" --output-dir "$RUN_DIR" --seed-override 0
# Repeat with --seed-override 1 and 2, or omit it to run the config's seeds.
uv run --no-sync python -m ia_mappo.mappo.hanabi_runner aggregate --input "$RUN_DIR"
~~~

To resume supported Hanabi training, pass `--resume` with the original configuration and output directory. Do not mix runs with different effective configs.

To audit previously saved baseline/matched-budget checkpoints with paired complete-game evaluation, use the corresponding config:

~~~bash
# Set CKPT_DIR to an existing directory containing the saved checkpoints.
uv run --no-sync python -m ia_mappo.mappo.hanabi_runner reeval-dir --ckpt-dir "$CKPT_DIR" --config configs/mappo/hanabi_stage_a_matched_budget.json --eval-envs 512 --eval-steps 128
~~~

The command writes `reeval_paired_summary.json` in the checkpoint directory, including actor-parameter comparisons. Archived reevaluation JSON files are available; the original binary checkpoints are not bundled.

### 3. Validation-cost placebo

The committed nominal config `pr43_smax_validation_cost.json` is intentionally a **25,600-step CPU pilot**, not the full nominal study. The committed stress config uses 512,000 interactions, five paired seeds, width 128, and 256 complete-episode evaluations.

~~~bash
# Small CPU pilot
JAX_PLATFORMS=cpu uv run --no-sync python -m ia_mappo.mappo --config configs/mappo/pr43_smax_validation_cost.json --output results/valcost_smoke

# Full stress experiment (GPU recommended)
uv run --no-sync python -m ia_mappo.mappo --config configs/mappo/pr43_smax_stress_validation_cost.json --output results/valcost_stress
uv run --no-sync python -m ia_mappo.mappo.pr43_analysis --input results/valcost_stress --output results/valcost_stress/analysis
~~~

The full nominal configuration used for the archived 512k results is not preserved as a separate committed file. To reconstruct a comparable nominal run, copy the full stress configuration and set LR=0.002 and CLIP_EPS=0.2 for each arm, base seed 8430 and pairing group 430 (following the nominal pilot identifiers), and use a new output directory. This is a reconstruction, not a verified copy of the cluster's effective config. The archived nominal seed-level results are available directly under `docs/archives/mappo_revision/analysis/`.

The standard arm uses 16 training environments and 250 updates; the two validation arms use 16 training + 4 validation environments and 200 updates, matching 512,000 training-plus-selector interactions. Diagnostic/evaluation interaction budgets are separate. Selection here is ungated (effectively unbounded KL limit); do not confuse it with the KL-gated split/refit suite.

### 4. Held-out gain predictive utility

~~~bash
uv run --no-sync python -m ia_mappo.mappo.neural_oc_runner --config configs/mappo/smax_heldout_predictive.json --output-dir results/smax_pred
~~~

The runner logs candidate checkpoints and automatically performs the analysis. The protocol separates actor training, held-out scoring, empirical oracle selection (C1) and independent oracle assessment (C2). See [archived predictive report](docs/archives/mappo_revision/smax_pred/neural_oc_report.md). The reported oracle is an empirical selection benchmark, not a population optimum.

## PACE ICE / Slurm

Install dependencies **before** submitting GPU jobs. From the repository root:

~~~bash
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$HOME/scratch/.cache/uv"
uv sync --frozen --python 3.12 --extra mappo --extra cuda
~~~

The generic launcher [gpu_runner.sbatch](scripts/pace_ice/gpu_runner.sbatch) uses one NVIDIA GPU across `coc-gpu,ice-gpu` and checks that JAX sees a GPU. It assumes a prepared `.venv`. Account, QOS, partitions, GPU constraints, memory and time limits are site-specific; override them for your allocation. Set `REPO_DIR` if submitting outside the repo root. Do not submit compute jobs on a login node.

~~~bash
# Confirmatory SMAX: ten independent seed jobs
RUN_DIR="$HOME/scratch/drl-mappo-runs/smax_confirmatory_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR/logs"
sbatch --array=10-19 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,MODE=stage2,PRESET=smax_confirmatory,RUN_DIR="$RUN_DIR" scripts/pace_ice/gpu_runner.sbatch

# Once all jobs finish:
uv run --no-sync python -m ia_mappo.mappo.stage2_benchmark aggregate --input "$RUN_DIR" --bootstrap 5000 --seed 0
~~~

For the fixed-depth development, causal, and harder-map studies, change `PRESET` and `--array` to the seed ranges above and create separate run directories.

~~~bash
# Active Hanabi Adam-OC
RUN_DIR="$HOME/scratch/drl-mappo-runs/hanabi_oc_adam_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR/logs"
sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,MODE=hanabi,CONFIG=configs/mappo/hanabi_stage_a_oc_adam.json,RUN_DIR="$RUN_DIR" scripts/pace_ice/gpu_runner.sbatch

# Once all jobs finish:
uv run --no-sync python -m ia_mappo.mappo.hanabi_runner aggregate --input "$RUN_DIR"

# Full stress validation placebo (one job runs all configured seeds)
RUN_DIR="$HOME/scratch/drl-mappo-runs/valcost_stress_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR/logs"
sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,MODE=pr43,CONFIG=configs/mappo/pr43_smax_stress_validation_cost.json,RUN_DIR="$RUN_DIR" scripts/pace_ice/gpu_runner.sbatch

# Predictive diagnostic suite (one job runs all configured seeds)
RUN_DIR="$HOME/scratch/drl-mappo-runs/smax_pred_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR/logs"
sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,MODE=neural_oc,CONFIG=configs/mappo/smax_heldout_predictive.json,RUN_DIR="$RUN_DIR" scripts/pace_ice/gpu_runner.sbatch
~~~

For H100-specific Hanabi training with resume support, use [hanabi_h100.sbatch](scripts/pace_ice/hanabi_h100.sbatch) (takes `CONFIG` and `RUN_DIR`); resubmit with the same run directory to resume. For historical long Hanabi presets use [stage2_mappo_gpu.sbatch](scripts/pace_ice/stage2_mappo_gpu.sbatch). Check job status and logs with:

~~~bash
squeue -u "$USER"
# Replace JOB_ID with the job ID returned by sbatch.
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
ls -lh "$RUN_DIR/logs"
~~~

Aggregate only after checking completion and exit codes for every expected seed. Save the effective configuration, code revision and logs with the run.

## Earlier research phases (CPU)

### Phase 0: exact cooperative games

Binary-action one-step games with additive, pairwise and three-way rewards; matched old-to-new team KL, random and gradient-aligned proposals (not trained PPO policies). Compare additive, pairwise and full joint ratios against exact expected gain.

~~~bash
uv run --no-sync python -m ia_mappo.sweep --output results/phase0
uv run --no-sync python -m ia_mappo.phase05 --output results/phase05
uv run --no-sync python -m ia_mappo.analysis --input results/phase0 --phase05 results/phase05 --output results/phase0/analysis
~~~

Outputs include config/seed, candidate/batch trials, grouped RMSE, bias, false accepts and uncertainty. See [analysis guide](docs/phase0_analysis.md).

### Phase 0.5 / PR #3: shrinkage and scaling

~~~bash
uv run --no-sync python -m ia_mappo.phase05 --config configs/phase05/pilot.json
uv run --no-sync python -m ia_mappo.phase05 --config configs/phase05/additive_covariance.json
uv run --no-sync python -m ia_mappo.phase05 --config configs/phase05/sample_scaling.json
uv run --no-sync python -m ia_mappo.phase05 --config configs/phase05/higher_order.json
uv run --no-sync python -m ia_mappo.phase05 --config configs/phase05/team_scaling.json

uv run --no-sync python -m ia_mappo.analysis \
  --input results/phase0 \
  --pr3-suites pilot=results/pr3_pilot additive_covariance=results/pr3_additive_cov sample_scaling=results/pr3_sample_scaling higher_order=results/pr3_higher_order team_scaling=results/pr3_team_scaling \
  --output results/pr3_analysis --bootstrap 2000 --seed 0
~~~

See [protocol](docs/phase05_protocol.md) for covariance-aware positive-part shrinkage, cross-fitting and group-level splits.

### PR #4.2: temporal correction

For small joint policy changes at fixed horizon, the second-order expansion includes same-time interactions and a cross-time term T2. These experiments use candidates independent of the sampling batch.

~~~bash
uv run --no-sync python -m ia_mappo.multistep_temporal exact --output results/pr42_temporal_exact
uv run --no-sync python -m ia_mappo.multistep_temporal run --output results/pr42_temporal --seed 0
uv run --no-sync python -m ia_mappo.multistep_temporal aggregate --input results/pr42_temporal
~~~

Repeat the finite-sample command for the intended seed set (the reported temporal study uses 32 seeds); [temporal_t2.sbatch](scripts/pace_ice/temporal_t2.sbatch) supports cluster execution.

## Reproducibility and evidence

- **Pin revisions:** use `git checkout 85b3c664d2ebaafa8105e760fef1a78899910278` in a separate clone to inspect the final results snapshot, or use the recorded code revision for an individual study. Record `git rev-parse HEAD`, lockfile, Python/JAX versions, device type, actual steps, run configs and seeds. Do not edit the lockfile while reproducing an experiment.
- **Preserve pairing:** use the same configured training seed IDs and paired evaluation keys across arms. Training seeds, not evaluation episodes/checkpoints, are the independent units for algorithm comparisons. The corrected evaluator extends unfinished episodes or fails on incomplete required evaluations; never silently drop unfinished environments.
- **Budget accounting:** environment steps count training/selector interactions where specified; diagnostics and evaluation are additional. Accepted epochs are not executed epochs (fixed JAX scans may execute all candidates). Report executed work and wall time as well as interaction count.
- **Inference:** final SMAX confirmation uses paired seed differences, Student's t intervals and Holm-adjusted p-values in the consolidated report. Historical bootstrap intervals and small-n results are exploratory. A confidence interval crossing zero does not prove equivalence. Do not mix the old Hanabi RNG-dependent results with paired reevaluation, or substitute corrected 10M scores for historical 100M scores.
- **Artifacts:** `results/` is gitignored. Training runs produce local histories, effective configurations, seed summaries, diagnostics and checkpoints (depending on runner); aggregate CSV/JSON/Markdown and selected historical tables are committed. Large raw trajectories and binary checkpoints are not included. Some historical launch settings and seed-level logs are missing; exact numerical replay is not guaranteed, particularly across GPU hardware/JAX versions. Use archived summaries to inspect the reported outcomes without retraining. The nominal placebo reconstruction above is explicitly not bit-for-bit reproducibility.
- **Scope:** the tested adaptive schemes failed to beat the tuned fixed-depth baselines in the final comparisons; no claim of state-of-the-art performance, universal failure of adaptive PPO, or a converged reproduction of the original MAPPO paper is made.

## Repository layout

| Path | Contents |
|---|---|
| `src/ia_mappo/` | Exact-game diagnostics, shrinkage, multistep experiments, analysis |
| `src/ia_mappo/mappo/` | Neural baseline, adaptive stopping, evaluators, optimism diagnostics, runners and statistics |
| `configs/` | Experiment specifications |
| `scripts/pace_ice/` | Slurm launchers |
| `tests/` | Local regression and mathematical checks |
| `docs/` | Research protocols, reports, archived results |
| `results/` | Generated outputs (not tracked) |

### Reports and archived evidence

- [Final experimental controls and Adam-aware optimization](docs/mappo_revision_results_report.md)
- [Confirmatory SMAX results](docs/archives/mappo_revision/smax_confirmatory/stage2_report.md) · [CSV](docs/archives/mappo_revision/smax_confirmatory/stage2_summary.csv)
- [Fixed-depth development sweep](docs/archives/mappo_revision/smax_fixed_dev/stage2_report.md)
- [Causal factorial](docs/archives/mappo_revision/smax_causal/stage2_report.md) · [harder SMAX](docs/archives/mappo_revision/smax_3s5z/stage2_report.md)
- [Nominal placebo](docs/archives/mappo_revision/analysis/report.md) · [stress placebo](docs/archives/mappo_revision/pr43_smax_stress_valcost/report.md)
- [Active Adam-OC](docs/archives/mappo_revision/hanabi_oc_adam/hanabi_report.md) · [calibration](docs/archives/mappo_revision/hanabi_oc_adam/hanabi_calibration.json)
- [Hanabi paired reevaluation](docs/archives/mappo_revision/hanabi_reeval/) · [predictive audit](docs/archives/mappo_revision/smax_pred/neural_oc_report.md)
- [Earlier interaction transfer study](docs/pr41_transfer_failure_analysis.md) · [split-batch experiments](docs/pr43_split_batch_stopping.md) · [Hanabi experiment audit](docs/hanabi_audit_and_experiments.md)
- [Original research protocol](docs/research.md) · [earlier consolidated results](docs/holistic_results_report.md)

## References

- Yu et al., [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955), NeurIPS 2022.
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017.
- Rutherford et al., [JaxMARL: Multi-Agent RL Environments and Algorithms in JAX](https://github.com/FLAIROx/JaxMARL), 2024.

See the research reports for detailed derivations, evaluation protocols, and limitations.
