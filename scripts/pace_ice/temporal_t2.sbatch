#!/bin/bash
# PR #4.2 exact-MDP sweeps, one seed per array task. MODULE selects the experiment:
#   ia_mappo.multistep_temporal (default, Experiment E: finite-sample test of the cross-time term T2)
#   ia_mappo.multistep_budget   (Experiment F: imperfect critics, same-batch candidates, destructive interference)
#
# Submit from the repository root on a PACE ICE login node after `uv sync --frozen` (base dependencies only):
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/pr42_temporal_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --array=0-31 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,RUN_DIR="$RUN_DIR" scripts/pace_ice/temporal_t2.sbatch
# Smoke test (one tiny task): add PRESET=smoke to --export and use --array=0. Experiment F: add MODULE=ia_mappo.multistep_budget.
# Aggregate when the array has finished:
#   .venv/bin/python -m <MODULE> aggregate --input "$RUN_DIR"
#SBATCH --job-name=exact-mdp-sweep
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
set -euo pipefail

: "${RUN_DIR:?set RUN_DIR via --export}"
PRESET="${PRESET:-full}"
MODULE="${MODULE:-ia_mappo.multistep_temporal}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-$SEED"
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
CODE_VERSION="$(cat CODE_VERSION 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "host=$(hostname) job=${SLURM_JOB_ID:-na} task=$SEED module=$MODULE preset=$PRESET code=$CODE_VERSION start=$(date -Is)"
.venv/bin/python -m "$MODULE" run \
  --output "$RUN_DIR" --seed "$SEED" --preset "$PRESET" --code-version "$CODE_VERSION"
echo "done=$(date -Is)"
