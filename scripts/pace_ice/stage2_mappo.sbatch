#!/bin/bash
# Stage 2 online JaxMARL MAPPO benchmark: split_peak_g1 vs fixed-epoch and KL-stopping.
# One seed per array task (runs all scenarios in PRESET across all 5 methods) on CPU.
#
# Submit from repository root on PACE ICE after `uv sync --frozen --extra mappo`:
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/pr43_stage2_mpe_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --array=0-9 --time=01:00:00 --output="$RUN_DIR/logs/%A_%a.out" \
#     --export=ALL,RUN_DIR="$RUN_DIR",PRESET=mpe scripts/pace_ice/stage2_mappo.sbatch
#SBATCH --job-name=mappo-split-stop
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail

: "${RUN_DIR:?set RUN_DIR via --export}"
PRESET="${PRESET:-mpe}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-4}"
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
CODE_VERSION="$(cat CODE_VERSION 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "host=$(hostname) job=${SLURM_JOB_ID:-na} task=$SEED preset=$PRESET code=$CODE_VERSION start=$(date -Is)"
.venv/bin/python -c "import jax; print('jax_devices=', jax.devices())"
.venv/bin/python -m ia_mappo.mappo.stage2_benchmark run \
  --output "$RUN_DIR" --seed "$SEED" --preset "$PRESET" --code-version "$CODE_VERSION"
echo "done=$(date -Is)"
