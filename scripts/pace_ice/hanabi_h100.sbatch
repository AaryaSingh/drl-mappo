#!/bin/bash
# Hanabi Neural MAPPO passive optimism, mixed-checkpoint & cross-play runner on PACE ICE H100.
#
# Submit from repository root after `uv sync --frozen --extra mappo`:
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/hanabi_dev_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_dev_baseline.json" scripts/pace_ice/hanabi_h100.sbatch
#SBATCH --job-name=hanabi-mappo-oc
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -euo pipefail

: "${RUN_DIR:?set RUN_DIR via --export}"
CONFIG="${CONFIG:-configs/mappo/hanabi_dev_baseline.json}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-${SLURM_JOB_ID:-0}"
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
echo "host=$(hostname) job=${SLURM_JOB_ID:-na} config=$CONFIG start=$(date -Is)"
uv run --frozen --extra mappo python -m ia_mappo.mappo.hanabi_runner \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR" \
  --resume
echo "done=$(date -Is)"
