#!/bin/bash
# PR #4.3 SMAX validation-cost experiment on PACE ICE H100.
# Submit after `uv sync --frozen --extra mappo --extra cuda`:
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/pr43_smax_validation_cost_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,RUN_DIR="$RUN_DIR" scripts/pace_ice/pr43_smax_validation_cost.sbatch
#
# Outputs are written to $RUN_DIR/raw and $RUN_DIR/analysis.
#SBATCH --job-name=pr43-smax-val
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -euo pipefail

: "${RUN_DIR:?set RUN_DIR via --export}"
CONFIG="${CONFIG:-configs/mappo/pr43_smax_validation_cost.json}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-${SLURM_JOB_ID:-0}"
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
echo "host=$(hostname) job=${SLURM_JOB_ID:-na} config=$CONFIG start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
uv run --no-sync python -c 'import jax; devs = jax.devices(); print("jax devices:", devs); assert any(d.platform == "gpu" for d in devs), f"Expected GPU JAX device, got {devs}"'
uv run --no-sync python -m ia_mappo.mappo --config "$CONFIG" --output "$RUN_DIR/raw"
uv run --no-sync python -m ia_mappo.mappo.pr43_analysis --input "$RUN_DIR/raw" --output "$RUN_DIR/analysis"
echo "done=$(date -Is)"
