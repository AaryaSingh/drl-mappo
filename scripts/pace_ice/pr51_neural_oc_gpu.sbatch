#!/bin/bash
# PR #5.1 Neural OC-MAPPO passive experiment runner on PACE ICE GPU nodes.
#
# Submit from repository root after `uv sync --frozen --extra mappo`:
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/pr51_stage_b_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/pr51_stage_b_mpe.json" scripts/pace_ice/pr51_neural_oc_gpu.sbatch
#SBATCH --job-name=pr51-neural-oc
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail

: "${RUN_DIR:?set RUN_DIR via --export}"
CONFIG="${CONFIG:-configs/mappo/pr51_stage_b_mpe.json}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-${SLURM_JOB_ID:-0}"
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
echo "host=$(hostname) job=${SLURM_JOB_ID:-na} config=$CONFIG start=$(date -Is)"
uv run --no-sync python -c 'import jax; devs = jax.devices(); print("jax devices:", devs); assert any(d.platform == "gpu" for d in devs), f"Expected GPU JAX device, got {devs}"'
uv run --no-sync python -m ia_mappo.mappo.neural_oc_runner \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR"
echo "done=$(date -Is)"
