#!/bin/bash
# Stage 2c GPU JaxMARL MAPPO benchmark (e.g. 100M-step 2-player Hanabi).
# One seed per array task on coc-gpu (L40S / A100 / A40).
#
# Submit from repository root on PACE ICE:
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/pr43_hanabi_100m_nom_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" \
#     --export=ALL,RUN_DIR="$RUN_DIR",PRESET=hanabi_100m_nom scripts/pace_ice/stage2_mappo_gpu.sbatch
#SBATCH --job-name=hanabi-100m
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia-gpu
#SBATCH --mem=24G
#SBATCH --time=08:00:00
set -euo pipefail

: "${RUN_DIR:?set RUN_DIR via --export}"
PRESET="${PRESET:-hanabi_100m_nom}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
CODE_VERSION="$(cat CODE_VERSION 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "host=$(hostname) job=${SLURM_JOB_ID:-na} task=$SEED preset=$PRESET code=$CODE_VERSION start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python -c "import jax; devs = jax.devices(); print('jax_devices=', devs); assert any(d.platform == 'gpu' for d in devs), f'Expected GPU JAX, got {devs}'"
.venv/bin/python -m ia_mappo.mappo.stage2_benchmark run \
  --output "$RUN_DIR" --seed "$SEED" --preset "$PRESET" --code-version "$CODE_VERSION"
echo "done=$(date -Is)"
