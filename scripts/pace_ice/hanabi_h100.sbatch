#!/bin/bash
# Hanabi Neural MAPPO / IPPO / OC-MAPPO runner on PACE ICE H100 GPUs.
#
# Reproducible submission commands (from repo root after `uv sync --frozen --extra mappo --extra cuda`):
#
# 1. Single-seed smoke training:
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/hanabi_smoke_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_smoke.json" scripts/pace_ice/hanabi_h100.sbatch
#
# 2. Three-seed development training (parallel array across seeds 0..2):
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/hanabi_stage_a_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_stage_a_baselines.json" scripts/pace_ice/hanabi_h100.sbatch
#
# 3. Matched-budget 6-arm comparison (10M steps):
#   RUN_DIR=$HOME/scratch/drl-mappo-runs/hanabi_matched_10m_$(date +%Y%m%d_%H%M%S)
#   mkdir -p "$RUN_DIR/logs"
#   sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_stage_a_matched_budget.json" scripts/pace_ice/hanabi_h100.sbatch
#
# 4. Resume interrupted job (re-run with the exact same RUN_DIR):
#   sbatch --array=0-2 --output="$RUN_DIR/logs/%A_%a.out" --export=ALL,RUN_DIR="$RUN_DIR",CONFIG="configs/mappo/hanabi_stage_a_matched_budget.json" scripts/pace_ice/hanabi_h100.sbatch
#
# 5. Aggregate learning curves & matched-budget report after array completes:
#   uv run --frozen --extra mappo python -m ia_mappo.mappo.hanabi_runner aggregate --input "$RUN_DIR"
#
# 6. Evaluate a saved checkpoint at high episode count:
#   uv run --frozen --extra mappo python -m ia_mappo.mappo.hanabi_runner eval-checkpoint --checkpoint "$RUN_DIR/ckpt_<run_id>_s0.bin" --config "$CONFIG" --run-id <run_id> --seed 0 --eval-envs 512 --eval-steps 128
#
#SBATCH --job-name=hanabi-h100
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
CONFIG="${CONFIG:-configs/mappo/hanabi_stage_a_matched_budget.json}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-${SLURM_JOB_ID:-0}"
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
SEED_FLAG=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  SEED_FLAG=(--seed-override "${SLURM_ARRAY_TASK_ID}")
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-na} array=${SLURM_ARRAY_TASK_ID:-all} config=$CONFIG start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
uv run --no-sync python -c 'import jax; devs = jax.devices(); print("jax devices:", devs); assert any(d.platform == "gpu" for d in devs), f"Expected GPU JAX device, got {devs}"'
uv run --no-sync python -m ia_mappo.mappo.hanabi_runner train \
  --config "$CONFIG" \
  --output-dir "$RUN_DIR" \
  --resume \
  "${SEED_FLAG[@]}"
echo "done=$(date -Is)"
