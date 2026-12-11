#!/bin/bash
# Flexible single-GPU runner for checkpoint re-evaluation and priority research suites on PACE ICE.
# Uses coc-gpu/ice-gpu with nvidia-gpu constraint (avoids AMD MI210 nodes).
#SBATCH --job-name=mappo-gpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvidia-gpu
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail

: "${MODE:?set MODE via --export (reeval|pr43|neural_oc|hanabi|stage2)}"
: "${RUN_DIR:?set RUN_DIR via --export}"
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/scratch/.cache/uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER-${SLURM_JOB_ID:-0}"
export PYTHONUNBUFFERED=1

cd "$REPO_DIR"
mkdir -p "$RUN_DIR"
echo "host=$(hostname) job=${SLURM_JOB_ID:-na} array=${SLURM_ARRAY_TASK_ID:-na} mode=$MODE start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python -c "import jax; devs = jax.devices(); print('jax_devices=', devs); assert any(d.platform == 'gpu' for d in devs)"

case "$MODE" in
  reeval)
    BASE_DIR="${BASE_DIR:?}"
    MATCHED_DIR="${MATCHED_DIR:?}"
    .venv/bin/python -m ia_mappo.mappo.hanabi_runner reeval-dir \
      --ckpt-dir "$BASE_DIR" --config configs/mappo/hanabi_stage_a_baselines.json --eval-envs 512 --eval-steps 128
    .venv/bin/python -m ia_mappo.mappo.hanabi_runner reeval-dir \
      --ckpt-dir "$MATCHED_DIR" --config configs/mappo/hanabi_stage_a_matched_budget.json --eval-envs 512 --eval-steps 128
    cp "$BASE_DIR/reeval_paired_summary.json" "$RUN_DIR/reeval_stage_a_baselines.json"
    cp "$MATCHED_DIR/reeval_paired_summary.json" "$RUN_DIR/reeval_matched_10m.json"
    ;;
  pr43)
    CONFIG="${CONFIG:?}"
    .venv/bin/python -m ia_mappo.mappo --config "$CONFIG" --output "$RUN_DIR/raw"
    .venv/bin/python -m ia_mappo.mappo.pr43_analysis --input "$RUN_DIR/raw" --output "$RUN_DIR/analysis"
    ;;
  neural_oc)
    CONFIG="${CONFIG:?}"
    .venv/bin/python -m ia_mappo.mappo.neural_oc_runner --config "$CONFIG" --output "$RUN_DIR/raw" --analysis-output "$RUN_DIR/analysis"
    ;;
  hanabi)
    CONFIG="${CONFIG:?}"
    .venv/bin/python -m ia_mappo.mappo.hanabi_runner train --config "$CONFIG" --output-dir "$RUN_DIR" --seed-override "$SEED"
    ;;
  stage2)
    PRESET="${PRESET:?}"
    CODE_VERSION="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    .venv/bin/python -m ia_mappo.mappo.stage2_benchmark run --output "$RUN_DIR" --seed "$SEED" --preset "$PRESET" --code-version "$CODE_VERSION"
    ;;
  *)
    echo "Unknown MODE=$MODE" >&2
    exit 2
    ;;
esac
echo "done=$(date -Is)"
