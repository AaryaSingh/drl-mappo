"""Stage 2 Online JaxMARL MAPPO Benchmark: split_peak_g1 vs Fixed-Epoch & KL-Stopping.

Compares 5 epoch-control methods at identical total environment steps (`TOTAL_TIMESTEPS`):
  - `fixed_e4`: standard MAPPO (`UPDATE_EPOCHS=4`)
  - `fixed_e8`: standard MAPPO (`UPDATE_EPOCHS=8`)
  - `kl_003`: KL-early-stopping MAPPO (`UPDATE_EPOCHS=8` cap, `TARGET_KL=0.03`)
  - `kl_005`: KL-early-stopping MAPPO (`UPDATE_EPOCHS=8` cap, `TARGET_KL=0.05`)
  - `split_peak_g1`: 75/25 env-split `G1_val` peak-rollback MAPPO (`UPDATE_EPOCHS=8` cap, `VAL_FRAC=0.25`)

across 4 scenarios (2 MPE + 2 SMAX `2s3z`, nominal and aggressive/high-reuse regimes).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import time
from typing import Any

import jax
import numpy as np

from .adaptive_stopping import evaluate_policy_rollouts, run_mappo_adaptive
from .baseline import default_hanabi_config, default_mpe_config
from .stats import holm_bonferroni_adjust, paired_seed_comparison, summarize_seed_values

METHOD_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("fixed_e4", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4}),
    ("fixed_e8", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 8}),
    ("kl_003", {"STOP_MODE": "kl_stop", "UPDATE_EPOCHS": 8, "TARGET_KL": 0.03}),
    ("kl_005", {"STOP_MODE": "kl_stop", "UPDATE_EPOCHS": 8, "TARGET_KL": 0.05}),
    ("split_peak_g1", {"STOP_MODE": "split_peak_g1", "UPDATE_EPOCHS": 8, "VAL_FRAC": 0.25}),
)
HYBRID_METHOD_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("fixed_e4", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4, "CRITIC_EPOCHS": 4}),
    ("fixed_e8", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4}),
    ("kl_003", {"STOP_MODE": "kl_stop", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03}),
    (
        "hybrid_kl_g1",
        {"STOP_MODE": "kl_split_peak_g1", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25},
    ),
    (
        "hybrid_kl_g1_noskip",
        {
            "STOP_MODE": "kl_split_peak_g1_noskip",
            "UPDATE_EPOCHS": 8,
            "CRITIC_EPOCHS": 4,
            "TARGET_KL": 0.03,
            "VAL_FRAC": 0.25,
        },
    ),
)
ZST_METHOD_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("fixed_e4", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4, "CRITIC_EPOCHS": 4}),
    ("kl_003", {"STOP_MODE": "kl_stop", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03}),
    (
        "hybrid_v25",
        {
            "STOP_MODE": "kl_split_peak_g1_noskip",
            "UPDATE_EPOCHS": 8,
            "CRITIC_EPOCHS": 4,
            "TARGET_KL": 0.03,
            "VAL_FRAC": 0.25,
        },
    ),
    (
        "hybrid_v125",
        {
            "STOP_MODE": "kl_split_peak_g1_noskip",
            "UPDATE_EPOCHS": 8,
            "CRITIC_EPOCHS": 4,
            "TARGET_KL": 0.03,
            "VAL_FRAC": 0.125,
        },
    ),
    (
        "hybrid_refit",
        {
            "STOP_MODE": "kl_split_refit_g1_noskip",
            "UPDATE_EPOCHS": 8,
            "CRITIC_EPOCHS": 4,
            "TARGET_KL": 0.03,
            "VAL_FRAC": 0.25,
        },
    ),
)

# 100M-step GPU Hanabi suite: 4 core arms (normal MAPPO, KL stopping, 1x-compute hybrid, zero-tax refit)
HANABI_100M_METHOD_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("fixed_e4", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4, "CRITIC_EPOCHS": 4}),
    ("kl_003", {"STOP_MODE": "kl_stop", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03}),
    (
        "hybrid_v125",
        {
            "STOP_MODE": "kl_split_peak_g1_noskip",
            "UPDATE_EPOCHS": 8,
            "CRITIC_EPOCHS": 4,
            "TARGET_KL": 0.03,
            "VAL_FRAC": 0.125,
        },
    ),
    (
        "hybrid_refit",
        {
            "STOP_MODE": "kl_split_refit_g1_noskip",
            "UPDATE_EPOCHS": 8,
            "CRITIC_EPOCHS": 4,
            "TARGET_KL": 0.03,
            "VAL_FRAC": 0.25,
        },
    ),
)
# Fixed-depth SMAX control sweep + adaptive comparators (Section 3)
FIXED_DEPTH_METHOD_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("fixed_e1", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 1, "CRITIC_EPOCHS": 4}),
    ("fixed_e2", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 2, "CRITIC_EPOCHS": 4}),
    ("fixed_e4", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4, "CRITIC_EPOCHS": 4}),
    ("fixed_e8", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4}),
    ("kl_003", {"STOP_MODE": "kl_stop", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03}),
    (
        "hybrid_v25",
        {"STOP_MODE": "kl_split_peak_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25},
    ),
    (
        "hybrid_refit",
        {"STOP_MODE": "kl_split_refit_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25},
    ),
)

# Causal controls factorial covering Exp B (random/matched depth), Exp C (split x refit), Exp D (KL gate), Exp E (e0)
CAUSAL_CONTROL_METHOD_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("fixed_e2", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 2, "CRITIC_EPOCHS": 4}),
    ("fixed_e4", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4, "CRITIC_EPOCHS": 4}),
    ("split_rand_uniform", {"STOP_MODE": "random_depth", "SPLIT_CANDIDATES": True, "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "VAL_FRAC": 0.25}),
    ("split_kl_rand_uniform", {"STOP_MODE": "kl_random_depth", "SPLIT_CANDIDATES": True, "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
    ("split_kl_only", {"STOP_MODE": "kl_stop", "SPLIT_CANDIDATES": True, "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
    ("ungated_heldout", {"STOP_MODE": "split_peak_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "VAL_FRAC": 0.25}),
    ("hybrid_v25", {"STOP_MODE": "kl_split_peak_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
    ("hybrid_kl_g1", {"STOP_MODE": "kl_split_peak_g1", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
    ("hybrid_v125", {"STOP_MODE": "kl_split_peak_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.125}),
    ("hybrid_refit_v125", {"STOP_MODE": "kl_split_refit_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.125}),
    ("hybrid_refit", {"STOP_MODE": "kl_split_refit_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
)

# Frozen 10-seed confirmatory comparison suite (Section 3, selected from dev results)
CONFIRMATORY_METHOD_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("fixed_e4", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4, "CRITIC_EPOCHS": 4}),
    ("fixed_e1", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 1, "CRITIC_EPOCHS": 4}),
    ("fixed_e2", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 2, "CRITIC_EPOCHS": 4}),
    ("fixed_e4_half_lr", {"STOP_MODE": "fixed", "UPDATE_EPOCHS": 4, "CRITIC_EPOCHS": 4, "LR_SCALE": 0.5}),
    ("kl_003", {"STOP_MODE": "kl_stop", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03}),
    ("split_kl_rand_uniform", {"STOP_MODE": "kl_random_depth", "SPLIT_CANDIDATES": True, "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
    ("hybrid_v25", {"STOP_MODE": "kl_split_peak_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
    ("hybrid_refit", {"STOP_MODE": "kl_split_refit_g1_noskip", "UPDATE_EPOCHS": 8, "CRITIC_EPOCHS": 4, "TARGET_KL": 0.03, "VAL_FRAC": 0.25}),
)

METHOD_NAMES: tuple[str, ...] = (
    "fixed_e1",
    "fixed_e2",
    "fixed_e4",
    "fixed_e4_half_lr",
    "fixed_e8",
    "kl_003",
    "kl_005",
    "split_peak_g1",
    "split_rand_uniform",
    "split_kl_rand_uniform",
    "split_kl_only",
    "ungated_heldout",
    "hybrid_kl_g1",
    "hybrid_kl_g1_noskip",
    "hybrid_v25",
    "hybrid_v125",
    "hybrid_refit_v125",
    "hybrid_refit",
)

SCENARIOS: dict[str, dict[str, Any]] = {
    "mpe_spread_nom": {
        "eval_envs": 128,
        "eval_steps": 36,
        "mappo": {
            "ENV_NAME": "MPE_simple_spread_v3",
            "NUM_ENVS": 16,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 262_144,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.002,
            "CLIP_EPS": 0.2,
        },
    },
    "mpe_spread_stress": {
        "eval_envs": 128,
        "eval_steps": 36,
        "mappo": {
            "ENV_NAME": "MPE_simple_spread_v3",
            "NUM_ENVS": 16,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 262_144,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.006,
            "CLIP_EPS": 0.3,
        },
    },
    "smax_2s3z_nom": {
        "eval_envs": 64,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "2s3z"},
            "NUM_ENVS": 16,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.002,
            "CLIP_EPS": 0.2,
        },
    },
    "smax_2s3z_stress": {
        "eval_envs": 64,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "2s3z"},
            "NUM_ENVS": 16,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.006,
            "CLIP_EPS": 0.3,
        },
    },
    "mpe_spread_nom_e32": {
        "eval_envs": 128,
        "eval_steps": 36,
        "mappo": {
            "ENV_NAME": "MPE_simple_spread_v3",
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 262_144,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.002,
            "CLIP_EPS": 0.2,
        },
    },
    "mpe_spread_stress_e32": {
        "eval_envs": 128,
        "eval_steps": 36,
        "mappo": {
            "ENV_NAME": "MPE_simple_spread_v3",
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 262_144,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.006,
            "CLIP_EPS": 0.3,
        },
    },
    "smax_2s3z_nom_e32": {
        "eval_envs": 256,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "2s3z"},
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.002,
            "CLIP_EPS": 0.2,
        },
    },
    "smax_2s3z_stress_e32": {
        "eval_envs": 256,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "2s3z"},
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.006,
            "CLIP_EPS": 0.3,
        },
    },
    "smax_2s3z_half_e32": {
        "eval_envs": 256,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "2s3z"},
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.001,
            "CLIP_EPS": 0.2,
        },
    },
    "smax_2s3z_inter_e32": {
        "eval_envs": 256,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "2s3z"},
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.004,
            "CLIP_EPS": 0.2,
        },
    },
    "smax_2s3z_inter_c3_e32": {
        "eval_envs": 256,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "2s3z"},
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.004,
            "CLIP_EPS": 0.3,
        },
    },
    "smax_3s5z_nom_e32": {
        "eval_envs": 128,
        "eval_steps": 160,
        "mappo": {
            "ENV_NAME": "HeuristicEnemySMAX",
            "ENV_KWARGS": {"map_name": "3s5z"},
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 524_288,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.002,
            "CLIP_EPS": 0.2,
        },
    },
    "hanabi_nom_e32": {
        "eval_envs": 64,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "hanabi",
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 1_048_576,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.0005,
            "CLIP_EPS": 0.2,
            "ANNEAL_LR": False,
            "MASK_INACTIVE_ACTOR_LOSS": True,
        },
    },
    "hanabi_stress_e32": {
        "eval_envs": 64,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "hanabi",
            "NUM_ENVS": 32,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 1_048_576,
            "FC_DIM_SIZE": 128,
            "GRU_HIDDEN_DIM": 128,
            "NUM_MINIBATCHES": 4,
            "LR": 0.002,
            "CLIP_EPS": 0.3,
            "ANNEAL_LR": False,
            "MASK_INACTIVE_ACTOR_LOSS": True,
        },
    },
    "hanabi_100m_nom": {
        "eval_envs": 256,
        "eval_steps": 128,
        "chunk_updates": 153,
        "eval_chunks": (1, 2, 5, 10),
        "save_chunks": (1, 10),
        "mappo": {
            "ENV_NAME": "hanabi",
            "NUM_ENVS": 512,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 100_270_080,
            "FC_DIM_SIZE": 256,
            "GRU_HIDDEN_DIM": 256,
            "NUM_MINIBATCHES": 4,
            "LR": 0.0005,
            "CLIP_EPS": 0.2,
            "ANNEAL_LR": False,
            "MASK_INACTIVE_ACTOR_LOSS": True,
        },
    },
    "hanabi_100m_stress": {
        "eval_envs": 256,
        "eval_steps": 128,
        "chunk_updates": 153,
        "eval_chunks": (1, 2, 5, 10),
        "save_chunks": (1, 10),
        "mappo": {
            "ENV_NAME": "hanabi",
            "NUM_ENVS": 512,
            "NUM_STEPS": 128,
            "TOTAL_TIMESTEPS": 100_270_080,
            "FC_DIM_SIZE": 256,
            "GRU_HIDDEN_DIM": 256,
            "NUM_MINIBATCHES": 4,
            "LR": 0.002,
            "CLIP_EPS": 0.3,
            "MAX_GRAD_NORM": 5.0,
            "ANNEAL_LR": False,
            "MASK_INACTIVE_ACTOR_LOSS": True,
        },
    },
    "smoke_hanabi_100m": {
        "eval_envs": 8,
        "eval_steps": 128,
        "chunk_updates": 2,
        "eval_chunks": (1, 2),
        "save_chunks": (1, 2),
        "mappo": {
            "ENV_NAME": "hanabi",
            "NUM_ENVS": 16,
            "NUM_STEPS": 32,
            "TOTAL_TIMESTEPS": 2048,
            "FC_DIM_SIZE": 32,
            "GRU_HIDDEN_DIM": 32,
            "NUM_MINIBATCHES": 2,
            "LR": 0.0005,
            "CLIP_EPS": 0.2,
            "ANNEAL_LR": False,
            "MASK_INACTIVE_ACTOR_LOSS": True,
        },
    },
    "smoke_hanabi_zst": {
        "eval_envs": 8,
        "eval_steps": 128,
        "mappo": {
            "ENV_NAME": "hanabi",
            "NUM_ENVS": 16,
            "NUM_STEPS": 32,
            "TOTAL_TIMESTEPS": 1024,
            "FC_DIM_SIZE": 32,
            "GRU_HIDDEN_DIM": 32,
            "NUM_MINIBATCHES": 2,
            "LR": 0.0005,
            "CLIP_EPS": 0.2,
            "ANNEAL_LR": False,
            "MASK_INACTIVE_ACTOR_LOSS": True,
        },
    },
    "smoke_mpe": {
        "eval_envs": 8,
        "eval_steps": 32,
        "mappo": {
            "ENV_NAME": "MPE_simple_spread_v3",
            "NUM_ENVS": 8,
            "NUM_STEPS": 32,
            "TOTAL_TIMESTEPS": 1024,
            "FC_DIM_SIZE": 32,
            "GRU_HIDDEN_DIM": 32,
            "NUM_MINIBATCHES": 2,
            "LR": 0.003,
            "CLIP_EPS": 0.2,
        },
    },
    "smoke_mpe_zst": {
        "eval_envs": 8,
        "eval_steps": 32,
        "mappo": {
            "ENV_NAME": "MPE_simple_spread_v3",
            "NUM_ENVS": 16,
            "NUM_STEPS": 32,
            "TOTAL_TIMESTEPS": 1024,
            "FC_DIM_SIZE": 32,
            "GRU_HIDDEN_DIM": 32,
            "NUM_MINIBATCHES": 2,
            "LR": 0.003,
            "CLIP_EPS": 0.2,
        },
    },
}

PRESETS: dict[str, tuple[str, ...]] = {
    "smoke": ("smoke_mpe",),
    "mpe": ("mpe_spread_nom", "mpe_spread_stress"),
    "smax": ("smax_2s3z_nom", "smax_2s3z_stress"),
    "full": ("mpe_spread_nom", "mpe_spread_stress", "smax_2s3z_nom", "smax_2s3z_stress"),
    "smoke_hybrid": ("smoke_mpe",),
    "mpe_hybrid": ("mpe_spread_nom_e32", "mpe_spread_stress_e32"),
    "smax_hybrid": ("smax_2s3z_nom_e32", "smax_2s3z_stress_e32"),
    "full_hybrid": (
        "mpe_spread_nom_e32",
        "mpe_spread_stress_e32",
        "smax_2s3z_nom_e32",
        "smax_2s3z_stress_e32",
    ),
    "smoke_zst": ("smoke_mpe_zst",),
    "smoke_hanabi_zst": ("smoke_hanabi_zst",),
    "smoke_hanabi_100m": ("smoke_hanabi_100m",),
    "mpe_zst": ("mpe_spread_nom_e32", "mpe_spread_stress_e32"),
    "smax_zst": ("smax_2s3z_nom_e32", "smax_2s3z_stress_e32"),
    "hanabi_zst": ("hanabi_nom_e32", "hanabi_stress_e32"),
    "hanabi_100m_nom": ("hanabi_100m_nom",),
    "hanabi_100m_stress": ("hanabi_100m_stress",),
    "full_zst": (
        "mpe_spread_nom_e32",
        "mpe_spread_stress_e32",
        "smax_2s3z_nom_e32",
        "smax_2s3z_stress_e32",
    ),
    "smax_fixed_dev": (
        "smax_2s3z_half_e32",
        "smax_2s3z_nom_e32",
        "smax_2s3z_inter_e32",
        "smax_2s3z_inter_c3_e32",
        "smax_2s3z_stress_e32",
    ),
    "smax_causal": (
        "smax_2s3z_nom_e32",
        "smax_2s3z_stress_e32",
    ),
    "smax_confirmatory": (
        "smax_2s3z_nom_e32",
        "smax_2s3z_stress_e32",
    ),
    "smax_3s5z": (
        "smax_3s5z_nom_e32",
    ),
}


def run_stage2_seed(
    output_dir: Path,
    *,
    seed: int,
    preset: str = "full",
    code_version: str = "",
    scenarios_filter: set[str] | None = None,
    methods_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Run all scenarios in `preset` across the preset's method suite for a single training seed."""
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_names = tuple(s for s in PRESETS[preset] if scenarios_filter is None or s in scenarios_filter)
    if "hanabi_100m" in preset:
        method_specs = HANABI_100M_METHOD_SPECS
    elif preset == "smax_fixed_dev":
        method_specs = FIXED_DEPTH_METHOD_SPECS
    elif preset == "smax_causal":
        method_specs = CAUSAL_CONTROL_METHOD_SPECS
    elif preset == "smax_confirmatory":
        method_specs = CONFIRMATORY_METHOD_SPECS
    elif preset.endswith("_zst") or preset == "smax_3s5z":
        method_specs = ZST_METHOD_SPECS
    elif preset.endswith("_hybrid"):
        method_specs = HYBRID_METHOD_SPECS
    else:
        method_specs = METHOD_SPECS
    if methods_filter is not None:
        method_specs = tuple((m, ov) for m, ov in method_specs if m in methods_filter)
    records: list[dict[str, Any]] = []
    curves: dict[str, np.ndarray] = {}

    for sc_name in scenario_names:
        sc = SCENARIOS[sc_name]
        eval_seed = int(seed) * 10_007 + 999
        chunk_updates = sc.get("chunk_updates")
        eval_chunks = set(sc.get("eval_chunks", ()))
        save_chunks = set(sc.get("save_chunks", ()))
        for m_name, m_overrides in method_specs:
            t_run = time.perf_counter()
            base_fn = default_hanabi_config if sc["mappo"].get("ENV_NAME") == "hanabi" else default_mpe_config
            cfg = base_fn(**copy.deepcopy(sc["mappo"]))
            ov = copy.deepcopy(m_overrides)
            lr_scale = float(ov.pop("LR_SCALE", 1.0))
            cfg.update(ov)
            cfg["LR"] = float(cfg["LR"]) * lr_scale
            cfg["SEED"] = int(seed)

            milestones: list[dict[str, Any]] = []
            chunk_counter = [0]
            steps_per_update = int(cfg["NUM_ENVS"]) * int(cfg["NUM_STEPS"])

            def _on_chunk(
                done_u: int,
                total_u: int,
                actor_params: Any,
                cm_np: dict[str, np.ndarray],
                ctx: dict[str, Any],
                _sc_name: str = sc_name,
                _m_name: str = m_name,
                _cfg: dict[str, Any] = cfg,
                _sc: dict[str, Any] = sc,
                _t_run: float = t_run,
                _eval_seed: int = eval_seed,
            ) -> None:
                chunk_counter[0] += 1
                c_idx = chunk_counter[0]
                env_steps = done_u * steps_per_update
                c_ret = float(np.nanmean(cm_np["mean_return"]))
                c_ep = float(np.mean(cm_np["chosen_epoch"]))
                c_kl = float(np.mean(cm_np["approx_kl"]))
                c_e0 = float(np.mean(cm_np["chosen_epoch"] < 0.5))
                elapsed = float(time.perf_counter() - _t_run)
                print(
                    f"  [seed={seed} {_sc_name} {_m_name} chunk={c_idx} steps={env_steps:,}/{total_u * steps_per_update:,}] "
                    f"train_ret={c_ret:.3f} ep={c_ep:.2f} kl={c_kl:.4f} e0={100 * c_e0:.1f}% ({elapsed:.1f}s)",
                    flush=True,
                )
                if c_idx in eval_chunks or done_u == total_u:
                    m_ev = evaluate_policy_rollouts(
                        ctx["env"],
                        ctx["actor_network"],
                        actor_params,
                        num_envs=int(_sc["eval_envs"]),
                        num_steps=int(_sc["eval_steps"]),
                        use_avail_actions=bool(ctx["use_avail_actions"]),
                        gru_hidden_dim=int(_cfg["GRU_HIDDEN_DIM"]),
                        seed=_eval_seed + c_idx * 31,
                        require_complete_episodes=True,
                    )
                    m_entry = {
                        "seed": int(seed),
                        "scenario": _sc_name,
                        "method": _m_name,
                        "chunk": c_idx,
                        "updates": int(done_u),
                        "env_steps": int(env_steps),
                        "eval_return_mean": m_ev["eval_return_mean"],
                        "eval_return_se": m_ev["eval_return_se"],
                        "eval_complete_frac": m_ev["eval_complete_frac"],
                        "eval_n_envs": m_ev["eval_n_envs"],
                        "eval_n_completed": m_ev["eval_n_completed"],
                        "eval_n_truncated": m_ev["eval_n_truncated"],
                        "eval_ep_len_mean": m_ev["eval_ep_len_mean"],
                        "eval_ep_len_median": m_ev["eval_ep_len_median"],
                        "eval_ep_len_max": m_ev["eval_ep_len_max"],
                        "chunk_train_return": c_ret,
                        "chunk_chosen_epoch": c_ep,
                        "chunk_approx_kl": c_kl,
                        "chunk_frac_e0": c_e0,
                        "elapsed_s": elapsed,
                    }
                    milestones.append(m_entry)
                    with (output_dir / "milestones_live.jsonl").open("a") as fh:
                        fh.write(json.dumps(m_entry) + "\n")
                    print(
                        f"    -> milestone eval @ {env_steps:,} steps: "
                        f"eval_ret={m_ev['eval_return_mean']:.3f} ± {m_ev['eval_return_se']:.3f} "
                        f"(complete={100 * m_ev['eval_complete_frac']:.1f}%)",
                        flush=True,
                    )
                if c_idx in save_chunks:
                    from flax import serialization

                    ckpt_dir = output_dir / "checkpoints"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    ckpt_path = ckpt_dir / f"{_sc_name}__{_m_name}__s{seed}__u{done_u}.msgpack"
                    ckpt_path.write_bytes(serialization.to_bytes(actor_params))

            out = run_mappo_adaptive(
                cfg,
                jax.random.PRNGKey(int(seed)),
                chunk_updates=int(chunk_updates) if chunk_updates is not None else None,
                chunk_callback=_on_chunk if chunk_updates is not None else None,
            )
            ev = evaluate_policy_rollouts(
                out["env"],
                out["actor_network"],
                out["actor_params"],
                num_envs=int(sc["eval_envs"]),
                num_steps=int(sc["eval_steps"]),
                use_avail_actions=bool(out["use_avail_actions"]),
                gru_hidden_dim=int(cfg["GRU_HIDDEN_DIM"]),
                seed=eval_seed,
                require_complete_episodes=True,
            )

            m_arr = out["metrics"]
            ret_curve = np.asarray(m_arr["mean_return"], dtype=np.float64)
            win_curve = np.asarray(m_arr["mean_win"], dtype=np.float64)
            ep_curve = np.asarray(m_arr["chosen_epoch"], dtype=np.float64)
            kl_curve = np.asarray(m_arr["approx_kl"], dtype=np.float64)
            neg_val_curve = np.asarray(m_arr.get("accepted_neg_val", np.zeros_like(ep_curve)), dtype=np.float64)
            # Max consecutive e=0 skip streak (stagnation check for Exp E)
            cur_streak = max_streak = 0
            for e_val in ep_curve:
                if e_val < 0.5:
                    cur_streak += 1
                    max_streak = max(max_streak, cur_streak)
                else:
                    cur_streak = 0
            tail_k = max(1, len(ret_curve) // 10)

            is_refit = str(cfg.get("STOP_MODE", "")).endswith("refit_g1_noskip") or "refit" in str(cfg.get("STOP_MODE", ""))
            exec_actor_ep = float((2 if is_refit else 1) * int(cfg["UPDATE_EPOCHS"]))
            exec_critic_ep = float(cfg.get("CRITIC_EPOCHS", cfg["UPDATE_EPOCHS"]))
            val_frac = float(cfg.get("VAL_FRAC", 0.0)) if "split" in str(cfg.get("STOP_MODE", "")) else 0.0
            rec = {
                "seed": int(seed),
                "scenario": sc_name,
                "method": m_name,
                "stop_mode": str(cfg.get("STOP_MODE", "fixed")),
                "val_frac": val_frac,
                "executed_actor_epochs_per_update": exec_actor_ep,
                "accepted_actor_epochs_per_update": float(np.mean(ep_curve)),
                "executed_critic_epochs_per_update": exec_critic_ep,
                "total_env_steps": int(len(ret_curve) * steps_per_update),
                "eval_return_mean": ev["eval_return_mean"],
                "eval_return_se": ev["eval_return_se"],
                "eval_win_rate": ev["eval_win_rate"],
                "eval_complete_frac": ev["eval_complete_frac"],
                "eval_n_envs": ev["eval_n_envs"],
                "eval_n_completed": ev["eval_n_completed"],
                "eval_n_truncated": ev["eval_n_truncated"],
                "eval_n_env_time_limit": ev["eval_n_env_time_limit"],
                "eval_ep_len_mean": ev["eval_ep_len_mean"],
                "eval_ep_len_min": ev["eval_ep_len_min"],
                "eval_ep_len_median": ev["eval_ep_len_median"],
                "eval_ep_len_p95": ev["eval_ep_len_p95"],
                "eval_ep_len_max": ev["eval_ep_len_max"],
                "auc_return": float(np.nanmean(ret_curve)),
                "final_10pct_return": float(np.nanmean(ret_curve[-tail_k:])),
                "auc_win_rate": float(np.nanmean(win_curve)) if np.any(np.isfinite(win_curve)) else float("nan"),
                "final_10pct_win_rate": float(np.nanmean(win_curve[-tail_k:])) if np.any(np.isfinite(win_curve)) else float("nan"),
                "mean_chosen_epoch": float(np.mean(ep_curve)),
                "frac_e0": float(np.mean(ep_curve < 0.5)),
                "max_e0_streak": int(max_streak),
                "frac_neg_val_accepted": float(np.mean(neg_val_curve)),
                "mean_approx_kl": float(np.mean(kl_curve)),
                "runtime_s": float(time.perf_counter() - t_run),
            }
            if milestones:
                rec["milestones"] = milestones
            records.append(rec)
            curves[f"{sc_name}__{m_name}__return"] = ret_curve
            curves[f"{sc_name}__{m_name}__win"] = win_curve
            curves[f"{sc_name}__{m_name}__epoch"] = ep_curve
            curves[f"{sc_name}__{m_name}__kl"] = kl_curve
            (output_dir / "summary_partial.json").write_text(
                json.dumps({"seed": int(seed), "preset": preset, "records": records}, indent=2) + "\n"
            )
            print(
                f"[seed={seed} {sc_name} {m_name}] eval_ret={rec['eval_return_mean']:.3f} "
                f"auc={rec['auc_return']:.3f} ep={rec['mean_chosen_epoch']:.2f} "
                f"e0={100 * rec['frac_e0']:.1f}% ({rec['runtime_s']:.1f}s)",
                flush=True,
            )

    np.savez_compressed(output_dir / "curves.npz", **curves)
    payload = {
        "seed": int(seed),
        "preset": preset,
        "code_version": code_version,
        "runtime_s": float(time.perf_counter() - t0),
        "records": records,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    diff = a - b
    mean_d = float(np.mean(diff))
    if len(diff) <= 1 or n_boot <= 0:
        return mean_d, float("nan"), float("nan")
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = np.mean(diff[idx], axis=1)
    return mean_d, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_stage2(
    input_dir: Path,
    output_dir: Path | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Pool `seed_*/summary.json` files and compute paired bootstrap CIs."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) if output_dir is not None else input_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(input_dir.glob("seed_*/summary.json"))
    if not paths:
        raise FileNotFoundError(f"No seed_*/summary.json found under {input_dir}")

    all_records: list[dict[str, Any]] = []
    for p in paths:
        all_records.extend(json.loads(p.read_text())["records"])

    scenarios = sorted({r["scenario"] for r in all_records})
    rng = np.random.default_rng(int(seed) * 1009 + 31)
    summary_rows: list[dict[str, Any]] = []

    for sc in scenarios:
        by_method: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in METHOD_NAMES}
        for r in all_records:
            if r["scenario"] == sc and r["method"] in by_method:
                by_method[r["method"]][int(r["seed"])] = r
        common_seeds = sorted(set.intersection(*(set(v.keys()) for v in by_method.values() if v)))
        for m in METHOD_NAMES:
            if not by_method[m]:
                continue
            rs = [by_method[m][s] for s in common_seeds]
            eval_ret = np.array([r["eval_return_mean"] for r in rs], dtype=np.float64)
            auc_ret = np.array([r["auc_return"] for r in rs], dtype=np.float64)
            fin_ret = np.array([r["final_10pct_return"] for r in rs], dtype=np.float64)
            eval_win = np.array([r["eval_win_rate"] for r in rs], dtype=np.float64)
            row: dict[str, Any] = {
                "scenario": sc,
                "method": m,
                "n_seeds": len(common_seeds),
                "eval_return_mean": float(np.mean(eval_ret)),
                "eval_return_std": float(np.std(eval_ret, ddof=1)) if len(eval_ret) > 1 else 0.0,
                "eval_win_mean": float(np.nanmean(eval_win)) if np.any(np.isfinite(eval_win)) else float("nan"),
                "auc_return_mean": float(np.mean(auc_ret)),
                "auc_return_std": float(np.std(auc_ret, ddof=1)) if len(auc_ret) > 1 else 0.0,
                "final_10pct_return_mean": float(np.mean(fin_ret)),
                "mean_chosen_epoch": float(np.mean([r["mean_chosen_epoch"] for r in rs])),
                "frac_e0": float(np.mean([r["frac_e0"] for r in rs])),
                "mean_approx_kl": float(np.mean([r["mean_approx_kl"] for r in rs])),
                "mean_executed_actor_epochs": float(np.nanmean([r.get("executed_actor_epochs_per_update", np.nan) for r in rs])),
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rs])),
            }
            ev_stat = summarize_seed_values(eval_ret)
            row["eval_return_t_ci_lo"] = ev_stat["t_ci_low"]
            row["eval_return_t_ci_hi"] = ev_stat["t_ci_high"]
            row["eval_win_std"] = float(np.nanstd(eval_win, ddof=1)) if np.sum(np.isfinite(eval_win)) > 1 else float("nan")
            for ref in ("fixed_e4", "fixed_e8", "kl_003", "kl_005", "hybrid_v25"):
                if by_method[ref]:
                    ref_eval = np.array([by_method[ref][s]["eval_return_mean"] for s in common_seeds], dtype=np.float64)
                    ref_auc = np.array([by_method[ref][s]["auc_return"] for s in common_seeds], dtype=np.float64)
                    d_ev, lo_ev, hi_ev = _paired_boot_ci(eval_ret, ref_eval, n_boot, rng)
                    d_au, lo_au, hi_au = _paired_boot_ci(auc_ret, ref_auc, n_boot, rng)
                    t_comp = paired_seed_comparison(eval_ret, ref_eval, n_boot=n_boot, seed=int(seed))
                    row[f"deval_vs_{ref}"] = d_ev
                    row[f"deval_vs_{ref}_lo"] = lo_ev
                    row[f"deval_vs_{ref}_hi"] = hi_ev
                    row[f"deval_vs_{ref}_t_lo"] = t_comp["t_ci_low"]
                    row[f"deval_vs_{ref}_t_hi"] = t_comp["t_ci_high"]
                    row[f"deval_vs_{ref}_p"] = t_comp["p_value"]
                    row[f"dauc_vs_{ref}"] = d_au
                    row[f"dauc_vs_{ref}_lo"] = lo_au
                    row[f"dauc_vs_{ref}_hi"] = hi_au
                    if np.all(np.isfinite(eval_win)):
                        ref_win = np.array([by_method[ref][s]["eval_win_rate"] for s in common_seeds], dtype=np.float64)
                        w_comp = paired_seed_comparison(eval_win, ref_win, n_boot=n_boot, seed=int(seed))
                        row[f"dwin_vs_{ref}"] = w_comp["mean_diff"]
                        row[f"dwin_vs_{ref}_t_lo"] = w_comp["t_ci_low"]
                        row[f"dwin_vs_{ref}_t_hi"] = w_comp["t_ci_high"]
                        row[f"dwin_vs_{ref}_p"] = w_comp["p_value"]
            summary_rows.append(row)

    _write_csv(output_dir / "stage2_summary.csv", summary_rows)

    rob_rows: list[dict[str, Any]] = []
    if len(scenarios) >= 2:
        by_method_all: dict[str, list[dict[str, Any]]] = {}
        for r in summary_rows:
            by_method_all.setdefault(r["method"], []).append(r)
        best_fixed_by_sc: dict[str, float] = {}
        for sc in scenarios:
            sc_fixed = [
                r["eval_win_mean"] if np.isfinite(r["eval_win_mean"]) else r["eval_return_mean"]
                for r in summary_rows
                if r["scenario"] == sc and str(r["method"]).startswith("fixed_")
            ]
            if sc_fixed:
                best_fixed_by_sc[sc] = float(np.max(sc_fixed))
        for m, m_rows in by_method_all.items():
            use_win = all(np.isfinite(r["eval_win_mean"]) for r in m_rows)
            vals = np.array([r["eval_win_mean"] if use_win else r["eval_return_mean"] for r in m_rows], dtype=np.float64)
            gaps = [
                vals[i] - best_fixed_by_sc[m_rows[i]["scenario"]]
                for i in range(len(m_rows))
                if m_rows[i]["scenario"] in best_fixed_by_sc
            ]
            rob_rows.append({
                "method": m,
                "metric": "win_rate" if use_win else "eval_return",
                "n_scenarios": len(m_rows),
                "grid_mean": float(np.mean(vals)),
                "worst_case": float(np.min(vals)),
                "q25": float(np.percentile(vals, 25)),
                "mean_gap_vs_best_fixed": float(np.mean(gaps)) if gaps else float("nan"),
                "worst_gap_vs_best_fixed": float(np.min(gaps)) if gaps else float("nan"),
            })
        (output_dir / "stage2_robustness.json").write_text(json.dumps(rob_rows, indent=2) + "\n")

    report = _render_report(summary_rows, n_seed_files=len(paths), n_boot=n_boot, robustness_rows=rob_rows)
    (output_dir / "stage2_report.md").write_text(report)
    return {
        "n_seeds": len(paths),
        "n_rows": len(summary_rows),
        "robustness": rob_rows,
        "report_path": str(output_dir / "stage2_report.md"),
    }


def _render_report(
    rows: list[dict[str, Any]],
    *,
    n_seed_files: int,
    n_boot: int,
    robustness_rows: list[dict[str, Any]] | None = None,
) -> str:
    scenarios = sorted({r["scenario"] for r in rows})
    lines = [
        "# Stage 2 Online JaxMARL MAPPO Benchmark: Split-Batch Peak-Rollback (`split_peak_g1`)",
        "",
        f"- Seed directories pooled: **{n_seed_files}**; paired bootstrap resamples: **{n_boot}**.",
        "- All 5 methods run at **identical `TOTAL_TIMESTEPS`** and matched linear LR annealing.",
        "",
    ]
    for sc in scenarios:
        sc_rows = [r for r in rows if r["scenario"] == sc]
        has_e8 = any("deval_vs_fixed_e8" in r for r in sc_rows)
        ref2_label = "fixed_e8" if has_e8 else "hybrid_v25"
        ref2_key = f"deval_vs_{ref2_label}"
        lines.extend([
            f"## Scenario: `{sc}` (`n_seeds = {sc_rows[0]['n_seeds']}`)",
            "",
            f"| Method | Eval Return (mean ± std) | Eval Win | Train AUC | Final 10% | Chosen Epoch | `e=0` Skip | Mean KL | `dEval` vs `fixed_e4` [95% CI] | `dEval` vs `{ref2_label}` [95% CI] | `dEval` vs `kl_003` [95% CI] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ])
        for r in sc_rows:
            win_str = f"{100 * r['eval_win_mean']:.1f}%" if np.isfinite(r["eval_win_mean"]) else "—"
            d4 = (
                f"{r['deval_vs_fixed_e4']:+.3f} [{r['deval_vs_fixed_e4_lo']:+.3f}, {r['deval_vs_fixed_e4_hi']:+.3f}]"
                if "deval_vs_fixed_e4" in r
                else "—"
            )
            d2 = (
                f"{r[ref2_key]:+.3f} [{r[ref2_key + '_lo']:+.3f}, {r[ref2_key + '_hi']:+.3f}]"
                if ref2_key in r
                else "—"
            )
            dk = (
                f"{r['deval_vs_kl_003']:+.3f} [{r['deval_vs_kl_003_lo']:+.3f}, {r['deval_vs_kl_003_hi']:+.3f}]"
                if "deval_vs_kl_003" in r
                else "—"
            )
            lines.append(
                f"| `{r['method']}` | {r['eval_return_mean']:.3f} ± {r['eval_return_std']:.3f} | {win_str} | "
                f"{r['auc_return_mean']:.3f} | {r['final_10pct_return_mean']:.3f} | "
                f"{r['mean_chosen_epoch']:.2f} | {100 * r['frac_e0']:.1f}% | {r['mean_approx_kl']:.4f} | {d4} | {d2} | {dk} |"
            )
        lines.append("")
    if robustness_rows:
        lines.extend([
            "## Cross-Scenario Robustness Summary",
            "",
            "| Method | Metric | Grid Mean | Worst Case | Q25 | Mean Gap vs Best Fixed | Worst Gap vs Best Fixed |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for rr in robustness_rows:
            lines.append(
                f"| `{rr['method']}` | `{rr['metric']}` | {rr['grid_mean']:.4f} | {rr['worst_case']:.4f} | "
                f"{rr['q25']:.4f} | {rr['mean_gap_vs_best_fixed']:+.4f} | {rr['worst_gap_vs_best_fixed']:+.4f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2 online JaxMARL MAPPO adaptive stopping benchmark.")
    sub = p.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Run all methods for one seed.")
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--preset", choices=sorted(PRESETS), default="full")
    p_run.add_argument("--scenarios", nargs="*", default=None)
    p_run.add_argument("--methods", nargs="*", default=None)
    p_run.add_argument("--code-version", type=str, default="")
    p_agg = sub.add_parser("aggregate", help="Pool seed_* outputs into CSV and Markdown report.")
    p_agg.add_argument("--input", type=Path, required=True)
    p_agg.add_argument("--output", type=Path, default=None)
    p_agg.add_argument("--bootstrap", type=int, default=2000)
    p_agg.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.command == "run":
        out = args.output / f"seed_{args.seed}"
        res = run_stage2_seed(
            out,
            seed=args.seed,
            preset=args.preset,
            code_version=args.code_version,
            scenarios_filter=set(args.scenarios) if args.scenarios else None,
            methods_filter=set(args.methods) if args.methods else None,
        )
        print(f"Completed seed {args.seed} ({len(res['records'])} runs) in {res['runtime_s']:.1f}s")
    else:
        out = args.output if args.output is not None else args.input / "analysis"
        res = summarize_stage2(args.input, out, n_boot=args.bootstrap, seed=args.seed)
        print(f"Pooled {res['n_seeds']} seeds into {res['report_path']}")


if __name__ == "__main__":
    main()
