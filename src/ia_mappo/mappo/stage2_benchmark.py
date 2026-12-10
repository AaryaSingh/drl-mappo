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
METHOD_NAMES: tuple[str, ...] = (
    "fixed_e4",
    "fixed_e8",
    "kl_003",
    "kl_005",
    "split_peak_g1",
    "hybrid_kl_g1",
    "hybrid_kl_g1_noskip",
    "hybrid_v25",
    "hybrid_v125",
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
        "eval_envs": 64,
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
        "eval_envs": 64,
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
    "mpe_zst": ("mpe_spread_nom_e32", "mpe_spread_stress_e32"),
    "smax_zst": ("smax_2s3z_nom_e32", "smax_2s3z_stress_e32"),
    "hanabi_zst": ("hanabi_nom_e32", "hanabi_stress_e32"),
    "full_zst": (
        "mpe_spread_nom_e32",
        "mpe_spread_stress_e32",
        "smax_2s3z_nom_e32",
        "smax_2s3z_stress_e32",
    ),
}


def run_stage2_seed(
    output_dir: Path,
    *,
    seed: int,
    preset: str = "full",
    code_version: str = "",
) -> dict[str, Any]:
    """Run all scenarios in `preset` across the preset's method suite for a single training seed."""
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_names = PRESETS[preset]
    if preset.endswith("_zst"):
        method_specs = ZST_METHOD_SPECS
    elif preset.endswith("_hybrid"):
        method_specs = HYBRID_METHOD_SPECS
    else:
        method_specs = METHOD_SPECS
    records: list[dict[str, Any]] = []
    curves: dict[str, np.ndarray] = {}

    for sc_name in scenario_names:
        sc = SCENARIOS[sc_name]
        eval_seed = int(seed) * 10_007 + 999
        for m_name, m_overrides in method_specs:
            t_run = time.perf_counter()
            base_fn = default_hanabi_config if sc["mappo"].get("ENV_NAME") == "hanabi" else default_mpe_config
            cfg = base_fn(**copy.deepcopy(sc["mappo"]))
            cfg.update(copy.deepcopy(m_overrides))
            cfg["SEED"] = int(seed)

            out = run_mappo_adaptive(cfg, jax.random.PRNGKey(int(seed)))
            ev = evaluate_policy_rollouts(
                out["env"],
                out["actor_network"],
                out["actor_params"],
                num_envs=int(sc["eval_envs"]),
                num_steps=int(sc["eval_steps"]),
                use_avail_actions=bool(out["use_avail_actions"]),
                gru_hidden_dim=int(cfg["GRU_HIDDEN_DIM"]),
                seed=eval_seed,
            )

            m_arr = out["metrics"]
            ret_curve = np.asarray(m_arr["mean_return"], dtype=np.float64)
            win_curve = np.asarray(m_arr["mean_win"], dtype=np.float64)
            ep_curve = np.asarray(m_arr["chosen_epoch"], dtype=np.float64)
            kl_curve = np.asarray(m_arr["approx_kl"], dtype=np.float64)
            tail_k = max(1, len(ret_curve) // 10)

            rec = {
                "seed": int(seed),
                "scenario": sc_name,
                "method": m_name,
                "eval_return_mean": ev["eval_return_mean"],
                "eval_return_se": ev["eval_return_se"],
                "eval_win_rate": ev["eval_win_rate"],
                "eval_complete_frac": ev["eval_complete_frac"],
                "auc_return": float(np.nanmean(ret_curve)),
                "final_10pct_return": float(np.nanmean(ret_curve[-tail_k:])),
                "auc_win_rate": float(np.nanmean(win_curve)) if np.any(np.isfinite(win_curve)) else float("nan"),
                "final_10pct_win_rate": float(np.nanmean(win_curve[-tail_k:])) if np.any(np.isfinite(win_curve)) else float("nan"),
                "mean_chosen_epoch": float(np.mean(ep_curve)),
                "frac_e0": float(np.mean(ep_curve < 0.5)),
                "mean_approx_kl": float(np.mean(kl_curve)),
                "runtime_s": float(time.perf_counter() - t_run),
            }
            records.append(rec)
            curves[f"{sc_name}__{m_name}__return"] = ret_curve
            curves[f"{sc_name}__{m_name}__win"] = win_curve
            curves[f"{sc_name}__{m_name}__epoch"] = ep_curve
            curves[f"{sc_name}__{m_name}__kl"] = kl_curve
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
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rs])),
            }
            for ref in ("fixed_e4", "fixed_e8", "kl_003", "kl_005", "hybrid_v25"):
                if by_method[ref]:
                    ref_eval = np.array([by_method[ref][s]["eval_return_mean"] for s in common_seeds], dtype=np.float64)
                    ref_auc = np.array([by_method[ref][s]["auc_return"] for s in common_seeds], dtype=np.float64)
                    d_ev, lo_ev, hi_ev = _paired_boot_ci(eval_ret, ref_eval, n_boot, rng)
                    d_au, lo_au, hi_au = _paired_boot_ci(auc_ret, ref_auc, n_boot, rng)
                    row[f"deval_vs_{ref}"] = d_ev
                    row[f"deval_vs_{ref}_lo"] = lo_ev
                    row[f"deval_vs_{ref}_hi"] = hi_ev
                    row[f"dauc_vs_{ref}"] = d_au
                    row[f"dauc_vs_{ref}_lo"] = lo_au
                    row[f"dauc_vs_{ref}_hi"] = hi_au
            summary_rows.append(row)

    _write_csv(output_dir / "stage2_summary.csv", summary_rows)
    report = _render_report(summary_rows, n_seed_files=len(paths), n_boot=n_boot)
    (output_dir / "stage2_report.md").write_text(report)
    return {
        "n_seeds": len(paths),
        "n_rows": len(summary_rows),
        "report_path": str(output_dir / "stage2_report.md"),
    }


def _render_report(rows: list[dict[str, Any]], *, n_seed_files: int, n_boot: int) -> str:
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
    p_run.add_argument("--code-version", type=str, default="")
    p_agg = sub.add_parser("aggregate", help="Pool seed_* outputs into CSV and Markdown report.")
    p_agg.add_argument("--input", type=Path, required=True)
    p_agg.add_argument("--output", type=Path, default=None)
    p_agg.add_argument("--bootstrap", type=int, default=2000)
    p_agg.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.command == "run":
        out = args.output / f"seed_{args.seed}"
        res = run_stage2_seed(out, seed=args.seed, preset=args.preset, code_version=args.code_version)
        print(f"Completed seed {args.seed} ({len(res['records'])} runs) in {res['runtime_s']:.1f}s")
    else:
        out = args.output if args.output is not None else args.input / "analysis"
        res = summarize_stage2(args.input, out, n_boot=args.bootstrap, seed=args.seed)
        print(f"Pooled {res['n_seeds']} seeds into {res['report_path']}")


if __name__ == "__main__":
    main()
