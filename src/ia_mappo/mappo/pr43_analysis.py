"""Summarize the PR #4.3 validation-cost intervention experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .stats import holm_bonferroni_adjust, paired_seed_comparison, summarize_seed_values


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
        return value if np.isfinite(value) else float("nan")
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_mean_ci(values: np.ndarray, seed: int, n_boot: int = 20000) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(np.mean(x)), float(lo), float(hi)


def analyze_pr43(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    meta = json.loads((input_dir / "config.json").read_text())
    cfg_spec = meta["config"]
    checkpoints = _read_csv(input_dir / "checkpoints.csv")
    history = _read_csv(input_dir / "training_history.csv")
    by_run_seed: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in history:
        by_run_seed.setdefault((row["run_id"], int(row["train_seed"])), []).append(row)
    cp_by_run_seed: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in checkpoints:
        cp_by_run_seed.setdefault((row["run_id"], int(row["train_seed"])), []).append(row)

    run_cfgs = {str(r["run_id"]): r for r in cfg_spec["runs"]}
    arms: list[dict[str, Any]] = []
    for run_id, run_cfg in run_cfgs.items():
        k_epochs = int(run_cfg["mappo"]["UPDATE_EPOCHS"])
        for seed in map(int, run_cfg.get("seeds", [0])):
            key = (run_id, seed)
            hist = sorted(by_run_seed.get(key, []), key=lambda r: int(r["update_step"]))
            cpoints = cp_by_run_seed.get(key, [])
            if not hist or not cpoints:
                raise ValueError(f"Missing training/evaluation rows for run={run_id}, seed={seed}")
            last_hist = hist[-1]
            final_update = max(int(r["update_step"]) for r in cpoints)
            final_hist = next((r for r in hist if int(r["update_step"]) == final_update), None)
            if final_hist is None:
                raise ValueError(f"No selected_epoch record at final evaluated update for {key}")
            selected_epoch = int(round(_float(final_hist, "selected_epoch")))
            candidate_epoch = selected_epoch - 1
            final_rows = [r for r in cpoints if int(r["update_step"]) == final_update]
            if candidate_epoch < 0:
                # Selection index 0 means retain the old policy at the final update.
                eval_return = _float(final_rows[0], "old_complete_disc_ep_return")
                win_rate = _float(final_rows[0], "old_win_rate")
            else:
                selected_rows = [r for r in final_rows if int(r["actor_epoch"]) == candidate_epoch]
                if not selected_rows:
                    raise ValueError(f"Could not map selected epoch {selected_epoch} to checkpoint for {key}")
                eval_return = _float(selected_rows[0], "cand_complete_disc_ep_return")
                win_rate = _float(selected_rows[0], "cand_win_rate")

            x = np.asarray([_float(r, "env_steps") for r in hist])
            y = np.asarray([_float(r, "mean_returned_episode_return") for r in hist])
            valid = np.isfinite(x) & np.isfinite(y)
            xv, yv = x[valid], y[valid]
            auc = float(np.sum(0.5 * (yv[1:] + yv[:-1]) * np.diff(xv))) if xv.size >= 2 else float("nan")
            chosen = np.asarray([int(round(_float(r, "selected_epoch"))) for r in hist])
            arms.append({
                "run_id": run_id,
                "regime": run_cfg.get("regime", ""),
                "seed": seed,
                "configured_total_env_steps": int(run_cfg["mappo"]["TOTAL_TIMESTEPS"]),
                "actual_total_env_steps": int(_float(last_hist, "env_steps")),
                "wall_s": _float(last_hist, "wall_s"),
                "updates": len(hist),
                "mean_selected_epoch": float(np.mean(chosen)),
                "rejected_or_rolled_back_updates": int(np.sum(chosen == 0)),
                "epochs_not_run_or_rolled_back": int(np.sum(k_epochs - chosen)),
                "training_return_auc": auc,
                "final_complete_disc_return": eval_return,
                "final_win_rate": win_rate,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "seed_results.csv", arms)

    seeds_by_run = {run_id: {int(a["seed"]): a for a in arms if a["run_id"] == run_id} for run_id in run_cfgs}
    baseline_id = "standard"
    contrasts = [("validation_placebo", baseline_id), ("heldout_g1", "validation_placebo"), ("heldout_g1", baseline_id)]
    paired_rows: list[dict[str, Any]] = []
    for treatment, control in contrasts:
        common = sorted(set(seeds_by_run[treatment]) & set(seeds_by_run[control]))
        for metric in ("final_complete_disc_return", "final_win_rate", "training_return_auc", "wall_s"):
            comp = paired_seed_comparison(
                [seeds_by_run[treatment][s][metric] for s in common],
                [seeds_by_run[control][s][metric] for s in common],
                n_boot=20000,
                seed=8430 + len(paired_rows),
            )
            paired_rows.append({
                "treatment": treatment,
                "control": control,
                "metric": metric,
                "n_paired_seeds": len(common),
                "mean_paired_difference": comp["mean_diff"],
                "t_ci95_low": comp["t_ci_low"],
                "t_ci95_high": comp["t_ci_high"],
                "p_value": comp["p_value"],
                "bootstrap_ci95_low": comp["boot_ci_low"],
                "bootstrap_ci95_high": comp["boot_ci_high"],
            })
    p_adj = holm_bonferroni_adjust([r["p_value"] for r in paired_rows])
    for r, pa in zip(paired_rows, p_adj):
        r["p_holm"] = pa
    _write_csv(output_dir / "paired_differences.csv", paired_rows)

    summary_rows = []
    for run_id in run_cfgs:
        rows = [a for a in arms if a["run_id"] == run_id]
        if rows:
            summary_rows.append({
                "run_id": run_id,
                "n_seeds": len(rows),
                "mean_final_complete_disc_return": float(np.nanmean([r["final_complete_disc_return"] for r in rows])),
                "mean_final_win_rate": float(np.nanmean([r["final_win_rate"] for r in rows])),
                "mean_training_return_auc": float(np.nanmean([r["training_return_auc"] for r in rows])),
                "mean_rejected_or_rolled_back_updates": float(np.mean([r["rejected_or_rolled_back_updates"] for r in rows])),
                "mean_epochs_not_run_or_rolled_back": float(np.mean([r["epochs_not_run_or_rolled_back"] for r in rows])),
                "mean_wall_s": float(np.mean([r["wall_s"] for r in rows])),
                "actual_env_steps_per_seed": int(rows[0]["actual_total_env_steps"]),
            })
    _write_csv(output_dir / "arm_summary.csv", summary_rows)

    lines = [
        "# PR #4.3: SMAX validation-cost experiment",
        "",
        "This report compares standard PPO, a validation-cost placebo that always retains the final epoch, and held-out G1 epoch selection.",
        "The placebo and held-out G1 arms use the same training/validation rollout allocation. Final candidate outcomes are taken from the final checkpoint's paired complete-episode evaluation.",
        "",
        "## Arm summary",
        "",
        "| Arm | Paired seeds | Actual env steps/seed | Final complete discounted return | Win rate | Mean rejected updates | Mean epochs saved | Wall time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['run_id']} | {r['n_seeds']} | {r['actual_env_steps_per_seed']} | "
            f"{r['mean_final_complete_disc_return']:.5f} | {r['mean_final_win_rate']:.5f} | "
            f"{r['mean_rejected_or_rolled_back_updates']:.2f} | {r['mean_epochs_not_run_or_rolled_back']:.2f} | {r['mean_wall_s']:.1f} |"
        )
    lines += ["", "## Paired differences", "", "Intervals are percentile bootstrap intervals over paired training seeds (20,000 resamples). With this small number of seeds, treat them as descriptive uncertainty summaries.", ""]
    lines += ["| Treatment − control | Outcome | Mean difference | 95% CI |", "|---|---|---:|---:|"]
    for r in paired_rows:
        if r["metric"] in {"final_complete_disc_return", "final_win_rate", "training_return_auc"}:
            lines.append(
                f"| {r['treatment']} − {r['control']} | {r['metric']} | {r['mean_paired_difference']:.6g} | "
                f"[{r['bootstrap_ci95_low']:.6g}, {r['bootstrap_ci95_high']:.6g}] |"
            )
    lines += ["", "## Interpretation", "", "Compare `heldout_g1` with `validation_placebo` to estimate the value of G1-based epoch choice at equal rollout and validation cost. Compare `validation_placebo` with `standard` to estimate the cost of reserving validation interactions. These are pilot-scale seed-level comparisons, not a definitive optimizer result.", ""]
    (output_dir / "report.md").write_text("\n".join(lines))
    return {"arm_summary": summary_rows, "paired_differences": paired_rows, "report": str(output_dir / "report.md")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PR #4.3 validation-cost intervention outputs.")
    parser.add_argument("--input", type=Path, default=Path("results/pr43_smax_validation_cost"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = args.output or (args.input / "analysis")
    result = analyze_pr43(args.input, out)
    print(f"Wrote {result['report']}")


if __name__ == "__main__":
    main()
