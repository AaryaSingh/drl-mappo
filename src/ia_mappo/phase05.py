"""Phase 0.5 CPU sweep: sample sizes (128..16384), large teams (N<=64), and gradient-overshoot replication."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from typing import Any
import numpy as np

from .analysis.data import write_csv
from .estimators import ratio_terms
from .games import make_game
from .policies import log_probs, matched_candidate, team_kl
from .pr3 import run_pr3_config


def _simulate_cell(
    rng: np.random.Generator,
    suite: str,
    n: int,
    topo: str,
    coupling: float,
    triple: float,
    kl: float,
    direction: str,
    n_train: int,
    n_eval: int,
    samples_list: list[int],
    trial_id_start: int,
) -> tuple[list[dict[str, Any]], int]:
    """Simulate disjoint train and eval candidates across requested MC sample sizes."""
    rows: list[dict[str, Any]] = []
    trial_id = trial_id_start
    splits = [("train", n_train), ("eval", n_eval)]
    for split_name, count in splits:
        for _ in range(count):
            game = make_game(n, topo, coupling, triple, rng)
            old = rng.uniform(0.15, 0.85, size=n)
            if direction == "gradient":
                delta = game.gradient(old) * old * (1.0 - old)
                if np.linalg.norm(delta) < 1e-12:
                    delta = rng.normal(size=n)
            else:
                delta = rng.normal(size=n)
            new = matched_candidate(old, delta, kl)
            actual_kl = team_kl(old, new)
            orders = game.exact_orders(old, new)
            gain = game.expected(new) - game.expected(old)
            if not np.isclose(gain, orders[1:].sum(), atol=1e-10, rtol=1e-10):
                raise AssertionError("oracle expansion mismatch")

            exp_old = game.expected(old)
            log_old_base = None
            log_new_base = None
            for rep, m_samples in enumerate(samples_list):
                actions = rng.random((m_samples, n)) < old
                adv = game.reward(actions) - exp_old
                log_old_base = log_probs(actions, old)
                log_new_base = log_probs(actions, new)
                terms = ratio_terms(log_old_base, log_new_base, adv)
                row: dict[str, Any] = {
                    "suite": suite,
                    "split": split_name,
                    "samples": m_samples,
                    "agents": n,
                    "topology": topo,
                    "coupling": coupling,
                    "triple": triple,
                    "kl_target": kl,
                    "direction": direction,
                    "trial": trial_id,
                    "replicate": rep,
                    "team_kl": actual_kl,
                    "true_gain": gain,
                    "oracle_g1": float(orders[1]),
                    "oracle_pair": float(orders[2]),
                    "oracle_g2": float(orders[1:3].sum()),
                    "oracle_remainder": float(orders[3]),
                }
                for method, values in terms.items():
                    row[method] = float(np.mean(values))
                    row[method + "_se"] = float(np.std(values, ddof=1) / np.sqrt(m_samples))
                rows.append(row)
            trial_id += 1
    return rows, trial_id


def run_phase05(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run all Phase 0.5 simulation suites with strictly disjoint train/eval candidate sets."""
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    trial_id = 0

    # Suite 1: Sample-size sweep (128..16384) across N in {2,4,8,16}
    for n, topo, coupling, triple, kl, direction in product(
        args.agents_core, args.topologies, args.couplings, args.triple, args.kl, args.directions
    ):
        cell_rows, trial_id = _simulate_cell(
            rng,
            "sample_sweep",
            n,
            topo,
            coupling,
            triple,
            kl,
            direction,
            args.core_train_trials,
            args.core_eval_trials,
            args.samples,
            trial_id,
        )
        rows.extend(cell_rows)

    # Suite 2: Large teams (N in {32, 64}) across sample sizes
    for n, topo, coupling, triple, kl, direction in product(
        args.agents_large, args.topologies, args.couplings, args.triple, args.kl, args.directions
    ):
        cell_rows, trial_id = _simulate_cell(
            rng,
            "large_teams",
            n,
            topo,
            coupling,
            triple,
            kl,
            direction,
            args.large_train_trials,
            args.large_eval_trials,
            args.samples,
            trial_id,
        )
        rows.extend(cell_rows)

    # Suite 3: Expanded gradient-aligned overshoot replication with substantially more distinct candidates
    for n, topo, coupling, triple, kl in product(
        args.overshoot_agents, args.topologies, args.overshoot_couplings, args.triple, args.kl
    ):
        n_tr = args.overshoot_high_train if (n <= 4 and coupling >= 2.0 and kl >= 0.2) else args.overshoot_base_train
        n_ev = args.overshoot_high_eval if (n <= 4 and coupling >= 2.0 and kl >= 0.2) else args.overshoot_base_eval
        cell_rows, trial_id = _simulate_cell(
            rng,
            "gradient_overshoot",
            n,
            topo,
            coupling,
            triple,
            kl,
            "gradient",
            n_tr,
            n_ev,
            [args.overshoot_samples],
            trial_id,
        )
        rows.extend(cell_rows)

    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=None, help="JSON config file for PR #3 staged experiments")
    p.add_argument("--agents-core", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--agents-large", type=int, nargs="+", default=[32, 64])
    p.add_argument("--overshoot-agents", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--topologies", nargs="+", choices=["chain", "clusters", "dense"], default=["chain", "dense"])
    p.add_argument("--couplings", type=float, nargs="+", default=[0.0, 0.5, 2.0])
    p.add_argument("--overshoot-couplings", type=float, nargs="+", default=[0.5, 2.0])
    p.add_argument("--triple", type=float, nargs="+", default=[0.0, 1.0])
    p.add_argument("--kl", type=float, nargs="+", default=[0.05, 0.2])
    p.add_argument("--directions", nargs="+", choices=["random", "gradient"], default=["random", "gradient"])
    p.add_argument("--samples", type=int, nargs="+", default=[128, 512, 1024, 4096, 16384])
    p.add_argument("--overshoot-samples", type=int, default=1024)
    p.add_argument("--core-train-trials", type=int, default=4)
    p.add_argument("--core-eval-trials", type=int, default=4)
    p.add_argument("--large-train-trials", type=int, default=2)
    p.add_argument("--large-eval-trials", type=int, default=2)
    p.add_argument("--overshoot-base-train", type=int, default=10)
    p.add_argument("--overshoot-base-eval", type=int, default=10)
    p.add_argument("--overshoot-high-train", type=int, default=250)
    p.add_argument("--overshoot-high-eval", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("results/phase05"))
    return p


def main() -> None:
    p = build_arg_parser()
    args = p.parse_args()
    if args.config is not None:
        cfg = json.loads(args.config.read_text())
        if args.output != Path("results/phase05"):
            cfg["output"] = str(args.output)
        res = run_pr3_config(cfg)
        print(
            f"Wrote PR #3 suite '{cfg.get('name', 'custom')}' to {res['output']}: "
            f"{res['n_trial_rows']} trial rows ({res['n_candidates']} candidates), "
            f"{res['n_add_cov_rows']} add_cov rows, {res['n_bench_rows']} bench rows"
        )
        return
    rows = run_phase05(args)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "trials.csv", rows)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    n_cands = len({r["trial"] for r in rows})
    print(f"Wrote {len(rows)} batches across {n_cands} candidates to {args.output}")


if __name__ == "__main__":
    main()
