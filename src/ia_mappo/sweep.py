"""Reproducible CPU sweep with exact oracle and independent MC batches."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np

from .estimators import ratio_terms
from .games import make_game
from .policies import matched_candidate, team_kl, log_probs

METHODS = ("g1", "g2", "joint_is")
KEYS = ("agents", "topology", "coupling", "triple", "kl_target", "direction")


def run(args):
    rng = np.random.default_rng(args.seed)
    rows = []
    trial_id = 0
    for n, topo, coupling, triple, kl, direction in product(
            args.agents, args.topologies, args.couplings, args.triple,
            args.kl, args.directions):
        for _ in range(args.trials):
            game = make_game(n, topo, coupling, triple, rng)
            old = rng.uniform(0.15, 0.85, size=n)
            if direction == "gradient":
                delta = game.gradient(old) * old * (1-old)
                # Degenerate zero gradients are possible in constructed games.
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
            for rep in range(args.repeats):
                actions = rng.random((args.samples, n)) < old
                adv = game.reward(actions) - game.expected(old)
                terms = ratio_terms(log_probs(actions, old), log_probs(actions, new), adv)
                row = dict(zip(KEYS, (n, topo, coupling, triple, kl, direction)))
                row.update(trial=trial_id, replicate=rep, team_kl=actual_kl,
                           true_gain=gain, oracle_g1=orders[1],
                           oracle_pair=orders[2], oracle_g2=orders[1:3].sum(),
                           oracle_remainder=orders[3])
                for method, values in terms.items():
                    row[method] = float(np.mean(values))
                    row[method + "_se"] = float(np.std(values, ddof=1) / np.sqrt(args.samples))
                rows.append(row)
            trial_id += 1
    return rows


def summarize(rows, tol):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in KEYS), []).append(r)
    out = []
    for key, group in groups.items():
        true = np.array([r["true_gain"] for r in group])
        harmful = true < -tol
        beneficial = true > tol
        decisive = harmful | beneficial
        for method in (*METHODS, "oracle_g1", "oracle_g2"):
            pred = np.array([r[method] for r in group])
            error = pred - true
            accept = pred >= -tol
            out.append(dict(zip(KEYS, key)) | {
                "method": method, "n_candidates": len({r["trial"] for r in group}),
                "n_batches": len(group), "harmful_batches": int(harmful.sum()),
                "beneficial_batches": int(beneficial.sum()),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "bias": float(np.mean(error)),
                "mae": float(np.mean(np.abs(error))),
                "sign_error": float(np.mean((accept != beneficial)[decisive])) if decisive.any() else None,
                "false_accept_rate": float(np.mean(accept[harmful])) if harmful.any() else None,
                "false_reject_rate": float(np.mean(~accept[beneficial])) if beneficial.any() else None,
                "mean_sampling_se": float(np.mean([r[method+"_se"] for r in group])) if method in METHODS else None,
                "accept_rate": float(np.mean(accept)),
            })
    return out


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agents", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--topologies", nargs="+", choices=["chain", "clusters", "dense"], default=["chain", "dense"])
    p.add_argument("--couplings", type=float, nargs="+", default=[0., 0.5, 2.])
    p.add_argument("--triple", type=float, nargs="+", default=[0., 1.])
    p.add_argument("--kl", type=float, nargs="+", default=[0.01, 0.05, 0.2])
    p.add_argument("--directions", nargs="+", choices=["random", "gradient"], default=["random", "gradient"])
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=1e-10)
    p.add_argument("--output", type=Path, default=Path("results/phase0"))
    args = p.parse_args()
    if (min(args.agents) < 2 or args.trials < 1 or args.samples < 2 or args.repeats < 1
            or min(args.couplings + args.triple + args.kl + [args.tol]) < 0):
        p.error("invalid sweep configuration")
    rows = run(args)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "trials.csv", rows)
    write_csv(args.output / "summary.csv", summarize(rows, args.tol))
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    print(f"Wrote {len(rows)} batches to {args.output}")


if __name__ == "__main__":
    main()
