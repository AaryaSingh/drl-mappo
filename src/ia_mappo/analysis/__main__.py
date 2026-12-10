"""CLI entrypoint for `python -m ia_mappo.analysis`."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import run_analysis, run_pr3_all


def main() -> None:
    p = argparse.ArgumentParser(description="Run reproducible Phase 0, Phase 0.5, and PR #3 statistical analysis.")
    p.add_argument("--input", type=Path, default=Path("results/phase0"))
    p.add_argument("--phase05", type=Path, default=None, help="Optional Phase 0.5 directory with trials.csv")
    p.add_argument(
        "--pr3-suites",
        nargs="+",
        default=None,
        help="Optional PR #3 suite dirs as name=path pairs (e.g. sample_scaling=results/pr3_sample_scaling)",
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow PR #3 analysis to continue if some requested suite artifacts are missing (flagging them in report.md).",
    )
    p.add_argument("--output", type=Path, default=Path("results/phase0/analysis"))
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=1e-10)
    args = p.parse_args()
    if args.bootstrap < 0 or args.folds < 2 or args.tol < 0:
        p.error("invalid bootstrap, folds, or tol")
    if args.pr3_suites:
        suite_map: dict[str, Path] = {}
        for item in args.pr3_suites:
            if "=" not in item:
                p.error(f"Expected name=path for --pr3-suites, got '{item}'")
            name, path_str = item.split("=", 1)
            suite_map[name] = Path(path_str)
        res = run_pr3_all(
            suite_dirs=suite_map,
            output_dir=args.output,
            phase0_dir=args.input if (args.input / "trials.csv").is_file() else None,
            n_boot=args.bootstrap,
            seed=args.seed,
            tol=args.tol,
            allow_partial=args.allow_partial,
        )
        print(f"Wrote PR #3 analysis, {len(res['figures'])} figures (PDF+PNG), and report.md to {args.output}")
        return
    res = run_analysis(
        args.input,
        args.output,
        n_boot=args.bootstrap,
        n_folds=args.folds,
        seed=args.seed,
        tol=args.tol,
        phase05_dir=args.phase05,
    )
    print(f"Wrote analysis, {len(res['figures'])} figures (PDF+PNG), and report.md to {args.output}")


if __name__ == "__main__":
    main()
