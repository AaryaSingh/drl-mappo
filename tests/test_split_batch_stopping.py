from __future__ import annotations

from pathlib import Path

import numpy as np

from ia_mappo.multistep_mdp import evaluate_policy_exact, make_cooperative_mdp
from ia_mappo.multistep_temporal import sample_old_trajectories, trajectory_advantages
from ia_mappo.split_batch_stopping import (
    METHODS,
    PRESETS,
    _logit,
    _select_epoch_early_stop,
    _select_epoch_kl,
    _select_epoch_peak,
    _sigmoid,
    clipped_surrogate_gradient,
    evaluate_batch_surrogates,
    run_split_stopping,
    summarize_split_stopping,
)


def test_clipped_surrogate_gradient_matches_finite_diff() -> None:
    rng = np.random.default_rng(123)
    mdp = make_cooperative_mdp(
        n_agents=3, n_states=4, horizon=8, gamma=0.95, transition_dependence=0.5,
        reward_coupling=1.0, triple_coupling=0.0, rng=rng, transition_mode="directional_chain",
    )
    p_old = rng.uniform(0.25, 0.75, size=(4, 3))
    eval_old = evaluate_policy_exact(mdp, p_old)
    states, actions = sample_old_trajectories(mdp, p_old, 32, rng)
    adv = trajectory_advantages(mdp, eval_old, states, actions, "mc")

    # Small perturbation away from clipping boundaries (eps = 0.5) so objective is smooth.
    theta = _logit(p_old) + rng.normal(scale=0.05, size=p_old.shape)
    p_now = _sigmoid(theta)
    clip_eps = 0.5
    grad = clipped_surrogate_gradient(mdp, eval_old, p_old, p_now, states, actions, adv, clip_eps)

    adv_norm = (adv - float(np.mean(adv))) / (float(np.std(adv)) + 1e-8)
    eps_fd = 1e-6
    fd = np.zeros_like(grad)
    for s in range(4):
        for i in range(3):
            t_p = theta.copy()
            t_m = theta.copy()
            t_p[s, i] += eps_fd
            t_m[s, i] -= eps_fd
            _, lp, _ = evaluate_batch_surrogates(mdp, eval_old, p_old, _sigmoid(t_p), states, actions, adv_norm, clip_eps)
            _, lm, _ = evaluate_batch_surrogates(mdp, eval_old, p_old, _sigmoid(t_m), states, actions, adv_norm, clip_eps)
            fd[s, i] = (lp - lm) / (2.0 * eps_fd)

    assert np.allclose(grad, fd, atol=1e-5, rtol=1e-4)


def test_evaluate_batch_surrogates_zero_at_p_old() -> None:
    rng = np.random.default_rng(7)
    mdp = make_cooperative_mdp(
        n_agents=3, n_states=4, horizon=6, gamma=0.95, transition_dependence=0.5,
        reward_coupling=0.0, triple_coupling=0.0, rng=rng, transition_mode="random_softmax",
    )
    p_old = rng.uniform(0.2, 0.8, size=(4, 3))
    eval_old = evaluate_policy_exact(mdp, p_old)
    states, actions = sample_old_trajectories(mdp, p_old, 16, rng)
    adv = trajectory_advantages(mdp, eval_old, states, actions, "exact")
    g1, lc, kl = evaluate_batch_surrogates(mdp, eval_old, p_old, p_old, states, actions, adv, 0.2)
    assert abs(g1) < 1e-12
    assert abs(lc) < 1e-12
    assert abs(kl) < 1e-12


def test_epoch_selectors() -> None:
    assert _select_epoch_peak(np.array([0.0, 0.2, 0.5, 0.4])) == 2
    assert _select_epoch_peak(np.array([0.0, -0.1, -0.2])) == 0
    assert _select_epoch_early_stop(np.array([0.0, 0.2, 0.5, 0.4, 0.9])) == 2
    assert _select_epoch_early_stop(np.array([0.0, -0.05, 0.3])) == 0
    assert _select_epoch_kl(np.array([0.0, 0.01, 0.025, 0.04]), 0.03) == 2
    assert _select_epoch_kl(np.array([0.0, 0.05, 0.10]), 0.03) == 0


def test_smoke_run_and_aggregate(tmp_path: Path) -> None:
    for s in (0, 1):
        meta = run_split_stopping(
            tmp_path / f"seed_{s}",
            seed=s,
            config=PRESETS["smoke"],
            code_version="test",
        )
        assert meta["n_rows"] > 0
        arr = np.load(tmp_path / f"seed_{s}" / "trials.npz", allow_pickle=False)
        assert tuple(arr["methods"].tolist()) == METHODS
        assert np.all(np.isfinite(arr["delta_j"]))
        # oracle_best_full must be >= fixed_e4, fixed_e8, fixed_e16 on every row.
        idx_best = METHODS.index("oracle_best_full")
        for m in ("fixed_e4", "fixed_e8", "fixed_e16"):
            assert np.all(arr["delta_j"][:, idx_best] >= arr["delta_j"][:, METHODS.index(m)] - 1e-12)

    res = summarize_split_stopping(tmp_path, tmp_path / "analysis", n_boot=20, seed=0)
    assert res["n_seeds"] == 2
    assert (tmp_path / "analysis" / "split_stopping_summary.csv").exists()
    report = (tmp_path / "analysis" / "split_stopping_report.md").read_text()
    assert "Pre-specified Gate Summary" in report
