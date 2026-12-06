"""PR #5 Sections G, H, & I: Validation selectors, passive equal-budget comparison, CV-Refit, and research gates."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .multistep_mdp import (
    CooperativeMDP,
    enumerate_binary_actions,
    evaluate_policy_exact,
    make_cooperative_mdp,
)
from .pr5_diagnostics import evaluate_population_surrogate_ceiling
from .pr5_optimism import matrix_free_optimism_hat


def cluster_weighted_mean_se(
    values: np.ndarray,
    cluster_weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute ratio-estimator mean and SE for potentially unequal cluster lengths (Section G).

    Explicitly handles fewer than two independent clusters (`se = inf` when `B < 2`).
    """
    x = np.asarray(values, dtype=np.float64)
    b = x.size
    if b == 0:
        raise ValueError("values must be non-empty")
    if cluster_weights is None:
        mean_v = float(np.mean(x))
        se_v = float(np.std(x, ddof=1) / math.sqrt(float(b))) if b >= 2 else float("inf")
        return mean_v, se_v

    w = np.asarray(cluster_weights, dtype=np.float64)
    if w.shape != x.shape or np.any(w <= 0.0):
        raise ValueError(f"cluster_weights must be strictly positive with shape {x.shape}")
    w_norm = w / float(np.mean(w))
    mean_v = float(np.mean(w_norm * x))
    if b < 2:
        return mean_v, float("inf")
    pseudo = mean_v + w_norm * (x - mean_v)
    se_v = float(np.std(pseudo, ddof=1) / math.sqrt(float(b)))
    return mean_v, se_v


def _validate_selector_inputs(
    val_cluster_scores: np.ndarray,
    admissible: np.ndarray | list[bool],
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(val_cluster_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] < 1:
        raise ValueError(f"Expected 2D (K, B) val_cluster_scores, got {scores.shape}")
    adm = np.asarray(admissible, dtype=bool).copy()
    if adm.shape != (scores.shape[0],):
        raise ValueError(f"admissible shape {adm.shape} must match K={scores.shape[0]}")
    # Epoch 0 is always an admissible fallback
    adm[0] = True
    return scores, adm


def select_max_cum_val(
    val_cluster_scores: np.ndarray,
    admissible: np.ndarray | list[bool],
    *,
    cluster_weights: np.ndarray | None = None,
) -> int:
    """Select admissible candidate maximizing mean validation gain (Section G.1)."""
    scores, adm = _validate_selector_inputs(val_cluster_scores, admissible)
    best_k = 0
    best_m = -float("inf")
    for k in range(scores.shape[0]):
        if not adm[k]:
            continue
        m, _ = cluster_weighted_mean_se(scores[k], cluster_weights)
        if m > best_m:
            best_m = m
            best_k = k
    return int(best_k)


def select_max_ucb_val(
    val_cluster_scores: np.ndarray,
    admissible: np.ndarray | list[bool],
    *,
    c: float = 1.0,
    cluster_weights: np.ndarray | None = None,
) -> int:
    """Select admissible candidate maximizing uncertainty-penalized mean - c * SE (Section G.2)."""
    scores, adm = _validate_selector_inputs(val_cluster_scores, admissible)
    if scores.shape[1] < 2 and c > 0.0:
        return 0
    best_k = 0
    best_score = -float("inf")
    for k in range(scores.shape[0]):
        if not adm[k]:
            continue
        m, se = cluster_weighted_mean_se(scores[k], cluster_weights)
        pen = m - float(c) * se if math.isfinite(se) else (-float("inf") if c > 0.0 else m)
        if pen > best_score:
            best_score = pen
            best_k = k
    return int(best_k)


def select_paired_incumbent(
    val_cluster_scores: np.ndarray,
    admissible: np.ndarray | list[bool],
    *,
    c: float = 0.5,
    cluster_weights: np.ndarray | None = None,
) -> int:
    """Paired-incumbent replacement over admissible candidates with epoch-0 fallback (Section G.3)."""
    scores, adm = _validate_selector_inputs(val_cluster_scores, admissible)
    incumbent = 0
    if scores.shape[1] < 2 and c > 0.0:
        return 0
    for k in range(1, scores.shape[0]):
        if not adm[k]:
            continue
        diffs = scores[k] - scores[incumbent]
        delta, se = cluster_weighted_mean_se(diffs, cluster_weights)
        if c == 0.0:
            if delta > 0.0:
                incumbent = k
        elif math.isfinite(se) and delta > float(c) * se:
            incumbent = k
    return int(incumbent)


def simultaneous_cluster_bootstrap_bands(
    val_cluster_scores: np.ndarray,
    *,
    cluster_weights: np.ndarray | None = None,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, np.ndarray | float]:
    """Compute simultaneous sup-T cluster-bootstrap bands over a fixed candidate sequence (Section G)."""
    scores = np.asarray(val_cluster_scores, dtype=np.float64)
    k_cnt, b_cnt = scores.shape
    means = np.zeros(k_cnt, dtype=np.float64)
    ses = np.zeros(k_cnt, dtype=np.float64)
    for k in range(k_cnt):
        means[k], ses[k] = cluster_weighted_mean_se(scores[k], cluster_weights)
    if b_cnt < 2:
        return {"means": means, "ses": ses, "crit_t": float("inf"), "lo": means - np.inf, "hi": means + np.inf}

    w = np.ones(b_cnt, dtype=np.float64) if cluster_weights is None else (
        np.asarray(cluster_weights, dtype=np.float64) / float(np.mean(cluster_weights))
    )
    rng = np.random.default_rng(seed)
    sup_t = np.zeros(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        idx = rng.integers(0, b_cnt, size=b_cnt)
        w_b = w[idx]
        w_b = w_b / np.maximum(np.mean(w_b), 1e-12)
        m_b = np.mean(scores[:, idx] * w_b[None, :], axis=1)
        t_b = np.abs(m_b - means) / np.maximum(ses, 1e-12)
        sup_t[b_idx] = float(np.max(t_b))
    crit = float(np.quantile(sup_t, 1.0 - alpha))
    return {"means": means, "ses": ses, "crit_t": crit, "lo": means - crit * ses, "hi": means + crit * ses}


def _sample_trajectories(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    n_trajs: int,
    rng: np.random.Generator,
    *,
    v_frozen: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (states, actions, frozen_adv) trajectories from p_old."""
    bits = enumerate_binary_actions(mdp.n_agents)
    states = np.zeros((n_trajs, mdp.horizon), dtype=np.int64)
    actions = np.zeros((n_trajs, mdp.horizon, mdp.n_agents), dtype=np.int64)
    rewards = np.zeros((n_trajs, mdp.horizon), dtype=np.float64)

    for b in range(n_trajs):
        s = int(rng.choice(mdp.n_states, p=mdp.rho0))
        for t in range(mdp.horizon):
            states[b, t] = s
            a_bits = (rng.random(mdp.n_agents) < p_old[s]).astype(np.int64)
            actions[b, t] = a_bits
            a_idx = int(np.sum(a_bits * (1 << np.arange(mdp.n_agents - 1, -1, -1))))
            rewards[b, t] = mdp.rewards[s, a_idx]
            s = int(rng.choice(mdp.n_states, p=mdp.transitions[s, a_idx]))

    adv = np.zeros((n_trajs, mdp.horizon), dtype=np.float64)
    for t in range(mdp.horizon):
        v_cur = v_frozen[t, states[:, t]]
        v_nxt = v_frozen[t + 1, states[:, t + 1]] if (t + 1 < mdp.horizon) else 0.0
        adv[:, t] = rewards[:, t] + mdp.gamma * v_nxt - v_cur
    return states, actions, adv


def _trajectory_cluster_grads_and_scores(
    mdp: CooperativeMDP,
    trajs: tuple[np.ndarray, np.ndarray, np.ndarray],
    theta_old: np.ndarray,
    theta_cand: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-trajectory surrogate scores, cluster gradients at theta_cand, and KL."""
    states, actions, adv = trajs
    b_cnt, horizon = states.shape
    discounts = np.power(mdp.gamma, np.arange(horizon, dtype=np.float64))

    p_old = 1.0 / (1.0 + np.exp(-np.clip(theta_old, -12.0, 12.0)))
    p_cand = 1.0 / (1.0 + np.exp(-np.clip(theta_cand, -12.0, 12.0)))

    scores = np.zeros(b_cnt, dtype=np.float64)
    grads = np.zeros((b_cnt, theta_old.size), dtype=np.float64)
    kl_vals = np.zeros(b_cnt, dtype=np.float64)

    for b in range(b_cnt):
        grad_b = np.zeros_like(theta_old)
        sc_b = 0.0
        kl_b = 0.0
        for t in range(horizon):
            s = states[b, t]
            a_vec = actions[b, t]
            pi = np.where(a_vec == 1, p_old[s], 1.0 - p_old[s])
            qi = np.where(a_vec == 1, p_cand[s], 1.0 - p_cand[s])
            r_vec = qi / np.maximum(pi, 1e-12)
            sc_b += discounts[t] * adv[b, t] * float(np.sum(r_vec - 1.0))
            sign = np.where(a_vec == 1, 1.0, -1.0)
            grad_b[s] += discounts[t] * adv[b, t] * r_vec * sign * np.where(a_vec == 1, 1.0 - p_cand[s], p_cand[s])
            kl_b += float(np.sum(
                p_old[s] * np.log(np.maximum(p_old[s], 1e-12) / np.maximum(p_cand[s], 1e-12))
                + (1.0 - p_old[s]) * np.log(np.maximum(1.0 - p_old[s], 1e-12) / np.maximum(1.0 - p_cand[s], 1e-12))
            ))
        scores[b] = sc_b
        grads[b] = grad_b.reshape(-1)
        kl_vals[b] = kl_b / float(horizon)
    return scores, grads, kl_vals


def _run_adam_epochs(
    mdp: CooperativeMDP,
    theta_init: np.ndarray,
    trajs: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    n_epochs: int,
    lr: float,
    kl_safeguard: float = 0.15,
) -> tuple[list[np.ndarray], list[np.ndarray], list[bool]]:
    """Run deterministic Adam optimization sequence from restored initial actor + zero Adam moments (passive)."""
    theta = theta_init.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    thetas = [theta.copy()]
    tr_grads_seq: list[np.ndarray] = []
    admissible = [True]

    # Epoch 0 cluster grads for completeness
    _, g0, _ = _trajectory_cluster_grads_and_scores(mdp, trajs, theta_init, theta_init)
    tr_grads_seq.append(g0)

    for ep in range(1, n_epochs + 1):
        _, cg, kl_v = _trajectory_cluster_grads_and_scores(mdp, trajs, theta_init, theta)
        g_mean = cg.mean(axis=0).reshape(theta.shape)
        m = beta1 * m + (1.0 - beta1) * g_mean
        v = beta2 * v + (1.0 - beta2) * (g_mean * g_mean)
        m_hat = m / (1.0 - beta1 ** ep)
        v_hat = v / (1.0 - beta2 ** ep)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + eps)
        thetas.append(theta.copy())
        tr_grads_seq.append(cg)
        _, _, kl_new = _trajectory_cluster_grads_and_scores(mdp, trajs, theta_init, theta)
        admissible.append(bool(np.mean(kl_new) <= kl_safeguard))
    return thetas, tr_grads_seq, admissible


def run_equal_budget_passive_comparison(
    *,
    n_seeds: int = 8,
    total_trajs: int = 48,
    holdout_frac: float = 0.25,
    n_epochs: int = 6,
    lr: float = 0.08,
    paired_c: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare standard, reduced-data, GA-MAPPO holdout, OC-MAPPO, and retrospective CV-Refit at equal budget (Section H)."""
    b_val = max(4, int(round(total_trajs * holdout_frac)))
    b_train = total_trajs - b_val
    rows: list[dict[str, Any]] = []

    for s in range(n_seeds):
        rng = np.random.default_rng(seed + 100 * s)
        mdp = make_cooperative_mdp(
            n_agents=3, n_states=3, horizon=4, gamma=0.95,
            transition_dependence=0.25, reward_coupling=0.25, triple_coupling=0.0,
            rng=rng, transition_mode="directional_chain",
        )
        theta0 = rng.normal(0.0, 0.4, size=(mdp.n_states, mdp.n_agents))
        p0 = 1.0 / (1.0 + np.exp(-theta0))
        eval0 = evaluate_policy_exact(mdp, p0)
        # Imperfect frozen critic (matches frozen diagnostic assumption)
        v_frozen = eval0.v + rng.normal(0.0, 0.2, size=eval0.v.shape)

        full_trajs = _sample_trajectories(mdp, p0, total_trajs, rng, v_frozen=v_frozen)
        sub_trajs = (full_trajs[0][:b_train], full_trajs[1][:b_train], full_trajs[2][:b_train])
        val_trajs = (full_trajs[0][b_train:], full_trajs[1][b_train:], full_trajs[2][b_train:])

        # Route 1 & 4: Full-data trajectory sequence (used by standard_mappo & oc_mappo)
        thetas_full, grads_full, adm_full = _run_adam_epochs(mdp, theta0, full_trajs, n_epochs=n_epochs, lr=lr)
        # Route 2 & 3: Reduced-data actor sequence (never touched by val_trajs)
        thetas_sub, _, adm_sub = _run_adam_epochs(mdp, theta0, sub_trajs, n_epochs=n_epochs, lr=lr)

        # Validation scores for thetas_sub
        val_mat = np.stack([
            _trajectory_cluster_grads_and_scores(mdp, val_trajs, theta0, th)[0] for th in thetas_sub
        ], axis=0)
        k_ga = select_paired_incumbent(val_mat, adm_sub, c=paired_c)

        # OC-MAPPO scores on thetas_full (zero holdout!)
        oc_scores = []
        for k, th in enumerate(thetas_full):
            if not adm_full[k]:
                oc_scores.append(-float("inf"))
                continue
            sc_k, gr_k, _ = _trajectory_cluster_grads_and_scores(mdp, full_trajs, theta0, th)
            opt_hat = matrix_free_optimism_hat(gr_k, lr * float(max(1, k)))
            oc_scores.append(float(np.mean(sc_k)) - opt_hat)
        k_oc = int(np.argmax(oc_scores))

        # Route 5: CV-Refit restores initial actor + optimizer state and refits k_ga epochs on full_trajs
        p_std = 1.0 / (1.0 + np.exp(-thetas_full[-1]))
        p_red = 1.0 / (1.0 + np.exp(-thetas_sub[-1]))
        p_ga = 1.0 / (1.0 + np.exp(-thetas_sub[k_ga]))
        p_oc = 1.0 / (1.0 + np.exp(-thetas_full[k_oc]))
        p_cv_refit = 1.0 / (1.0 + np.exp(-thetas_full[k_ga]))  # Exact same restored initial state & full-data Adam!

        dj = lambda p: float(evaluate_policy_exact(mdp, p).j - eval0.j)
        oracle_dj = max(dj(1.0 / (1.0 + np.exp(-th))) for th in thetas_full)

        rows.append({
            "seed": s,
            "k_ga": k_ga,
            "k_oc": k_oc,
            "dj_standard_mappo": dj(p_std),
            "dj_reduced_data_mappo": dj(p_red),
            "dj_ga_mappo_holdout": dj(p_ga),
            "dj_oc_mappo": dj(p_oc),
            "dj_cv_refit_mappo": dj(p_cv_refit),
            "dj_oracle_full": oracle_dj,
        })

    routes = ("standard_mappo", "reduced_data_mappo", "ga_mappo_holdout", "oc_mappo", "cv_refit_mappo")
    summary = {
        r: {
            "mean_dj": float(np.mean([row[f"dj_{r}"] for row in rows])),
            "mean_regret": float(np.mean([row["dj_oracle_full"] - row[f"dj_{r}"] for row in rows])),
        }
        for r in routes
    }
    return {"rows": rows, "summary": summary, "total_trajs": total_trajs, "b_train": b_train, "b_val": b_val}


def run_pr5_amendments_suite(output_dir: Path, *, seed: int = 0) -> dict[str, Any]:
    """Run Section I dev/confirmatory evaluation across Sections A-H and write summary & report."""
    from .pr5_covariance import compare_shared_vs_independent_actors, verify_shared_reward_covariance_enumeration
    from .pr5_diagnostics import categorical_kl_and_chi2_exact, sample_ratio_diagnostics
    from .pr5_optimism import evaluate_zero_holdout_correction, simulate_optimizer_optimism_scaling

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Section A Ceiling
    mdp = make_cooperative_mdp(
        n_agents=3, n_states=3, horizon=4, gamma=0.95,
        transition_dependence=0.25, reward_coupling=0.25, triple_coupling=0.0,
        rng=rng, transition_mode="directional_chain",
    )
    theta0 = rng.normal(0.0, 0.3, size=(mdp.n_states, mdp.n_agents))
    p0 = 1.0 / (1.0 + np.exp(-theta0))
    eval0 = evaluate_policy_exact(mdp, p0)
    v_fr = eval0.v + rng.normal(0.0, 0.15, size=eval0.v.shape)
    tr_t = _sample_trajectories(mdp, p0, 32, rng, v_frozen=v_fr)
    va_t = _sample_trajectories(mdp, p0, 32, rng, v_frozen=v_fr)
    th_seq, _, _ = _run_adam_epochs(mdp, theta0, tr_t, n_epochs=5, lr=0.08)
    cands = [1.0 / (1.0 + np.exp(-th)) for th in th_seq]
    ceil = evaluate_population_surrogate_ceiling(mdp, p0, cands, v_frozen=v_fr, train_trajs=tr_t, val_trajs=va_t)

    # 2. Section B KL/ratio check
    kl_ex = categorical_kl_and_chi2_exact(p0, cands[-1])
    samp_r = sample_ratio_diagnostics(np.exp(rng.normal(0.0, 0.2, size=256)))

    # 3. Section C & D Covariance
    cov_aligned = verify_shared_reward_covariance_enumeration(regime="aligned", n_agents=3, n_states=3, seed=seed)
    cov_opp = verify_shared_reward_covariance_enumeration(regime="opposing", n_agents=3, n_states=1, seed=seed)
    actor_cmp = compare_shared_vs_independent_actors(n_agents=4, regime="aligned", seed=seed)

    # 4. Section E & F Optimism & OC
    opt_low = simulate_optimizer_optimism_scaling(snr_regime="low", n_trials=150, seed=seed)
    oc_res = evaluate_zero_holdout_correction(n_clusters=64, dim=16, n_candidates=120, seed=seed)

    # 5. Section G/H/I Dev tune c in {0, 0.5, 1.0}, then Confirmatory test on held-out seeds
    dev_scores = {
        c: run_equal_budget_passive_comparison(n_seeds=6, paired_c=c, seed=seed + 1000)["summary"]["ga_mappo_holdout"]["mean_dj"]
        for c in (0.0, 0.5, 1.0)
    }
    best_c = max((0.0, 0.5, 1.0), key=lambda c: dev_scores[c])
    conf = run_equal_budget_passive_comparison(n_seeds=10, paired_c=best_c, seed=seed + 5000)

    gates = {
        "Q1_pop_surrogate_ceiling_regret": ceil.regrets["g1_exact_pop"],
        "Q2_sgd_exponent": opt_low["exponents"]["sgd"]["exponent_alpha"],
        "Q3_cov_outer_err": max(cov_aligned["outer_identity_max_err"], cov_opp["outer_identity_max_err"]),
        "Q4_law_of_total_cov_residual": cov_aligned["law_of_total_cov_residual"],
        "Q5_ind_off_diag_contrib": actor_cmp["ind_off_diag_block_contribution"],
        "Q6_adam_first_step_exponent": opt_low["exponents"]["adam_first_step"]["exponent_alpha"],
        "Q7_oc_rmse_vs_pop": oc_res["rmse_vs_pop"]["analytical_oc"],
        "Q7_uncorr_rmse_vs_pop": oc_res["rmse_vs_pop"]["uncorrected"],
        "Q8_conf_oc_regret": conf["summary"]["oc_mappo"]["mean_regret"],
        "Q8_conf_std_regret": conf["summary"]["standard_mappo"]["mean_regret"],
        "Q9_dev_best_c": best_c,
        "Q10_conf_holdout_dj": conf["summary"]["ga_mappo_holdout"]["mean_dj"],
        "Q10_conf_oc_dj": conf["summary"]["oc_mappo"]["mean_dj"],
        "Q10_conf_cv_refit_dj": conf["summary"]["cv_refit_mappo"]["mean_dj"],
    }

    summary = {
        "gates": gates,
        "ceiling_regrets": ceil.regrets,
        "kl_example": kl_ex,
        "sample_ratio_example": samp_r,
        "oc_benchmark": oc_res,
        "dev_c_scores": {str(k): v for k, v in dev_scores.items()},
        "confirmatory_summary": conf["summary"],
    }
    (output_dir / "pr5_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# GA-MAPPO PR #5 Passive Amendments Report",
        "",
        "## Research Gates Summary (Confirmatory Seeds)",
        "",
        f"- **Q1 Population ceiling regret (`g1_exact_pop`)**: `{gates['Q1_pop_surrogate_ceiling_regret']:.6f}` (train regret: `{ceil.regrets['g1_train']:.6f}`)",
        f"- **Q2 Fixed-P SGD optimism batch exponent**: `{gates['Q2_sgd_exponent']:.3f}` (expected `~1.0`)",
        f"- **Q3 Additive shared-reward Cov outer-product max error**: `{gates['Q3_cov_outer_err']:.3e}`",
        f"- **Q4 Law of total covariance residual**: `{gates['Q4_law_of_total_cov_residual']:.3e}`",
        f"- **Q5 Independent-actor off-diagonal block contribution**: `{gates['Q5_ind_off_diag_contrib']:.3e}`",
        f"- **Q6 Step-1 Adam optimism batch exponent**: `{gates['Q6_adam_first_step_exponent']:.3f}` (expected `~0.5`)",
        f"- **Q7 Zero-holdout OC RMSE vs population**: `{gates['Q7_oc_rmse_vs_pop']:.6f}` (uncorrected: `{gates['Q7_uncorr_rmse_vs_pop']:.6f}`)",
        f"- **Q8 Confirmatory OC vs Standard regret**: `OC={gates['Q8_conf_oc_regret']:.6f}` vs `Std={gates['Q8_conf_std_regret']:.6f}`",
        f"- **Q9 Dev-selected paired incumbent `c`**: `{best_c}`",
        f"- **Q10 Confirmatory equal-budget mean ΔJ**: `holdout={gates['Q10_conf_holdout_dj']:.6f}`, `OC={gates['Q10_conf_oc_dj']:.6f}`, `CV-Refit={gates['Q10_conf_cv_refit_dj']:.6f}`",
        "",
    ]
    (output_dir / "pr5_report.md").write_text("\n".join(lines))
    return {"summary": summary, "report_path": str(output_dir / "pr5_report.md")}
