"""PR #5 Sections E & F: Optimizer-dependent optimism scaling and zero-holdout optimism correction."""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np


def theoretical_fixed_precond_optimism(eta: float, p_diag_or_mat: np.ndarray, sigma_cov: np.ndarray, batch_size: int) -> float:
    """Exact linearized optimism E[optimism] = eta * trace(P @ Sigma) / B for fixed preconditioner P."""
    p = np.asarray(p_diag_or_mat, dtype=np.float64)
    s = np.asarray(sigma_cov, dtype=np.float64)
    if p.ndim == 1 and s.ndim == 1:
        tr = float(np.dot(p, s))
    else:
        p2 = np.diag(p) if p.ndim == 1 else p
        s2 = np.diag(s) if s.ndim == 1 else s
        tr = float(np.trace(p2 @ s2))
    return float(eta * tr / float(batch_size))


def theoretical_first_step_adam_optimism(eta: float, coord_sigma: np.ndarray, batch_size: int) -> float:
    """Exact first-step zero-moment Gaussian-noise Adam optimism: eta * sqrt(2/(pi*B)) * sum_j sigma_j."""
    sig = np.asarray(coord_sigma, dtype=np.float64)
    return float(eta * math.sqrt(2.0 / (math.pi * float(batch_size))) * float(np.sum(sig)))


def matrix_free_optimism_hat(
    cluster_grads: np.ndarray,
    eta: float,
    *,
    p_diag: np.ndarray | None = None,
    p_apply: Callable[[np.ndarray], np.ndarray] | None = None,
    n_proj: int | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Unbiased matrix-free cluster-gradient optimism estimator eta * trace(P @ Sigma_hat) / B (Section F).

    Never allocates a dense D x D covariance matrix. For P = I, uses exact:
        noise_trace = np.sum(centered**2) / (B - 1)
        optimism_hat = eta * noise_trace / B
    For general matrix-free operator P (or Rademacher projection), evaluates trace(P @ Sigma_hat)
    directly in O(B * D) or O(n_proj * B * D) memory/time.
    """
    cg = np.asarray(cluster_grads, dtype=np.float64)
    if cg.ndim != 2 or cg.shape[0] < 2:
        raise ValueError(f"Expected 2D cluster_grads with B >= 2, got {cg.shape}")
    b = cg.shape[0]
    g = cg.mean(axis=0)
    centered = cg - g

    if p_diag is None and p_apply is None and n_proj is None:
        noise_trace = float(np.sum(centered * centered) / float(b - 1))
        return float(eta * noise_trace / float(b))

    if p_diag is not None and p_apply is None and n_proj is None:
        pd = np.asarray(p_diag, dtype=np.float64)
        noise_trace = float(np.sum((centered * centered) * pd[None, :]) / float(b - 1))
        return float(eta * noise_trace / float(b))

    op = (lambda v: v * np.asarray(p_diag, dtype=np.float64)) if (p_apply is None and p_diag is not None) else (
        p_apply if p_apply is not None else (lambda v: v)
    )
    if n_proj is not None:
        r = rng if rng is not None else np.random.default_rng(0)
        z = r.choice([-1.0, 1.0], size=(int(n_proj), cg.shape[1]))  # (M, D)
        pz = np.stack([op(z[m]) for m in range(int(n_proj))], axis=0)
        # E_z[ (1/(B-1)) sum_b (c_b . z)(c_b . P z) ] = trace(P @ Sigma_hat)
        cz = centered @ z.T
        cpz = centered @ pz.T
        noise_trace = float(np.mean(np.sum(cz * cpz, axis=0)) / float(b - 1))
        return float(eta * noise_trace / float(b))

    # Exact matrix-free trace without D x D allocation: (1/(B-1)) sum_b c_b^T (P c_b)
    p_centered = np.stack([op(centered[i]) for i in range(b)], axis=0)
    noise_trace = float(np.sum(centered * p_centered) / float(b - 1))
    return float(eta * noise_trace / float(b))


def simulate_optimizer_optimism_scaling(
    *,
    batch_sizes: tuple[int, ...] = (16, 32, 64, 128, 256),
    dim: int = 16,
    eta: float = 0.02,
    snr_regime: str = "low",
    n_trials: int = 250,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare optimism scaling across SGD, fixed-P SGD, step-1 Adam, accumulated Adam, and multi-epoch PPO+Adam (Section E)."""
    rng = np.random.default_rng(seed)
    coord_sigma = np.linspace(0.5, 1.5, dim, dtype=np.float64)
    p_diag = np.linspace(0.6, 1.4, dim, dtype=np.float64)

    if snr_regime == "low":
        g_pop = np.zeros(dim, dtype=np.float64)
    elif snr_regime == "high":
        g_pop = np.full(dim, 1.5, dtype=np.float64)
    else:
        raise ValueError(f"Unknown snr_regime '{snr_regime}'")

    optimizers = ("sgd", "fixed_precond_sgd", "adam_first_step", "adam_accumulated", "multi_epoch_ppo_adam")
    rows: list[dict[str, Any]] = []
    log_b: dict[str, list[float]] = {o: [] for o in optimizers}
    log_opt: dict[str, list[float]] = {o: [] for o in optimizers}

    for b in batch_sizes:
        se_b = coord_sigma / math.sqrt(float(b))
        # Generate independent batch gradients g_emp ~ N(g_pop, diag(coord_sigma^2 / B))
        g_emp = g_pop[None, :] + rng.normal(0.0, se_b[None, :], size=(n_trials, dim))

        for opt in optimizers:
            if opt == "sgd":
                updates = eta * g_emp
                theory = theoretical_fixed_precond_optimism(eta, np.ones(dim), coord_sigma ** 2, b)
            elif opt == "fixed_precond_sgd":
                updates = eta * (g_emp * p_diag[None, :])
                theory = theoretical_fixed_precond_optimism(eta, p_diag, coord_sigma ** 2, b)
            elif opt == "adam_first_step":
                # Step 1 bias-corrected Adam with m0=0, v0=0, eps=1e-12
                m_hat = g_emp
                v_hat = g_emp * g_emp
                updates = eta * m_hat / (np.sqrt(v_hat) + 1e-12)
                theory = (
                    theoretical_first_step_adam_optimism(eta, coord_sigma, b)
                    if snr_regime == "low"
                    else float("nan")
                )
            elif opt == "adam_accumulated":
                # Warm-up 15 prior independent batches to build realistic (m, v) moments
                beta1, beta2, eps = 0.9, 0.999, 1e-8
                m = np.zeros((n_trials, dim), dtype=np.float64)
                v = np.zeros((n_trials, dim), dtype=np.float64)
                for step in range(1, 16):
                    g_prev = g_pop[None, :] + rng.normal(0.0, se_b[None, :], size=(n_trials, dim))
                    m = beta1 * m + (1.0 - beta1) * g_prev
                    v = beta2 * v + (1.0 - beta2) * (g_prev * g_prev)
                m = beta1 * m + (1.0 - beta1) * g_emp
                v = beta2 * v + (1.0 - beta2) * (g_emp * g_emp)
                m_hat = m / (1.0 - beta1 ** 16)
                v_hat = v / (1.0 - beta2 ** 16)
                updates = eta * m_hat / (np.sqrt(v_hat) + eps)
                theory = float("nan")
            else:
                # Multi-epoch (4 epochs) clipped nonlinear PPO proxy with Adam
                beta1, beta2, eps = 0.9, 0.999, 1e-8
                m = np.zeros((n_trials, dim), dtype=np.float64)
                v = np.zeros((n_trials, dim), dtype=np.float64)
                theta = np.zeros((n_trials, dim), dtype=np.float64)
                for ep in range(1, 5):
                    # Nonlinear ratio-clipping attenuation proxy as ||theta|| grows
                    clip_att = 1.0 / (1.0 + 0.5 * np.sum(theta * theta, axis=1, keepdims=True))
                    g_ep = g_emp * clip_att
                    m = beta1 * m + (1.0 - beta1) * g_ep
                    v = beta2 * v + (1.0 - beta2) * (g_ep * g_ep)
                    m_hat = m / (1.0 - beta1 ** ep)
                    v_hat = v / (1.0 - beta2 ** ep)
                    theta = theta + eta * m_hat / (np.sqrt(v_hat) + eps)
                updates = theta
                theory = float("nan")

            # Optimism = E[g_emp . update] - E[g_pop . update]
            opt_samples = np.sum((g_emp - g_pop[None, :]) * updates, axis=1)
            emp_mean = float(np.mean(opt_samples))
            emp_se = float(np.std(opt_samples, ddof=1) / math.sqrt(float(n_trials)))
            # General linearized identity check: trace(Cov(g_emp, update)) = sum_j Cov(g_j, u_j)
            cov_trace = float(
                np.sum(np.mean((g_emp - np.mean(g_emp, axis=0)) * (updates - np.mean(updates, axis=0)), axis=0))
            )
            rows.append({
                "optimizer": opt,
                "snr_regime": snr_regime,
                "dim": dim,
                "batch_size": int(b),
                "emp_optimism": emp_mean,
                "emp_optimism_se": emp_se,
                "theory_optimism": theory,
                "cov_identity_trace": cov_trace,
            })
            if emp_mean > 1e-12:
                log_b[opt].append(math.log(float(b)))
                log_opt[opt].append(math.log(emp_mean))

    exponents: dict[str, dict[str, float]] = {}
    for opt in optimizers:
        lb = np.asarray(log_b[opt], dtype=np.float64)
        lo = np.asarray(log_opt[opt], dtype=np.float64)
        if lb.size >= 2:
            slope, intercept = np.polyfit(lb, lo, 1)
            resid = lo - (slope * lb + intercept)
            ss_x = float(np.sum((lb - np.mean(lb)) ** 2))
            se_slope = float(np.sqrt(np.sum(resid ** 2) / max(1, lb.size - 2) / max(1e-12, ss_x)))
            exponents[opt] = {"exponent_alpha": float(-slope), "exponent_se": se_slope}
    return {"rows": rows, "exponents": exponents}


def evaluate_zero_holdout_correction(
    *,
    n_clusters: int = 64,
    dim: int = 16,
    eta: float = 0.02,
    n_candidates: int = 200,
    snr: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark uncorrected, analytical OC, held-out, and LOCO surrogates vs exact population & return (Section F).

    Strictly prevents OC from accessing population gradient, exact returns, or validation labels.
    """
    rng = np.random.default_rng(seed)
    coord_sigma = np.linspace(0.6, 1.4, dim, dtype=np.float64)
    g_pop_base = rng.normal(0.0, snr / math.sqrt(float(dim)), size=(n_candidates, dim))

    uncorr_scores = np.zeros(n_candidates, dtype=np.float64)
    oc_scores = np.zeros(n_candidates, dtype=np.float64)
    loco_scores = np.zeros(n_candidates, dtype=np.float64)
    ho_scores = np.zeros(n_candidates, dtype=np.float64)
    pop_scores = np.zeros(n_candidates, dtype=np.float64)
    true_returns = np.zeros(n_candidates, dtype=np.float64)
    true_opt_vals = np.zeros(n_candidates, dtype=np.float64)
    oc_hats = np.zeros(n_candidates, dtype=np.float64)

    for c in range(n_candidates):
        g_pop = g_pop_base[c]
        # Cluster gradients for training batch (B, D) and independent held-out batch (B, D)
        tr_grads = g_pop[None, :] + rng.normal(0.0, coord_sigma[None, :], size=(n_clusters, dim))
        ho_grads = g_pop[None, :] + rng.normal(0.0, coord_sigma[None, :], size=(n_clusters, dim))

        g_bar = tr_grads.mean(axis=0)
        delta = eta * g_bar  # Fixed P = I SGD step

        uncorr = float(np.dot(g_bar, delta))
        opt_hat = matrix_free_optimism_hat(tr_grads, eta)
        oc = uncorr - opt_hat

        # Leave-one-cluster-out (LOCO) small-system reference control: score cluster b using update from -b
        loco_vals = np.zeros(n_clusters, dtype=np.float64)
        sum_g = tr_grads.sum(axis=0)
        for b in range(n_clusters):
            g_minus_b = (sum_g - tr_grads[b]) / float(n_clusters - 1)
            loco_vals[b] = float(np.dot(tr_grads[b], eta * g_minus_b))
        loco = float(np.mean(loco_vals))

        ho = float(np.dot(ho_grads.mean(axis=0), delta))
        pop = float(np.dot(g_pop, delta))
        # Exact quadratic concave return J(theta + delta) - J(theta) = g_pop.delta - 0.5 * c_curv * ||delta||^2
        true_ret = pop - 0.25 * float(np.dot(delta, delta))

        uncorr_scores[c] = uncorr
        oc_scores[c] = oc
        loco_scores[c] = loco
        ho_scores[c] = ho
        pop_scores[c] = pop
        true_returns[c] = true_ret
        true_opt_vals[c] = uncorr - pop
        oc_hats[c] = opt_hat

    return {
        "n_candidates": n_candidates,
        "n_clusters": n_clusters,
        "true_mean_optimism": float(np.mean(true_opt_vals)),
        "mean_oc_hat": float(np.mean(oc_hats)),
        "oc_hat_mean_bias": float(np.mean(oc_hats) - np.mean(true_opt_vals)),
        "oc_hat_rmse": float(np.sqrt(np.mean((oc_hats - true_opt_vals) ** 2))),
        "rmse_vs_pop": {
            "uncorrected": float(np.sqrt(np.mean((uncorr_scores - pop_scores) ** 2))),
            "analytical_oc": float(np.sqrt(np.mean((oc_scores - pop_scores) ** 2))),
            "loco": float(np.sqrt(np.mean((loco_scores - pop_scores) ** 2))),
            "held_out": float(np.sqrt(np.mean((ho_scores - pop_scores) ** 2))),
        },
        "rmse_vs_return": {
            "uncorrected": float(np.sqrt(np.mean((uncorr_scores - true_returns) ** 2))),
            "analytical_oc": float(np.sqrt(np.mean((oc_scores - true_returns) ** 2))),
            "loco": float(np.sqrt(np.mean((loco_scores - true_returns) ** 2))),
            "held_out": float(np.sqrt(np.mean((ho_scores - true_returns) ** 2))),
            "exact_pop": float(np.sqrt(np.mean((pop_scores - true_returns) ** 2))),
        },
    }
