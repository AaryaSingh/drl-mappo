"""PR #3 staged experimental suite runner: adaptive shrinkage, covariance, cross-fitting, normalization, and scaling."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from .analysis.data import write_csv
from .crossfit import (
    adaptive_bootstrap_se,
    crossfit_from_split_moments,
    crossfit_shrinkage,
)
from .estimators import ratio_terms
from .games import Game, make_game
from .moments import (
    BatchMoments,
    additive_covariance,
    batch_moments,
    bernoulli_chi_squared,
    higher_order_exp_bound,
    joint_is_diagnostics,
    ratio_moments_recurrence,
    spin_to_action_weights,
)
from .normalization import (
    ZeroVarianceGameError,
    exact_orders_general,
    game_moments_old,
    make_higher_order_game,
    normalize_game_unit_variance,
)
from .policies import log_probs, matched_candidate, team_kl
from .shrinkage import (
    oracle_lambda_population,
    predict_practical_shrinkage,
)


def fast_game_reward(game: Game, actions: np.ndarray) -> np.ndarray:
    """Vectorized multilinear spin evaluation matching Game.reward cleanly for large N."""
    act = np.asarray(actions)
    if act.shape[-1] != game.n:
        raise ValueError("incorrect agent axis")
    s = 2.0 * act - 1.0
    if len(game.terms) <= 64:
        return game.reward(act)

    out = np.zeros(act.shape[:-1], dtype=np.float64)
    by_order: dict[int, list[tuple[tuple[int, ...], float]]] = {}
    for ids, w in game.terms:
        by_order.setdefault(len(ids), []).append((ids, float(w)))

    for order, items in by_order.items():
        weights = np.array([w for _, w in items], dtype=np.float64)
        if order == 0:
            out += float(np.sum(weights))
        elif order == 1:
            idx = np.array([ids[0] for ids, _ in items], dtype=np.int64)
            out += s[..., idx] @ weights
        elif order == 2:
            i0 = np.array([ids[0] for ids, _ in items], dtype=np.int64)
            i1 = np.array([ids[1] for ids, _ in items], dtype=np.int64)
            out += (s[..., i0] * s[..., i1]) @ weights
        else:
            for ids, w in items:
                out += w * np.prod(s[..., list(ids)], axis=-1)
    return out


def _game_orders_and_expected(game: Game, p: np.ndarray) -> float:
    m = 2.0 * np.asarray(p, dtype=np.float64) - 1.0
    if len(game.terms) <= 128:
        return game.expected(p)
    total = 0.0
    by_order: dict[int, list[tuple[tuple[int, ...], float]]] = {}
    for ids, w in game.terms:
        by_order.setdefault(len(ids), []).append((ids, float(w)))
    for order, items in by_order.items():
        weights = np.array([w for _, w in items], dtype=np.float64)
        if order == 0:
            total += float(np.sum(weights))
        elif order == 1:
            idx = np.array([ids[0] for ids, _ in items], dtype=np.int64)
            total += float(m[idx] @ weights)
        elif order == 2:
            i0 = np.array([ids[0] for ids, _ in items], dtype=np.int64)
            i1 = np.array([ids[1] for ids, _ in items], dtype=np.int64)
            total += float((m[i0] * m[i1]) @ weights)
        else:
            for ids, w in items:
                total += w * float(np.prod(m[list(ids)]))
    return float(total)


def _fast_ratio_batch(
    old_p: np.ndarray,
    new_p: np.ndarray,
    adv: np.ndarray,
    actions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-transition X=A*U1, Y=A*U2 plus logp arrays cleanly."""
    old_lp = log_probs(actions, old_p)
    new_lp = log_probs(actions, new_p)
    log_r = new_lp - old_lp
    with np.errstate(over="raise", invalid="raise"):
        u = np.expm1(log_r)
        prefix = np.cumsum(u, axis=-1)[..., :-1]
        x = adv * np.sum(u, axis=-1)
        y = adv * np.sum(prefix * u[..., 1:], axis=-1)
    return x, y, old_lp, new_lp


def _per_agent_kl(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    return old * (np.log(old) - np.log(new)) + (1.0 - old) * (np.log1p(-old) - np.log1p(-new))


def _evaluate_candidate(
    *,
    suite: str,
    split: str,
    trial_id: int,
    group_id: int,
    base_game: Game,
    old_p: np.ndarray,
    new_p: np.ndarray,
    topology: str,
    coupling: float,
    triple: float,
    fourway: float,
    kl_target: float,
    kl_regime: str,
    alpha_kl_scale: float,
    reference_n: int,
    reference_kl: float,
    direction: str,
    norm_mode: str,
    samples_list: list[int],
    repeats: int,
    ref_oracle_samples: int,
    mc_rng: np.random.Generator,
    ref_rng: np.random.Generator,
    boot_rng: np.random.Generator,
    n_trans_boot: int,
    tol: float,
    unequal_frac_a: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a candidate across normalization, reference moments, and nested sample budgets."""
    n = base_game.n
    if norm_mode == "unit_var":
        game, raw_moms, ok_var = normalize_game_unit_variance(base_game, old_p, allow_zero_variance=True)
        if not ok_var:
            raise ZeroVarianceGameError(f"Zero-variance game in suite={suite}, trial={trial_id}")
        scaled_moms = game_moments_old(game, old_p)
    elif norm_mode == "coeff":
        game = base_game
        raw_moms = game_moments_old(base_game, old_p)
        scaled_moms = raw_moms
    else:
        raise ValueError(f"Unknown norm_mode '{norm_mode}'")

    actual_kl = team_kl(old_p, new_p)
    agent_kls = _per_agent_kl(old_p, new_p)
    mean_kl = float(np.mean(agent_kls))
    max_kl = float(np.max(agent_kls))
    std_kl = float(np.std(agent_kls, ddof=0))
    cv_kl = float(std_kl / mean_kl) if mean_kl > 1e-18 else 0.0

    exp_old = _game_orders_and_expected(game, old_p)
    exp_new = _game_orders_and_expected(game, new_p)
    gain = float(exp_new - exp_old)
    orders = exact_orders_general(game, old_p, new_p)
    oracle_g1 = float(orders[1])
    oracle_pair = float(orders[2])
    oracle_g2 = oracle_g1 + oracle_pair
    oracle_rem = float(np.sum(orders[3:]))
    if not np.isclose(gain, float(np.sum(orders[1:])), atol=1e-9, rtol=1e-9):
        raise AssertionError("Oracle polynomial expansion mismatch")

    chi2 = bernoulli_chi_squared(old_p, new_p)
    chi2_sum, ratio_var_pair, ratio_higher = ratio_moments_recurrence(chi2)
    ratio_exp_bnd = higher_order_exp_bound(chi2_sum)
    anova_r3_bnd = float(scaled_moms.anova_norm_ge3 * math.sqrt(ratio_higher))
    bound_ok = bool(abs(oracle_rem) <= anova_r3_bnd + 1e-9)

    rel_r3_i2 = float(abs(oracle_rem) / abs(oracle_pair)) if abs(oracle_pair) > 1e-12 else None
    i2_r3_prod = oracle_pair * oracle_rem
    i2_r3_sign = 1 if i2_r3_prod > tol else (-1 if i2_r3_prod < -tol else 0)
    destr = bool((oracle_g1 > tol) and (gain < -tol))
    destr_strict = bool(destr and (oracle_pair < -tol))

    # Exact additive population covariance when c == 0, t == 0, fourway == 0
    exact_c12_add: float | None = None
    if coupling == 0.0 and triple == 0.0 and fourway == 0.0:
        w_vec = np.zeros(n, dtype=np.float64)
        for ids, w in game.terms:
            if len(ids) == 1:
                w_vec[ids[0]] += 2.0 * float(w)
        exact_c12_add = additive_covariance(old_p, new_p, w_vec)

    # Independent high-budget moment oracle reference (chunked for low memory)
    b_ref = int(ref_oracle_samples)
    ref_actions = ref_rng.random((b_ref, n)) < old_p
    ref_adv = fast_game_reward(game, ref_actions) - exp_old
    ref_x, ref_y, _, _ = _fast_ratio_batch(old_p, new_p, ref_adv, ref_actions)
    ref_mom = batch_moments(ref_x, ref_y)
    c12_pop_ref = exact_c12_add if exact_c12_add is not None else ref_mom.c12

    sorted_samples = sorted(samples_list)
    max_b = int(sorted_samples[-1])
    rows_out: list[dict[str, Any]] = []
    unequal_rows: list[dict[str, Any]] = []

    for rep in range(repeats):
        # Nested sample prefix: single max-budget MC draw per replicate (Section 14)
        actions_max = mc_rng.random((max_b, n)) < old_p
        adv_max = fast_game_reward(game, actions_max) - exp_old
        x_max, y_max, old_lp_max, new_lp_max = _fast_ratio_batch(old_p, new_p, adv_max, actions_max)

        for b_size in sorted_samples:
            adv_b = adv_max[:b_size]
            xb = x_max[:b_size]
            yb = y_max[:b_size]
            # Evaluate full Joint IS diagnostics on this exact prefix
            jis = joint_is_diagnostics(old_lp_max[:b_size], new_lp_max[:b_size], adv_b)

            mom = batch_moments(xb, yb)
            half_n = b_size // 2
            mom_a = batch_moments(xb[:half_n], yb[:half_n])
            mom_b = batch_moments(xb[half_n:], yb[half_n:])

            p_naive = predict_practical_shrinkage(
                mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="naive"
            )
            p_pp = predict_practical_shrinkage(
                mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="pp"
            )
            p_cov_pp = predict_practical_shrinkage(
                mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="cov_pp"
            )
            cf_half_pp = crossfit_from_split_moments(mom_a, mom_b, mom_all=mom, mode="cf_half", cov_aware=False)
            cf_half_cov = crossfit_from_split_moments(mom_a, mom_b, mom_all=mom, mode="cf_half", cov_aware=True)
            cf_full_pp = crossfit_from_split_moments(mom_a, mom_b, mom_all=mom, mode="cf_full", cov_aware=False)
            cf_full_cov = crossfit_from_split_moments(mom_a, mom_b, mom_all=mom, mode="cf_full", cov_aware=True)

            # High-budget approximate oracle coefficient at budget B (strictly for evaluation, never deployment)
            s2_ref = ref_mom.v2 / float(b_size)
            s12_ref = c12_pop_ref / float(b_size)
            lam_oracle_approx = oracle_lambda_population(oracle_pair, oracle_rem, s2_ref, s12_ref)
            g_oracle_approx = mom.g1_hat + lam_oracle_approx * mom.i2_hat

            se_boot_cov: float | None = None
            se_boot_cf: float | None = None
            if n_trans_boot > 0:
                b_seed = int(boot_rng.integers(0, 2**31 - 1))
                se_boot_cov = adaptive_bootstrap_se(xb, yb, mode="cov_pp", n_boot=n_trans_boot, seed=b_seed)
                se_boot_cf = adaptive_bootstrap_se(xb, yb, mode="cf_full", n_boot=n_trans_boot, seed=b_seed + 1)

            g1_se = math.sqrt(mom.sigma1_sq_hat)
            pair_se = math.sqrt(mom.sigma2_sq_hat)
            g2_hat = mom.g1_hat + mom.i2_hat
            g2_var = max(0.0, mom.sigma1_sq_hat + mom.sigma2_sq_hat + 2.0 * mom.sigma12_hat)
            g2_se = math.sqrt(g2_var)

            row: dict[str, Any] = {
                "suite": suite,
                "split": split,
                "trial": trial_id,
                "group_id": group_id,
                "replicate": rep,
                "samples": b_size,
                "agents": n,
                "topology": topology,
                "coupling": coupling,
                "triple": triple,
                "fourway": fourway,
                "kl_target": kl_target,
                "kl_regime": kl_regime,
                "alpha_kl_scale": alpha_kl_scale,
                "reference_n": reference_n,
                "reference_kl": reference_kl,
                "direction": direction,
                "norm_mode": norm_mode,
                "team_kl": actual_kl,
                "mean_agent_kl": mean_kl,
                "max_agent_kl": max_kl,
                "agent_kl_std": std_kl,
                "agent_kl_cv": cv_kl,
                "min_old_p": float(np.min(old_p)),
                "max_old_p": float(np.max(old_p)),
                "min_new_p": float(np.min(new_p)),
                "max_new_p": float(np.max(new_p)),
                "reward_mean_old": raw_moms.mean,
                "reward_var_old": raw_moms.variance,
                "reward_std": raw_moms.std,
                "scaled_reward_var_old": scaled_moms.variance,
                "anova_norm_ge3": scaled_moms.anova_norm_ge3,
                "chi2_sum": chi2_sum,
                "ratio_var_pair": ratio_var_pair,
                "ratio_higher_moment": ratio_higher,
                "ratio_exp_bound": ratio_exp_bnd,
                "anova_r3_bound": anova_r3_bnd,
                "anova_bound_satisfied": bound_ok,
                "true_gain": gain,
                "oracle_g1": oracle_g1,
                "oracle_pair": oracle_pair,
                "oracle_g2": oracle_g2,
                "oracle_remainder": oracle_rem,
                "abs_trunc_err_g1": abs(gain - oracle_g1),
                "abs_trunc_err_g2": abs(oracle_rem),
                "rel_trunc_err_r3_over_i2": rel_r3_i2,
                "i2_r3_sign": i2_r3_sign,
                "destructive_interference": destr,
                "destructive_strict": destr_strict,
                "g1": mom.g1_hat,
                "g1_se": g1_se,
                "pair": mom.i2_hat,
                "pair_se": pair_se,
                "g2": g2_hat,
                "g2_se": g2_se,
                "v1": mom.v1,
                "v2": mom.v2,
                "c12": mom.c12,
                "sigma1_sq_hat": mom.sigma1_sq_hat,
                "sigma2_sq_hat": mom.sigma2_sq_hat,
                "sigma12_hat": mom.sigma12_hat,
                "v1_ref": ref_mom.v1,
                "v2_ref": ref_mom.v2,
                "c12_ref": c12_pop_ref,
                "joint_is": float(jis["joint_is_mean"]) if jis["joint_is_valid"] else float("nan"),
                "joint_is_se": float(jis["joint_is_se"]) if jis["joint_is_valid"] else float("nan"),
                "joint_is_valid": bool(jis["joint_is_valid"]),
                "max_joint_ratio": float(jis["max_joint_ratio"]),
                "extreme_weight_frac": float(jis["extreme_weight_frac"]),
                "ess_fraction": float(jis["ess_fraction"]),
                "lam_naive": p_naive.lam,
                "g_naive": p_naive.gain_hat,
                "se_naive": p_naive.se_hat,
                "lam_pp": p_pp.lam,
                "g_pp": p_pp.gain_hat,
                "se_pp": p_pp.se_hat,
                "lam_cov_pp": p_cov_pp.lam,
                "g_cov_pp": p_cov_pp.gain_hat,
                "se_cov_pp": p_cov_pp.se_hat,
                "lam_cf_half_pp": cf_half_pp.lam_eff,
                "g_cf_half_pp": cf_half_pp.gain_hat,
                "se_cf_half_pp": cf_half_pp.se_plug_in,
                "lam_cf_half_cov_pp": cf_half_cov.lam_eff,
                "g_cf_half_cov_pp": cf_half_cov.gain_hat,
                "se_cf_half_cov_pp": cf_half_cov.se_plug_in,
                "lam_cf_full_pp": cf_full_pp.lam_eff,
                "g_cf_full_pp": cf_full_pp.gain_hat,
                "se_cf_full_pp": cf_full_pp.se_plug_in,
                "lam_cf_full_cov_pp": cf_full_cov.lam_eff,
                "g_cf_full_cov_pp": cf_full_cov.gain_hat,
                "se_cf_full_cov_pp": cf_full_cov.se_plug_in,
                "lam_oracle_approx": lam_oracle_approx,
                "g_oracle_approx": g_oracle_approx,
                "se_boot_cov_pp": se_boot_cov,
                "se_boot_cf_full_cov_pp": se_boot_cf,
            }
            rows_out.append(row)

            if unequal_frac_a is not None and rep == 0:
                res_uneq_half = crossfit_shrinkage(xb, yb, mode="cf_half", cov_aware=True, frac_a=unequal_frac_a)
                res_uneq_full = crossfit_shrinkage(xb, yb, mode="cf_full", cov_aware=True, frac_a=unequal_frac_a)
                res_uneq_fixed = crossfit_shrinkage(xb, yb, mode="fixed", fixed_lambda=0.5, frac_a=unequal_frac_a)
                unequal_rows.append({
                    "trial": trial_id,
                    "samples": b_size,
                    "agents": n,
                    "coupling": coupling,
                    "norm_mode": norm_mode,
                    "frac_a": unequal_frac_a,
                    "b_a": res_uneq_half.b_a,
                    "b_b": res_uneq_half.b_b,
                    "true_gain": gain,
                    "g_cf_half_cov": res_uneq_half.gain_hat,
                    "g_cf_full_cov": res_uneq_full.gain_hat,
                    "g_fixed_050": res_uneq_fixed.gain_hat,
                    "lam_on_a_half": res_uneq_half.lam_on_a,
                    "lam_on_b_half": res_uneq_half.lam_on_b,
                    "lam_on_a_full": res_uneq_full.lam_on_a,
                    "lam_on_b_full": res_uneq_full.lam_on_b,
                })

    return rows_out, unequal_rows


def run_additive_covariance_suite(
    cfg: dict[str, Any],
    seed_seq: np.random.SeedSequence,
    ref_oracle_samples: int,
    tol: float,
) -> list[dict[str, Any]]:
    """Run controlled additive Bernoulli covariance experiment across 4 old-policy regimes (Section 9)."""
    children = seed_seq.spawn(5)
    game_rng = np.random.default_rng(children[0])
    pol_rng = np.random.default_rng(children[1])
    dir_rng = np.random.default_rng(children[2])
    mc_rng = np.random.default_rng(children[3])
    ref_rng = np.random.default_rng(children[4])

    rows: list[dict[str, Any]] = []
    cid = 0
    for n in cfg["agents"]:
        for kl in cfg["kl_targets"]:
            for regime in cfg["regimes"]:
                for _ in range(cfg["candidates_per_cell"]):
                    spin_c = game_rng.choice([-1.0, 1.0], size=n) * game_rng.uniform(0.6, 1.4, size=n) / math.sqrt(n)
                    base_game = Game(n, tuple(((i,), float(spin_c[i])) for i in range(n)))

                    if regime == "uniform":
                        old = np.full(n, 0.5, dtype=np.float64)
                    elif regime == "reward_aligned":
                        old = np.where(
                            spin_c > 0.0,
                            pol_rng.uniform(0.7, 0.9, size=n),
                            pol_rng.uniform(0.1, 0.3, size=n),
                        )
                    elif regime == "reward_opposed":
                        old = np.where(
                            spin_c > 0.0,
                            pol_rng.uniform(0.1, 0.3, size=n),
                            pol_rng.uniform(0.7, 0.9, size=n),
                        )
                    elif regime == "mixed":
                        hi_side = pol_rng.random(n) < 0.5
                        old = np.where(
                            hi_side,
                            pol_rng.uniform(0.7, 0.9, size=n),
                            pol_rng.uniform(0.1, 0.3, size=n),
                        )
                    else:
                        raise ValueError(f"Unknown additive covariance regime '{regime}'")

                    # Ensure every non-degenerate agent takes a strictly improving update: w_i * Delta_i > 0
                    mag = dir_rng.uniform(0.3, 1.0, size=n)
                    direction = np.sign(spin_c) * mag
                    new = matched_candidate(old, direction, kl)
                    w_raw = spin_to_action_weights(spin_c)
                    if not np.all(w_raw * (new - old) > 0.0):
                        raise AssertionError(f"Expected strictly improving updates in regime={regime}")

                    for norm_mode in cfg.get("norm_modes", ["coeff"]):
                        if norm_mode == "unit_var":
                            game, moms, ok_var = normalize_game_unit_variance(base_game, old)
                            if not ok_var:
                                raise ZeroVarianceGameError("Zero-variance additive game")
                            w_vec = spin_to_action_weights(spin_c, reward_std=moms.std)
                        else:
                            game = base_game
                            moms = game_moments_old(base_game, old)
                            w_vec = w_raw

                        cov_exact = additive_covariance(old, new, w_vec)
                        exp_old = game.expected(old)
                        true_gain = float(game.expected(new) - exp_old)
                        orders = game.exact_orders(old, new)
                        if abs(float(orders[2])) > 1e-12 or abs(float(orders[3])) > 1e-12:
                            raise AssertionError("Additive game must have zero oracle pair/remainder")

                        # Independent reference per-transition v1_pop, v2_pop for oracle variance-minimizing lambda
                        ref_act = ref_rng.random((ref_oracle_samples, n)) < old
                        ref_adv = (ref_act - old) @ w_vec
                        ref_x, ref_y, _, _ = _fast_ratio_batch(old, new, ref_adv, ref_act)
                        ref_mom = batch_moments(ref_x, ref_y)

                        max_b = max(cfg["samples"])
                        for rep in range(cfg["repeats"]):
                            act_max = mc_rng.random((max_b, n)) < old
                            adv_max = (act_max - old) @ w_vec
                            x_max, y_max, _, _ = _fast_ratio_batch(old, new, adv_max, act_max)

                            for b_size in cfg["samples"]:
                                xb = x_max[:b_size]
                                yb = y_max[:b_size]
                                mom = batch_moments(xb, yb)
                                half_n = b_size // 2
                                mom_a = batch_moments(xb[:half_n], yb[:half_n])
                                mom_b = batch_moments(xb[half_n:], yb[half_n:])

                                p_pp = predict_practical_shrinkage(
                                    mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="pp"
                                )
                                p_cov = predict_practical_shrinkage(
                                    mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="cov_pp"
                                )
                                cf_half = crossfit_from_split_moments(mom_a, mom_b, mom_all=mom, mode="cf_half", cov_aware=True)
                                cf_full = crossfit_from_split_moments(mom_a, mom_b, mom_all=mom, mode="cf_full", cov_aware=True)

                                lam_ora = oracle_lambda_population(
                                    0.0, 0.0, ref_mom.v2 / float(b_size), cov_exact / float(b_size)
                                )
                                g_ora = mom.g1_hat + lam_ora * mom.i2_hat

                                rec: dict[str, Any] = {
                                    "candidate_id": cid,
                                    "replicate": rep,
                                    "samples": b_size,
                                    "agents": n,
                                    "kl_target": kl,
                                    "team_kl": team_kl(old, new),
                                    "regime": regime,
                                    "norm_mode": norm_mode,
                                    "reward_std": moms.std,
                                    "true_gain": true_gain,
                                    "c12_analytical": cov_exact,
                                    "sigma12_analytical": cov_exact / float(b_size),
                                    "v1_ref": ref_mom.v1,
                                    "v2_ref": ref_mom.v2,
                                    "g1": mom.g1_hat,
                                    "pair": mom.i2_hat,
                                    "g2": mom.g1_hat + mom.i2_hat,
                                    "v1": mom.v1,
                                    "v2": mom.v2,
                                    "c12": mom.c12,
                                    "sigma1_sq_hat": mom.sigma1_sq_hat,
                                    "sigma2_sq_hat": mom.sigma2_sq_hat,
                                    "sigma12_hat": mom.sigma12_hat,
                                    "lam_oracle_cov": lam_ora,
                                    "g_oracle_cov": g_ora,
                                    "lam_pp": p_pp.lam,
                                    "g_pp": p_pp.gain_hat,
                                    "lam_cov_pp": p_cov.lam,
                                    "g_cov_pp": p_cov.gain_hat,
                                    "lam_cf_half_cov": cf_half.lam_eff,
                                    "g_cf_half_cov": cf_half.gain_hat,
                                    "lam_cf_full_cov": cf_full.lam_eff,
                                    "g_cf_full_cov": cf_full.gain_hat,
                                }
                                for l_grid in np.linspace(0.0, 1.0, 11):
                                    l_key = f"g_lam_{int(round(l_grid * 100)):03d}"
                                    rec[l_key] = mom.g1_hat + float(l_grid) * mom.i2_hat
                                rows.append(rec)
                        cid += 1
    return rows


def run_benchmarks(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Benchmark runtime & peak memory of G1/G2, covariance, shrinkage, cross-fit, Joint IS, and normalization."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    reps = int(cfg.get("repeats", 5))

    for n in cfg["agents"]:
        game = make_game(n, "dense", coupling=1.0, triple=1.0, rng=rng)
        old = rng.uniform(0.15, 0.85, size=n)
        new = matched_candidate(old, rng.normal(size=n), 0.05)

        t_norm_list: list[float] = []
        mem_norm_kb = 0.0
        for r in range(reps):
            tracemalloc.start()
            t0 = time.perf_counter()
            normalize_game_unit_variance(game, old)
            t_norm_list.append((time.perf_counter() - t0) * 1000.0)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            mem_norm_kb = max(mem_norm_kb, peak / 1024.0)
        norm_ms = float(np.median(t_norm_list))

        for b_size in cfg["samples"]:
            act = rng.random((b_size, n)) < old
            adv = rng.normal(0.0, 1.0, size=b_size)
            old_lp = log_probs(act, old)
            new_lp = log_probs(act, new)

            # Warmup
            _ = ratio_terms(old_lp, new_lp, adv)

            def _bench(fn) -> tuple[float, float]:
                times: list[float] = []
                peak_kb = 0.0
                for _ in range(reps):
                    tracemalloc.start()
                    t0 = time.perf_counter()
                    fn()
                    times.append((time.perf_counter() - t0) * 1000.0)
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    peak_kb = max(peak_kb, peak / 1024.0)
                return float(np.median(times)), peak_kb

            # 1. G1 only ratio sum
            def _run_g1():
                log_r = new_lp - old_lp
                u = np.expm1(log_r)
                x = adv * np.sum(u, axis=-1)
                return float(np.mean(x))

            # 2. G1 + G2 prefix sum
            def _run_g2():
                log_r = new_lp - old_lp
                u = np.expm1(log_r)
                pref = np.cumsum(u, axis=-1)[..., :-1]
                x = adv * np.sum(u, axis=-1)
                y = adv * np.sum(pref * u[..., 1:], axis=-1)
                return float(np.mean(x)), float(np.mean(y))

            # 3. G1 + G2 + moments + cov_pp shrinkage
            def _run_cov_shrink():
                log_r = new_lp - old_lp
                u = np.expm1(log_r)
                pref = np.cumsum(u, axis=-1)[..., :-1]
                x = adv * np.sum(u, axis=-1)
                y = adv * np.sum(pref * u[..., 1:], axis=-1)
                mom = batch_moments(x, y)
                return predict_practical_shrinkage(
                    mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="cov_pp"
                )

            # 4. Cross-fit shrinkage from precomputed ratio vectors + full pipeline
            def _run_crossfit():
                log_r = new_lp - old_lp
                u = np.expm1(log_r)
                pref = np.cumsum(u, axis=-1)[..., :-1]
                x = adv * np.sum(u, axis=-1)
                y = adv * np.sum(pref * u[..., 1:], axis=-1)
                return crossfit_shrinkage(x, y, mode="cf_full", cov_aware=True)

            # 5. Joint IS with diagnostics
            def _run_jis():
                return joint_is_diagnostics(old_lp, new_lp, adv)

            t_g1, m_g1 = _bench(_run_g1)
            t_g2, m_g2 = _bench(_run_g2)
            t_cov, m_cov = _bench(_run_cov_shrink)
            t_cf, m_cf = _bench(_run_crossfit)
            t_jis, m_jis = _bench(_run_jis)

            rows.append({
                "agents": n,
                "samples": b_size,
                "g1_ms": t_g1,
                "g2_ms": t_g2,
                "cov_shrink_ms": t_cov,
                "crossfit_ms": t_cf,
                "joint_is_ms": t_jis,
                "norm_unit_var_ms": norm_ms,
                "shrinkage_overhead_ms": max(0.0, t_cov - t_g2),
                "crossfit_overhead_ms": max(0.0, t_cf - t_g2),
                "g2_peak_kb": m_g2,
                "cov_shrink_peak_kb": m_cov,
                "norm_peak_kb": mem_norm_kb,
                "transitions_per_sec_cov_shrink": float(b_size / max(t_cov / 1000.0, 1e-9)),
            })
    return rows


def _assign_splits(n_tr: int, n_va: int, n_te: int, split_rng: np.random.Generator) -> list[str]:
    labels = (["train"] * n_tr) + (["val"] * n_va) + (["test"] * n_te)
    perm = split_rng.permutation(len(labels))
    return [labels[i] for i in perm]


def run_pr3_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute a full PR #3 JSON configuration cleanly with isolated RNG streams."""
    master_ss = np.random.SeedSequence(int(cfg["seed"]))
    suite_streams = master_ss.spawn(6)

    tol = float(cfg.get("tol", 1e-10))
    ref_samples = int(cfg.get("ref_oracle_samples", 8192))
    n_trans_boot = int(cfg.get("bootstrap_trans_reps", 0))

    trial_rows: list[dict[str, Any]] = []
    unequal_rows: list[dict[str, Any]] = []
    add_cov_rows: list[dict[str, Any]] = []
    bench_rows: list[dict[str, Any]] = []

    trial_id = 0
    group_id = 0

    # 1. Additive covariance controlled suite
    if cfg.get("additive_covariance", {}).get("enabled", False):
        add_cov_rows = run_additive_covariance_suite(
            cfg["additive_covariance"], suite_streams[0], ref_samples, tol
        )

    # Helper to run factorial-style candidate suites cleanly
    def _run_factorial_block(
        block_cfg: dict[str, Any],
        suite_name: str,
        block_ss: np.random.SeedSequence,
        kl_alphas: list[float] | None = None,
    ) -> None:
        nonlocal trial_id, group_id
        ch = block_ss.spawn(6)
        game_rng = np.random.default_rng(ch[0])
        pol_rng = np.random.default_rng(ch[1])
        dir_rng = np.random.default_rng(ch[2])
        split_rng = np.random.default_rng(ch[3])
        mc_rng = np.random.default_rng(ch[4])
        ref_rng = np.random.default_rng(ch[5])
        boot_rng = np.random.default_rng(block_ss.spawn(1)[0])

        uneq_cfg = cfg.get("crossfit_unequal_check", {})
        do_uneq = bool(uneq_cfg.get("enabled", False) and suite_name == "factorial")
        uneq_max = int(uneq_cfg.get("max_candidates", 48))
        uneq_frac = float(uneq_cfg.get("frac_a", 0.25))
        uneq_done = 0

        if "coupling_triple_fourway" in block_cfg:
            combos = [(float(c), float(t), float(q)) for c, t, q in block_cfg["coupling_triple_fourway"]]
        else:
            combos = [(float(c), float(t), 0.0) for c, t in block_cfg["coupling_triple_pairs"]]

        norm_modes = block_cfg.get("norm_modes", ["unit_var"])
        repeats = int(block_cfg.get("repeats", 1))
        samples_list = [int(x) for x in block_cfg["samples"]]
        n_tr = int(block_cfg["train_trials"])
        n_va = int(block_cfg.get("val_trials", 0))
        n_te = int(block_cfg.get("test_trials", block_cfg.get("eval_trials", 0)))
        directions = block_cfg.get("directions", ["gradient"])

        if kl_alphas is not None:
            ref_n = int(block_cfg.get("reference_n", 8))
            ref_kl = float(block_cfg.get("reference_kl", 0.05))
            kl_specs = [
                (
                    {0.0: "fixed_team", 0.5: "sqrt_n", 1.0: "mean_agent"}.get(float(alpha), f"alpha_{alpha}"),
                    float(alpha),
                    ref_n,
                    ref_kl,
                )
                for alpha in kl_alphas
            ]
        else:
            ref_n = int(block_cfg.get("reference_n", 8))
            kl_regime = str(block_cfg.get("kl_regime", "fixed_team"))
            kl_specs = [(kl_regime, 0.0, ref_n, float(kl)) for kl in block_cfg["kl_targets"]]

        for n in block_cfg["agents"]:
            for topo in block_cfg["topologies"]:
                for coupling, triple, fourway in combos:
                    for kl_regime, alpha_kl, r_n, r_kl in kl_specs:
                        kl_target = float(r_kl * ((float(n) / float(r_n)) ** alpha_kl)) if kl_alphas is not None else float(r_kl)
                        for direction in directions:
                            splits = _assign_splits(n_tr, n_va, n_te, split_rng)
                            for sp in splits:
                                base_game = make_higher_order_game(n, topo, coupling, triple, game_rng, fourway=fourway)
                                old_p = pol_rng.uniform(0.15, 0.85, size=n)
                                if direction == "gradient":
                                    grad = base_game.gradient(old_p)
                                    delta = grad * old_p * (1.0 - old_p)
                                    if np.linalg.norm(delta) < 1e-12:
                                        delta = dir_rng.normal(size=n)
                                else:
                                    delta = dir_rng.normal(size=n)
                                new_p = matched_candidate(old_p, delta, kl_target)

                                for norm_mode in norm_modes:
                                    use_frac = uneq_frac if (do_uneq and uneq_done < uneq_max) else None
                                    c_rows, u_rows = _evaluate_candidate(
                                        suite=suite_name,
                                        split=sp,
                                        trial_id=trial_id,
                                        group_id=group_id,
                                        base_game=base_game,
                                        old_p=old_p,
                                        new_p=new_p,
                                        topology=topo,
                                        coupling=coupling,
                                        triple=triple,
                                        fourway=fourway,
                                        kl_target=kl_target,
                                        kl_regime=kl_regime,
                                        alpha_kl_scale=alpha_kl,
                                        reference_n=r_n,
                                        reference_kl=r_kl,
                                        direction=direction,
                                        norm_mode=norm_mode,
                                        samples_list=samples_list,
                                        repeats=repeats,
                                        ref_oracle_samples=ref_samples,
                                        mc_rng=mc_rng,
                                        ref_rng=ref_rng,
                                        boot_rng=boot_rng,
                                        n_trans_boot=n_trans_boot,
                                        tol=tol,
                                        unequal_frac_a=use_frac,
                                    )
                                    trial_rows.extend(c_rows)
                                    unequal_rows.extend(u_rows)
                                    if use_frac is not None:
                                        uneq_done += 1
                                    trial_id += 1
                                group_id += 1

    if cfg.get("factorial", {}).get("enabled", False):
        _run_factorial_block(cfg["factorial"], "factorial", suite_streams[1])

    if cfg.get("overshoot_stress", {}).get("enabled", False):
        _run_factorial_block(cfg["overshoot_stress"], "gradient_overshoot_stress", suite_streams[2])

    if cfg.get("team_scaling", {}).get("enabled", False):
        ts_cfg = cfg["team_scaling"]
        _run_factorial_block(ts_cfg, "team_scaling", suite_streams[3], kl_alphas=ts_cfg["kl_alphas"])

    if cfg.get("benchmarks", {}).get("enabled", False):
        bench_rows = run_benchmarks(cfg["benchmarks"], seed=int(cfg["seed"]) + 999)

    out_dir = Path(cfg["output"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if trial_rows:
        write_csv(out_dir / "trials.csv", trial_rows)
    if add_cov_rows:
        write_csv(out_dir / "additive_cov.csv", add_cov_rows)
    if bench_rows:
        write_csv(out_dir / "benchmarks.csv", bench_rows)
    if unequal_rows:
        write_csv(out_dir / "crossfit_unequal.csv", unequal_rows)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    return {
        "output": str(out_dir),
        "n_trial_rows": len(trial_rows),
        "n_candidates": len({r["trial"] for r in trial_rows}),
        "n_add_cov_rows": len(add_cov_rows),
        "n_bench_rows": len(bench_rows),
        "n_unequal_rows": len(unequal_rows),
    }
