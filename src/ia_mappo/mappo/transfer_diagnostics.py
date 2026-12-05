"""PR #4.1 transfer-failure diagnostic suite: Experiments B (matched-KL), C (MC continuation), and D (reliability)."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..analysis.data import write_csv
from ..analysis.heldout import _fit_ols
from .baseline import (
    ScannedRNN,
    batchify,
    default_mpe_config,
    prepare_mappo_env,
    run_mappo_instrumented,
    unbatchify,
)
from .diagnostics import (
    _eval_actor_sequence_logits,
    categorical_kl_and_chi2,
    compute_candidate_passive_diagnostics,
    compute_recurrent_conditioning_audit,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    unflatten_actor_axis,
)
from .eval import (
    derive_stream_seeds,
    evaluate_checkpoint_pair,
    make_crn_evaluator,
    make_heldout_old_rollout_fn,
    split_eval_keys,
)

MATCHED_KL_TARGETS: tuple[float, ...] = (0.005, 0.02, 0.05, 0.10, 0.20, 0.40)


def interpolate_actor_params(old_params: Any, cand_params: Any, alpha: float) -> Any:
    """Compute theta_alpha = theta_old + alpha * (theta_cand - theta_old) across all parameter leaves."""
    return jax.tree.map(
        lambda o, c: o + jnp.asarray(alpha, dtype=o.dtype) * (c - o),
        old_params,
        cand_params,
    )


def solve_matched_kl_alpha(
    actor_network: Any,
    old_params: Any,
    cand_params: Any,
    ac_init_hstate: jax.Array,
    traj_batch: Any,
    use_avail_actions: bool,
    num_agents: int,
    num_envs: int,
    target_kl: float,
    *,
    max_alpha: float = 64.0,
    n_bisect: int = 20,
    rel_tol: float = 0.15,
) -> tuple[float, float, bool]:
    """Find alpha along update ray hitting target_kl under frozen rollout state distribution."""
    if target_kl <= 0.0:
        return 0.0, 0.0, True

    old_logits_ta, _ = _eval_actor_sequence_logits(
        actor_network, old_params, ac_init_hstate, traj_batch, use_avail_actions
    )
    old_logits = unflatten_actor_axis(old_logits_ta, num_agents, num_envs)
    active = unflatten_actor_axis(np.asarray(traj_batch.active), num_agents, num_envs).astype(bool)

    def _kl_at(a: float) -> float:
        if a == 0.0:
            return 0.0
        p_a = interpolate_actor_params(old_params, cand_params, a)
        logits_ta, _ = _eval_actor_sequence_logits(
            actor_network, p_a, ac_init_hstate, traj_batch, use_avail_actions
        )
        if not np.isfinite(logits_ta).all():
            return float("nan")
        logits = unflatten_actor_axis(logits_ta, num_agents, num_envs)
        return float(categorical_kl_and_chi2(old_logits, logits, active)["team_kl_mean"])

    # Exponential bracket scan up to max_alpha
    scan_alphas = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    scan_alphas = [a for a in scan_alphas if a <= max_alpha + 1e-12]
    if scan_alphas[-1] < max_alpha:
        scan_alphas.append(max_alpha)

    lo_a, lo_kl = 0.0, 0.0
    hi_a, hi_kl = None, None
    best_a, best_kl = 0.0, 0.0
    best_err = abs(target_kl - 0.0)

    for a in scan_alphas[1:]:
        kl_a = _kl_at(a)
        if not math.isfinite(kl_a):
            continue
        if abs(kl_a - target_kl) < best_err:
            best_err = abs(kl_a - target_kl)
            best_a, best_kl = a, kl_a
        if kl_a >= target_kl:
            hi_a, hi_kl = a, kl_a
            break
        lo_a, lo_kl = a, kl_a

    if hi_a is None:
        reachable = abs(best_kl - target_kl) <= rel_tol * target_kl
        return float(best_a), float(best_kl), bool(reachable)

    for _ in range(n_bisect):
        mid = 0.5 * (lo_a + hi_a)
        kl_m = _kl_at(mid)
        if not math.isfinite(kl_m):
            hi_a = mid
            continue
        if kl_m < target_kl:
            lo_a, lo_kl = mid, kl_m
        else:
            hi_a, hi_kl = mid, kl_m
        if abs(kl_m - target_kl) <= 0.01 * target_kl:
            best_a, best_kl = mid, kl_m
            break
    else:
        best_a = 0.5 * (lo_a + hi_a)
        best_kl = _kl_at(best_a)
        if not math.isfinite(best_kl):
            best_a, best_kl = lo_a, lo_kl

    reachable = math.isfinite(best_kl) and (abs(best_kl - target_kl) <= rel_tol * target_kl)
    return float(best_a), float(best_kl), bool(reachable)


def make_continuation_mc_evaluator(
    env: Any,
    actor_network: Any,
    use_avail_actions: bool,
    config: dict[str, Any],
    n_states: int,
    n_rollouts_per_state: int,
    max_cont_steps: int,
    gamma: float,
):
    """Build JIT evaluator computing V_mc, Q_taken_mc, and Q_cand_mc from frozen env states + RNN carries."""
    n_ag = int(env.num_agents)
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    batch_b = int(n_states) * int(n_rollouts_per_state)
    n_actors_b = n_ag * batch_b

    def _mn_to_actor(x: jax.Array) -> jax.Array:
        # (B, N, ...) -> (N * B, ...) matching batchify order agent * B + env
        return jnp.swapaxes(x, 0, 1).reshape((n_actors_b,) + x.shape[2:])

    def _roll_from_first_action(
        eval_params_cont: Any,
        first_params_or_none: Any,
        forced_action_bn: jax.Array | None,
        es_b: Any,
        obs_b: dict[str, jax.Array],
        done_bn: jax.Array,
        h_bn: jax.Array,
        rng_key: jax.Array,
    ) -> jax.Array:
        """Roll K * M trajectories forward for max_cont_steps terminating at first done['__all__']."""
        done_b_flat = _mn_to_actor(done_bn)
        h_b_flat = _mn_to_actor(h_bn)
        if forced_action_bn is not None:
            forced_flat = _mn_to_actor(forced_action_bn)
        else:
            forced_flat = jnp.zeros((n_actors_b,), dtype=jnp.int32)

        def _cont_step(carry, inputs):
            step_idx, step_key = inputs
            es_cur, obs_cur, l_done, h_old_cur, h_cand_cur, alive, disc, ret_acc = carry
            k_act, k_env = jax.random.split(step_key, 2)

            obs_flat = batchify(obs_cur, env.agents, n_actors_b)
            if use_avail_actions and hasattr(env, "get_avail_actions"):
                av = jax.vmap(env.get_avail_actions)(es_cur.env_state)
                av_flat = batchify(av, env.agents, n_actors_b)
                ac_in: tuple[Any, ...] = (obs_flat[None, :], l_done[None, :], av_flat[None, :])
            else:
                ac_in = (obs_flat[None, :], l_done[None, :])

            h_old_next, pi_old = actor_network.apply(eval_params_cont, h_old_cur, ac_in)
            act_old = pi_old.sample(seed=k_act).squeeze()

            if first_params_or_none is not None:
                h_cand_next, pi_cand = actor_network.apply(first_params_or_none, h_cand_cur, ac_in)
                act_cand = pi_cand.sample(seed=k_act).squeeze()
                chosen_flat = jnp.where(step_idx == 0, act_cand, act_old)
                h_cand_out = jnp.where(step_idx == 0, h_cand_next, h_cand_cur)
            elif forced_action_bn is not None:
                chosen_flat = jnp.where(step_idx == 0, forced_flat, act_old)
                h_cand_out = h_cand_cur
            else:
                chosen_flat = act_old
                h_cand_out = h_cand_cur

            env_act = {
                k: v.squeeze() for k, v in unbatchify(chosen_flat, env.agents, batch_b, n_ag).items()
            }
            k_envs = jax.random.split(k_env, batch_b)
            next_obs, next_es, rew, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0))(k_envs, es_cur, env_act)
            rew_team = jnp.mean(jnp.stack([rew[a] for a in env.agents], axis=-1), axis=-1)
            done_all = done["__all__"].astype(jnp.bool_)
            done_flat = batchify(done, env.agents, n_actors_b).squeeze()

            new_ret = ret_acc + jnp.where(alive, disc * rew_team, 0.0)
            new_alive = alive & (~done_all)
            new_disc = disc * jnp.asarray(gamma, dtype=jnp.float32)
            return (next_es, next_obs, done_flat, h_old_next, h_cand_out, new_alive, new_disc, new_ret), None

        step_keys = jax.random.split(rng_key, max_cont_steps)
        step_indices = jnp.arange(max_cont_steps, dtype=jnp.int32)
        init_carry = (
            es_b,
            obs_b,
            done_b_flat,
            h_b_flat,
            h_b_flat,
            jnp.ones((batch_b,), dtype=bool),
            jnp.ones((batch_b,), dtype=jnp.float32),
            jnp.zeros((batch_b,), dtype=jnp.float32),
        )
        final_carry, _ = jax.lax.scan(_cont_step, init_carry, (step_indices, step_keys))
        return final_carry[-1].reshape((n_states, n_rollouts_per_state))

    @jax.jit
    def _eval_all(
        old_params: Any,
        cand_params: Any,
        es_m: Any,
        obs_m: dict[str, jax.Array],
        done_mn: jax.Array,
        h_mn: jax.Array,
        act_mn: jax.Array,
        rng_key: jax.Array,
    ):
        es_b = jax.tree.map(lambda x: jnp.repeat(x, n_rollouts_per_state, axis=0), es_m)
        obs_b = jax.tree.map(lambda x: jnp.repeat(x, n_rollouts_per_state, axis=0), obs_m)
        done_b = jnp.repeat(done_mn, n_rollouts_per_state, axis=0)
        h_b = jnp.repeat(h_mn, n_rollouts_per_state, axis=0)
        act_b = jnp.repeat(act_mn, n_rollouts_per_state, axis=0)

        k_v, k_qt, k_qc = jax.random.split(rng_key, 3)
        v_mk = _roll_from_first_action(old_params, None, None, es_b, obs_b, done_b, h_b, k_v)
        qt_mk = _roll_from_first_action(old_params, None, act_b, es_b, obs_b, done_b, h_b, k_qt)
        qc_mk = _roll_from_first_action(old_params, cand_params, None, es_b, obs_b, done_b, h_b, k_qc)
        return v_mk, qt_mk, qc_mk

    return _eval_all


def run_mpe_transfer_diagnostics(
    output_dir: Path,
    *,
    seed: int = 404,
    run_specs: list[dict[str, Any]] | None = None,
    kl_targets: tuple[float, ...] = MATCHED_KL_TARGETS,
    eval_envs: int = 128,
    eval_steps: int = 36,
    n_mc_time_slices: int = 16,
    n_mc_rollouts: int = 16,
    max_mc_steps: int = 28,
    reliability_replicates: int = 6,
    reliability_budgets: tuple[int, ...] = (16, 64, 256),
) -> dict[str, Any]:
    """Execute Experiments B (matched-KL), C (MC advantage & G*), D (reliability), and recurrent audit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if run_specs is None:
        run_specs = [
            {
                "run_id": "mpe_spread_n3_nom",
                "seeds": [0, 1, 2],
                "diag_updates": [15, 45, 75, 110],
                "mappo": {
                    "ENV_NAME": "MPE_simple_spread_v3",
                    "NUM_ENVS": 16,
                    "NUM_STEPS": 128,
                    "TOTAL_TIMESTEPS": 262144,
                    "FC_DIM_SIZE": 128,
                    "GRU_HIDDEN_DIM": 128,
                    "UPDATE_EPOCHS": 4,
                    "NUM_MINIBATCHES": 4,
                    "LR": 0.002,
                    "CLIP_EPS": 0.2,
                },
            },
            {
                "run_id": "mpe_reference_nom",
                "seeds": [0, 1, 2],
                "diag_updates": [15, 45, 75, 110],
                "mappo": {
                    "ENV_NAME": "MPE_simple_reference_v3",
                    "NUM_ENVS": 16,
                    "NUM_STEPS": 128,
                    "TOTAL_TIMESTEPS": 262144,
                    "FC_DIM_SIZE": 128,
                    "GRU_HIDDEN_DIM": 128,
                    "UPDATE_EPOCHS": 4,
                    "NUM_MINIBATCHES": 4,
                    "LR": 0.002,
                    "CLIP_EPS": 0.2,
                },
            },
        ]

    matched_kl_rows: list[dict[str, Any]] = []
    mc_ref_rows: list[dict[str, Any]] = []
    recurrent_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []

    for spec_idx, rspec in enumerate(run_specs):
        run_id = str(rspec["run_id"])
        seeds = [int(s) for s in rspec["seeds"]]
        diag_updates = [int(u) for u in rspec["diag_updates"]]
        mappo_ov = dict(rspec["mappo"])

        for s_val in seeds:
            train_cfg = default_mpe_config(**mappo_ov, SEED=s_val)
            cache: dict[str, Any] = {}

            def _on_snap(u_step: int, aux: dict[str, Any], ctx: dict[str, Any]) -> None:
                actor_net = ctx["actor_network"]
                critic_net = ctx["critic_network"]
                env_ctx = ctx["env"]
                cfg_ctx = ctx["config"]
                use_av = ctx["use_avail_actions"]
                n_ag = int(env_ctx.num_agents)
                n_ev = int(cfg_ctx["NUM_ENVS"])
                t_steps = int(cfg_ctx["NUM_STEPS"])
                gamma = float(cfg_ctx["GAMMA"])
                clip_eps = float(cfg_ctx["CLIP_EPS_EFF"])

                is_smax = "SMAX" in str(cfg_ctx["ENV_NAME"])
                if "ev_main" not in cache:
                    cache["ev_main"] = make_crn_evaluator(
                        env_ctx, actor_net, use_av, cfg_ctx, eval_envs, eval_steps, include_wins=is_smax
                    )
                    cache["ho_rollout_fn"] = make_heldout_old_rollout_fn(
                        env_ctx, actor_net, critic_net, use_av, cfg_ctx, eval_envs, eval_steps, include_wins=False
                    )
                    cache["ev_rel"] = {
                        int(nb): make_crn_evaluator(
                            env_ctx, actor_net, use_av, cfg_ctx, int(nb), eval_steps, include_wins=is_smax
                        )
                        for nb in reliability_budgets
                    }

                tb = aux["traj_batch"]
                rew_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
                val_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
                last_ws = aux["last_obs_world_state"].swapaxes(0, 1).reshape((cfg_ctx["NUM_ACTORS"], -1))
                _, lv = critic_net.apply(
                    aux["old_critic_params"], aux["last_cr_hstate"], (last_ws[None, :], aux["last_done"][None, :])
                )
                lv_en = np.asarray(lv).squeeze().reshape((n_ag, n_ev)).T
                gd_te = unflatten_actor_axis(np.asarray(tb.global_done), n_ag, n_ev)[:, :, 0]
                team_adv_raw, team_adv_norm = compute_shared_team_gae(
                    rew_ten, val_ten, lv_en, gd_te, gamma, float(cfg_ctx["GAE_LAMBDA"])
                )

                old_p = aux["old_actor_params"]
                # Use full end-of-update PPO step (final epoch) as the underlying update direction
                cand_p = jax.tree.map(lambda x: x[-1], aux["epoch_actor_params"])

                # Subsampled rollout state slices for Experiment C continuation MC
                t_grid = np.unique(np.linspace(0, t_steps - 1, min(n_mc_time_slices, t_steps), dtype=int))
                m_states = int(t_grid.size * n_ev)
                if "mc_eval" not in cache or cache.get("mc_m") != m_states:
                    cache["mc_eval"] = make_continuation_mc_evaluator(
                        env_ctx,
                        actor_net,
                        use_av,
                        cfg_ctx,
                        n_states=m_states,
                        n_rollouts_per_state=n_mc_rollouts,
                        max_cont_steps=max_mc_steps,
                        gamma=gamma,
                    )
                    cache["mc_m"] = m_states

                es_sub = jax.tree.map(lambda x: x[t_grid].reshape((m_states,) + x.shape[2:]), aux["rollout_env_states"])
                obs_sub = jax.tree.map(lambda x: x[t_grid].reshape((m_states,) + x.shape[2:]), aux["rollout_obs"])
                done_ten = jnp.asarray(unflatten_actor_axis(np.asarray(tb.done), n_ag, n_ev))
                act_ten = jnp.asarray(unflatten_actor_axis(np.asarray(tb.action), n_ag, n_ev))
                h_ten = jnp.swapaxes(
                    aux["rollout_ac_hstates"].reshape((t_steps, n_ag, n_ev, -1)), 1, 2
                )  # (T, E, N, H)
                done_mn = done_ten[t_grid].reshape((m_states, n_ag))
                act_mn = act_ten[t_grid].reshape((m_states, n_ag))
                h_mn = h_ten[t_grid].reshape((m_states, n_ag, -1))
                sub_env_ids = np.tile(np.arange(n_ev, dtype=np.int64), t_grid.size)
                sub_adv_gae = team_adv_raw[t_grid].reshape((m_states,))

                # Stream B (`diag_seed_base`) vs Stream C (`eval_seed_base`) are strictly independent RNG streams
                diag_seed_base, eval_seed_base = derive_stream_seeds(seed, spec_idx, s_val, u_step)
                kb_reset, kb_env, kb_act_old, _ = split_eval_keys(diag_seed_base)
                _, _, ho_tb, ho_ac_h0, ho_last_v = cache["ho_rollout_fn"](
                    old_p, aux["old_critic_params"], kb_reset, kb_env, kb_act_old
                )
                ho_rew_ten = unflatten_actor_axis(np.asarray(ho_tb.reward), n_ag, eval_envs)
                ho_val_ten = unflatten_actor_axis(np.asarray(ho_tb.value), n_ag, eval_envs)
                ho_last_v_en = np.asarray(ho_last_v).reshape((n_ag, eval_envs)).T
                ho_gd_te = unflatten_actor_axis(np.asarray(ho_tb.global_done), n_ag, eval_envs)[:, :, 0].astype(bool)
                ho_adv_gae, _ = compute_shared_team_gae(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, gamma, float(cfg_ctx["GAE_LAMBDA"])
                )
                ho_adv_mc, _, ho_completed_frac = compute_shared_team_mc_advantages(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, gamma
                )
                ho_old_cache = _eval_actor_sequence_logits(actor_net, old_p, ho_ac_h0, ho_tb, use_av)

                # 1. Native candidate (alpha=1.0) reliability & MC continuation benchmark (Stream B MC RNG)
                mc_rng = jax.random.PRNGKey((diag_seed_base + 77) % 2_000_000_000)
                v_mk, qt_mk, qc_mk = cache["mc_eval"](old_p, cand_p, es_sub, obs_sub, done_mn, h_mn, act_mn, mc_rng)
                v_mk_np = np.asarray(v_mk, dtype=np.float64)
                qt_mk_np = np.asarray(qt_mk, dtype=np.float64)
                qc_mk_np = np.asarray(qc_mk, dtype=np.float64)

                v_m = np.mean(v_mk_np, axis=1)
                qt_m = np.mean(qt_mk_np, axis=1)
                qc_m = np.mean(qc_mk_np, axis=1)
                a_mc_m = qt_m - v_m
                g_star_mc_m = qc_m - v_m

                v_se_m = np.std(v_mk_np, axis=1, ddof=1) / math.sqrt(float(n_mc_rollouts))
                qt_se_m = np.std(qt_mk_np, axis=1, ddof=1) / math.sqrt(float(n_mc_rollouts))
                qc_se_m = np.std(qc_mk_np, axis=1, ddof=1) / math.sqrt(float(n_mc_rollouts))

                # Evaluate native alpha=1.0 candidate on full & subsampled ratios under both GAE and MC advantage
                _, old_lp_ta = _eval_actor_sequence_logits(actor_net, old_p, aux["ac_init_hstate"], tb, use_av)
                _, cand_lp_ta = _eval_actor_sequence_logits(actor_net, cand_p, aux["ac_init_hstate"], tb, use_av)
                old_lp4 = unflatten_actor_axis(old_lp_ta, n_ag, n_ev)
                cand_lp4 = unflatten_actor_axis(cand_lp_ta, n_ag, n_ev)
                log_r4 = cand_lp4 - old_lp4
                u4 = np.expm1(log_r4)
                u1_te = np.sum(u4, axis=-1)
                pref4 = np.cumsum(u4, axis=-1)[..., :-1]
                u2_te = np.sum(pref4 * u4[..., 1:], axis=-1)
                ujoint_te = np.exp(np.clip(np.sum(log_r4, axis=-1), -20.0, 20.0)) - 1.0

                u1_m = u1_te[t_grid].reshape((m_states,))
                u2_m = u2_te[t_grid].reshape((m_states,))
                ujoint_m = ujoint_te[t_grid].reshape((m_states,))

                d_native = compute_candidate_passive_diagnostics(
                    actor_network=actor_net,
                    base_actor_params=old_p,
                    cand_actor_params=cand_p,
                    ac_init_hstate=aux["ac_init_hstate"],
                    traj_batch=tb,
                    team_adv_raw=team_adv_raw,
                    team_adv_norm=team_adv_norm,
                    use_avail_actions=use_av,
                    num_agents=n_ag,
                    num_envs=n_ev,
                    clip_eps=clip_eps,
                )
                rec_aud = compute_recurrent_conditioning_audit(
                    actor_network=actor_net,
                    base_actor_params=old_p,
                    cand_actor_params=cand_p,
                    ac_init_hstate=aux["ac_init_hstate"],
                    traj_batch=tb,
                    team_adv_raw=team_adv_raw,
                    use_avail_actions=use_av,
                    num_agents=n_ag,
                    num_envs=n_ev,
                    clip_eps=clip_eps,
                )
                for c_mode, c_vals in rec_aud.items():
                    recurrent_rows.append({
                        "run_id": run_id,
                        "env_name": str(cfg_ctx["ENV_NAME"]),
                        "train_seed": s_val,
                        "update_step": u_step,
                        "alpha": 1.0,
                        "conditioning": c_mode,
                        "n_steps_used": c_vals.get("n_steps_used", 0),
                        "team_kl_mean": c_vals.get("team_kl_mean", float("nan")),
                        "g1": c_vals.get("g1", float("nan")),
                        "i2": c_vals.get("i2", float("nan")),
                        "g2": c_vals.get("g2", float("nan")),
                        "cov_pp": c_vals.get("cov_pp", float("nan")),
                        "max_cand_logp_diff_vs_zero": c_vals.get("max_cand_logp_diff_vs_zero", float("nan")),
                        "max_old_logp_diff_vs_zero": c_vals.get("max_old_logp_diff_vs_zero", float("nan")),
                        "max_cand_logp_diff_stored_vs_zero_post_reset": c_vals.get(
                            "max_cand_logp_diff_stored_vs_zero_post_reset", float("nan")
                        ),
                    })

                ev_native = evaluate_checkpoint_pair(
                    cache["ev_main"], old_p, cand_p, eval_seed=eval_seed_base, gamma=gamma, require_complete_episodes=True
                )

                # Group g_star_mc_m by environment for cluster SE of continuation surrogate
                g_star_env = np.array([float(np.mean(g_star_mc_m[sub_env_ids == e])) for e in range(n_ev)], dtype=np.float64)
                g_star_mean = float(np.mean(g_star_mc_m))
                g_star_env_se = float(np.std(g_star_env, ddof=1) / math.sqrt(float(n_ev)))
                g_star_mc_se = float(math.sqrt(np.mean(v_se_m ** 2 + qc_se_m ** 2) / m_states))

                mc_ref_rows.append({
                    "run_id": run_id,
                    "group_id": f"{run_id}__seed{s_val}",
                    "env_name": str(cfg_ctx["ENV_NAME"]),
                    "train_seed": s_val,
                    "update_step": u_step,
                    "kl_target": -1.0,
                    "alpha": 1.0,
                    "team_kl_mean": d_native["team_kl_mean"],
                    "n_mc_states": m_states,
                    "n_mc_rollouts": n_mc_rollouts,
                    "adv_corr_gae_vs_mc": float(np.corrcoef(sub_adv_gae, a_mc_m)[0, 1]) if np.std(sub_adv_gae) > 1e-12 and np.std(a_mc_m) > 1e-12 else float("nan"),
                    "adv_rmse_gae_vs_mc": float(np.sqrt(np.mean((sub_adv_gae - a_mc_m) ** 2))),
                    "adv_mc_mean_se": float(np.mean(np.sqrt(v_se_m ** 2 + qt_se_m ** 2))),
                    "gae_full_g1": d_native["raw_env_g1"],
                    "gae_full_i2": d_native["raw_env_pair"],
                    "gae_full_g2": d_native["raw_env_g2"],
                    "gae_full_cov_pp": d_native["raw_env_g_cov_pp"],
                    "gae_sub_g1": float(np.mean(sub_adv_gae * u1_m)),
                    "gae_sub_i2": float(np.mean(sub_adv_gae * u2_m)),
                    "gae_sub_g2": float(np.mean(sub_adv_gae * (u1_m + u2_m))),
                    "gae_sub_joint_is": float(np.mean(sub_adv_gae * ujoint_m)),
                    "mc_sub_g1": float(np.mean(a_mc_m * u1_m)),
                    "mc_sub_i2": float(np.mean(a_mc_m * u2_m)),
                    "mc_sub_g2": float(np.mean(a_mc_m * (u1_m + u2_m))),
                    "mc_sub_joint_is": float(np.mean(a_mc_m * ujoint_m)),
                    "g_star_mc": g_star_mean,
                    "g_star_mc_env_se": g_star_env_se,
                    "g_star_mc_rollout_se": g_star_mc_se,
                    "eval_mean_episode_len": ev_native["mean_episode_len"],
                    "eval_diff_step_return": ev_native["diff_step_return"],
                    "eval_diff_step_se": ev_native["diff_step_se"],
                    "eval_diff_complete_disc_ep_return": ev_native["diff_complete_disc_ep_return"],
                    "eval_diff_complete_disc_ep_se": ev_native["diff_complete_disc_ep_se"],
                })

                # Experiment D: Evaluation-label reliability at native alpha=1.0 AND midpoint matched-KL
                a_mid, _, _ = solve_matched_kl_alpha(
                    actor_net, old_p, cand_p, aux["ac_init_hstate"], tb, use_av, n_ag, n_ev, target_kl=0.10
                )
                p_mid = interpolate_actor_params(old_p, cand_p, a_mid)
                d_mid = compute_candidate_passive_diagnostics(
                    actor_network=actor_net,
                    base_actor_params=old_p,
                    cand_actor_params=p_mid,
                    ac_init_hstate=aux["ac_init_hstate"],
                    traj_batch=tb,
                    team_adv_raw=team_adv_raw,
                    team_adv_norm=team_adv_norm,
                    use_avail_actions=use_av,
                    num_agents=n_ag,
                    num_envs=n_ev,
                    clip_eps=clip_eps,
                )
                rel_cands = [("native_a1", 1.0, cand_p, d_native), ("matched_kl010", a_mid, p_mid, d_mid)]
                for clbl, calp, cp_rel, cd_rel in rel_cands:
                    for b_envs in reliability_budgets:
                        ev_fn_b = cache["ev_rel"][int(b_envs)]
                        for rep in range(reliability_replicates):
                            r_seed = eval_seed_base + 10_000 * (rep + 1) + 97 * int(b_envs) + (0 if clbl == "native_a1" else 5)
                            ev_r = evaluate_checkpoint_pair(
                                ev_fn_b, old_p, cp_rel, eval_seed=r_seed, gamma=gamma, require_complete_episodes=True
                            )
                            reliability_rows.append({
                                "run_id": run_id,
                                "group_id": f"{run_id}__seed{s_val}",
                                "env_name": str(cfg_ctx["ENV_NAME"]),
                                "train_seed": s_val,
                                "update_step": u_step,
                                "cand_label": clbl,
                                "alpha": calp,
                                "eval_envs": int(b_envs),
                                "replicate": rep,
                                "diff_step_return": ev_r["diff_step_return"],
                                "diff_step_se": ev_r["diff_step_se"],
                                "diff_complete_disc_ep_return": ev_r["diff_complete_disc_ep_return"],
                                "diff_complete_disc_ep_se": ev_r["diff_complete_disc_ep_se"],
                                "gae_env_g1": cd_rel["raw_env_g1"],
                                "gae_env_g2": cd_rel["raw_env_g2"],
                            })

                # Experiment B: Matched-KL displacement sweep along fixed update ray
                for kl_tgt in kl_targets:
                    alpha_k, kl_ach, reachable = solve_matched_kl_alpha(
                        actor_net, old_p, cand_p, aux["ac_init_hstate"], tb, use_av, n_ag, n_ev, target_kl=float(kl_tgt)
                    )
                    p_k = interpolate_actor_params(old_p, cand_p, alpha_k)
                    d_k = compute_candidate_passive_diagnostics(
                        actor_network=actor_net,
                        base_actor_params=old_p,
                        cand_actor_params=p_k,
                        ac_init_hstate=aux["ac_init_hstate"],
                        traj_batch=tb,
                        team_adv_raw=team_adv_raw,
                        team_adv_norm=team_adv_norm,
                        use_avail_actions=use_av,
                        num_agents=n_ag,
                        num_envs=n_ev,
                        clip_eps=clip_eps,
                    )
                    d_k_ho = compute_candidate_passive_diagnostics(
                        actor_network=actor_net,
                        base_actor_params=old_p,
                        cand_actor_params=p_k,
                        ac_init_hstate=ho_ac_h0,
                        traj_batch=ho_tb,
                        named_advantages={"gae_": ho_adv_gae, "mc_": ho_adv_mc},
                        global_done_te=ho_gd_te,
                        old_logits_logp_cache=ho_old_cache,
                        key_prefix="ho_",
                        use_avail_actions=use_av,
                        num_agents=n_ag,
                        num_envs=eval_envs,
                        clip_eps=clip_eps,
                    )
                    ev_k = evaluate_checkpoint_pair(
                        cache["ev_main"],
                        old_p,
                        p_k,
                        eval_seed=eval_seed_base + int(round(kl_tgt * 10000)),
                        gamma=gamma,
                        require_complete_episodes=True,
                    )

                    # Also evaluate continuation G*_mc and MC advantage surrogates along KL=0.05 and 0.20 displacements
                    if kl_tgt in (0.05, 0.20):
                        _, _, qc_k_mk = cache["mc_eval"](
                            old_p,
                            p_k,
                            es_sub,
                            obs_sub,
                            done_mn,
                            h_mn,
                            act_mn,
                            jax.random.PRNGKey((diag_seed_base + int(kl_tgt * 1000)) % 2_000_000_000),
                        )
                        qc_k_m = np.mean(np.asarray(qc_k_mk, dtype=np.float64), axis=1)
                        g_star_k = float(np.mean(qc_k_m - v_m))
                        _, klp_k_ta = _eval_actor_sequence_logits(actor_net, p_k, aux["ac_init_hstate"], tb, use_av)
                        klp_k4 = unflatten_actor_axis(klp_k_ta, n_ag, n_ev)
                        uk4 = np.expm1(klp_k4 - old_lp4)
                        u1k_m = np.sum(uk4, axis=-1)[t_grid].reshape((m_states,))
                        prefk = np.cumsum(uk4, axis=-1)[..., :-1]
                        u2k_m = np.sum(prefk * uk4[..., 1:], axis=-1)[t_grid].reshape((m_states,))
                        mc_ref_rows.append({
                            "run_id": run_id,
                            "group_id": f"{run_id}__seed{s_val}",
                            "env_name": str(cfg_ctx["ENV_NAME"]),
                            "train_seed": s_val,
                            "update_step": u_step,
                            "kl_target": float(kl_tgt),
                            "alpha": float(alpha_k),
                            "team_kl_mean": d_k["team_kl_mean"],
                            "n_mc_states": m_states,
                            "n_mc_rollouts": n_mc_rollouts,
                            "adv_corr_gae_vs_mc": float(np.corrcoef(sub_adv_gae, a_mc_m)[0, 1]) if np.std(sub_adv_gae) > 1e-12 and np.std(a_mc_m) > 1e-12 else float("nan"),
                            "adv_rmse_gae_vs_mc": float(np.sqrt(np.mean((sub_adv_gae - a_mc_m) ** 2))),
                            "adv_mc_mean_se": float(np.mean(np.sqrt(v_se_m ** 2 + qt_se_m ** 2))),
                            "gae_full_g1": d_k["raw_env_g1"],
                            "gae_full_i2": d_k["raw_env_pair"],
                            "gae_full_g2": d_k["raw_env_g2"],
                            "gae_full_cov_pp": d_k["raw_env_g_cov_pp"],
                            "gae_sub_g1": float(np.mean(sub_adv_gae * u1k_m)),
                            "gae_sub_i2": float(np.mean(sub_adv_gae * u2k_m)),
                            "gae_sub_g2": float(np.mean(sub_adv_gae * (u1k_m + u2k_m))),
                            "gae_sub_joint_is": float("nan"),
                            "mc_sub_g1": float(np.mean(a_mc_m * u1k_m)),
                            "mc_sub_i2": float(np.mean(a_mc_m * u2k_m)),
                            "mc_sub_g2": float(np.mean(a_mc_m * (u1k_m + u2k_m))),
                            "mc_sub_joint_is": float("nan"),
                            "g_star_mc": g_star_k,
                            "g_star_mc_env_se": float("nan"),
                            "g_star_mc_rollout_se": float("nan"),
                            "eval_mean_episode_len": ev_k["mean_episode_len"],
                            "eval_diff_step_return": ev_k["diff_step_return"],
                            "eval_diff_step_se": ev_k["diff_step_se"],
                            "eval_diff_complete_disc_ep_return": ev_k["diff_complete_disc_ep_return"],
                            "eval_diff_complete_disc_ep_se": ev_k["diff_complete_disc_ep_se"],
                        })

                    matched_kl_rows.append({
                        "run_id": run_id,
                        "group_id": f"{run_id}__seed{s_val}",
                        "env_name": str(cfg_ctx["ENV_NAME"]),
                        "train_seed": s_val,
                        "diag_seed": diag_seed_base,
                        "eval_seed": eval_seed_base + int(round(kl_tgt * 10000)),
                        "update_step": u_step,
                        "kl_target": float(kl_tgt),
                        "alpha": float(alpha_k),
                        "kl_achieved": float(kl_ach),
                        "kl_reachable": bool(reachable),
                        "team_kl_mean": d_k["team_kl_mean"],
                        "chi2_sum_mean": d_k["chi2_sum_mean"],
                        "clip_frac_unshuffled": d_k["clip_frac_unshuffled"],
                        "ess_fraction": d_k["ess_fraction"],
                        "max_joint_ratio": d_k["max_joint_ratio"],
                        "raw_joint_is": d_k["raw_joint_is"],
                        "raw_env_g1": d_k["raw_env_g1"],
                        "raw_env_pair": d_k["raw_env_pair"],
                        "raw_env_g2": d_k["raw_env_g2"],
                        "raw_env_g_cov_pp": d_k["raw_env_g_cov_pp"],
                        "raw_env_g1_se": d_k["raw_env_g1_se"],
                        "raw_env_g2_se": d_k["raw_env_g2_se"],
                        "raw_env_se_cov_pp": d_k["raw_env_se_cov_pp"],
                        "ho_completed_step_frac": ho_completed_frac,
                        "ho_team_kl_mean": d_k_ho["ho_team_kl_mean"],
                        "ho_gae_ep_g1": d_k_ho["ho_gae_ep_g1"],
                        "ho_gae_ep_pair": d_k_ho["ho_gae_ep_pair"],
                        "ho_gae_ep_g2": d_k_ho["ho_gae_ep_g2"],
                        "ho_gae_ep_g_cov_pp": d_k_ho["ho_gae_ep_g_cov_pp"],
                        "ho_mc_ep_g1": d_k_ho["ho_mc_ep_g1"],
                        "ho_mc_ep_pair": d_k_ho["ho_mc_ep_pair"],
                        "ho_mc_ep_g2": d_k_ho["ho_mc_ep_g2"],
                        "ho_mc_ep_g_cov_pp": d_k_ho["ho_mc_ep_g_cov_pp"],
                        "ho_mc_joint_is": d_k_ho["ho_mc_joint_is"],
                        "train_heldout_surrogate_gap_g1": float(d_k["raw_ep_g1"] - d_k_ho["ho_gae_ep_g1"]),
                        "train_heldout_surrogate_gap_g2": float(d_k["raw_ep_g2"] - d_k_ho["ho_gae_ep_g2"]),
                        "gae_mc_surrogate_gap_g2": float(d_k_ho["ho_gae_ep_g2"] - d_k_ho["ho_mc_ep_g2"]),
                        "eval_diff_step_return": ev_k["diff_step_return"],
                        "eval_diff_step_se": ev_k["diff_step_se"],
                        "eval_diff_complete_disc_ep_return": ev_k["diff_complete_disc_ep_return"],
                        "eval_diff_complete_disc_ep_se": ev_k["diff_complete_disc_ep_se"],
                        "eval_diff_complete_ep_return": ev_k["diff_complete_ep_return"],
                        "eval_diff_complete_ep_se": ev_k["diff_complete_ep_se"],
                        "eval_diff_win_rate": ev_k["diff_win_rate"],
                        "eval_diff_win_se": ev_k["diff_win_se"],
                    })

            run_mappo_instrumented(
                train_cfg,
                jax.random.PRNGKey(s_val),
                diag_updates=diag_updates,
                on_update_snapshot=_on_snap,
                capture_rollout_states=True,
            )

    write_csv(output_dir / "matched_kl_interpolation.csv", matched_kl_rows)
    write_csv(output_dir / "mc_continuation_reference.csv", mc_ref_rows)
    write_csv(output_dir / "recurrent_conditioning_audit.csv", recurrent_rows)
    write_csv(output_dir / "label_reliability_replicates.csv", reliability_rows)

    summary = summarize_transfer_diagnostics(
        matched_kl_rows, mc_ref_rows, recurrent_rows, reliability_rows, output_dir
    )
    return summary


def summarize_transfer_diagnostics(
    matched_kl_rows: list[dict[str, Any]],
    mc_ref_rows: list[dict[str, Any]],
    recurrent_rows: list[dict[str, Any]],
    reliability_rows: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Summarize Experiments B, C, D and recurrent audit into tables and Markdown."""

    def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
        fin = np.isfinite(x) & np.isfinite(y)
        x, y = x[fin], y[fin]
        if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    def _cv_drmse_by_group(g_ids: np.ndarray, x_base: np.ndarray, x_alt: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
        # Leave-one-group-out OLS delta RMSE: [1, KL, G1] vs [1, KL, G1, alt]
        u_g, inv = np.unique(g_ids, return_inverse=True)
        n_g = u_g.size
        if n_g < 2:
            return float("nan"), float("nan"), float("nan")
        p1 = np.empty_like(y)
        p2 = np.empty_like(y)
        for g in range(n_g):
            te = inv == g
            tr = ~te
            b1 = _fit_ols(x_base[tr], y[tr], ridge=1e-4)
            b2 = _fit_ols(x_alt[tr], y[tr], ridge=1e-4)
            p1[te] = x_base[te] @ b1
            p2[te] = x_alt[te] @ b2
        r1 = float(np.sqrt(np.mean((p1 - y) ** 2)))
        r2 = float(np.sqrt(np.mean((p2 - y) ** 2)))
        return r1, r2, r2 - r1

    # Summarize Experiment B by env and KL target
    kl_sum_rows: list[dict[str, Any]] = []
    envs_b = ["all"] + sorted({str(r["env_name"]) for r in matched_kl_rows})
    kls_b = sorted({float(r["kl_target"]) for r in matched_kl_rows})
    for ev in envs_b:
        for kl_t in kls_b:
            sub = [
                r for r in matched_kl_rows
                if float(r["kl_target"]) == kl_t and (ev == "all" or str(r["env_name"]) == ev)
            ]
            if not sub:
                continue
            gids = np.array([r["group_id"] for r in sub], dtype=object)
            kl_v = np.array([float(r["team_kl_mean"]) for r in sub], dtype=np.float64)
            g1 = np.array([float(r["raw_env_g1"]) for r in sub], dtype=np.float64)
            i2 = np.array([float(r["raw_env_pair"]) for r in sub], dtype=np.float64)
            g2 = np.array([float(r["raw_env_g2"]) for r in sub], dtype=np.float64)
            cpp = np.array([float(r["raw_env_g_cov_pp"]) for r in sub], dtype=np.float64)
            jis = np.array([float(r["raw_joint_is"]) for r in sub], dtype=np.float64)
            ess = np.array([float(r["ess_fraction"]) for r in sub], dtype=np.float64)
            dy_s = np.array([float(r["eval_diff_step_return"]) for r in sub], dtype=np.float64)
            dy_d = np.array([float(r["eval_diff_complete_disc_ep_return"]) for r in sub], dtype=np.float64)
            reach = float(np.mean([bool(r["kl_reachable"]) for r in sub]))
            ones = np.ones(len(sub), dtype=np.float64)
            r1_cv, r2_cv, dr_cv = _cv_drmse_by_group(
                gids, np.column_stack([ones, kl_v, g1]), np.column_stack([ones, kl_v, g1, i2]), dy_d
            )
            ho_extra: dict[str, Any] = {}
            if "ho_mc_ep_g1" in sub[0]:
                ho_gae_g1 = np.array([float(r["ho_gae_ep_g1"]) for r in sub], dtype=np.float64)
                ho_gae_g2 = np.array([float(r["ho_gae_ep_g2"]) for r in sub], dtype=np.float64)
                ho_mc_g1 = np.array([float(r["ho_mc_ep_g1"]) for r in sub], dtype=np.float64)
                ho_mc_i2 = np.array([float(r["ho_mc_ep_pair"]) for r in sub], dtype=np.float64)
                ho_mc_g2 = np.array([float(r["ho_mc_ep_g2"]) for r in sub], dtype=np.float64)
                ho_mc_cpp = np.array([float(r["ho_mc_ep_g_cov_pp"]) for r in sub], dtype=np.float64)
                ho_mc_jis = np.array([float(r["ho_mc_joint_is"]) for r in sub], dtype=np.float64)
                ho_kl = np.array([float(r["ho_team_kl_mean"]) for r in sub], dtype=np.float64)
                _, _, ho_mc_dr = _cv_drmse_by_group(
                    gids,
                    np.column_stack([ones, ho_kl, ho_mc_g1]),
                    np.column_stack([ones, ho_kl, ho_mc_g1, ho_mc_i2]),
                    dy_d,
                )
                ho_extra = {
                    "r_ho_gae_g1_vs_disc_ep": _corr(ho_gae_g1, dy_d),
                    "r_ho_gae_g2_vs_disc_ep": _corr(ho_gae_g2, dy_d),
                    "r_ho_mc_g1_vs_disc_ep": _corr(ho_mc_g1, dy_d),
                    "r_ho_mc_g2_vs_disc_ep": _corr(ho_mc_g2, dy_d),
                    "r_ho_mc_covpp_vs_disc_ep": _corr(ho_mc_cpp, dy_d),
                    "r_ho_mc_jis_vs_disc_ep": _corr(ho_mc_jis, dy_d),
                    "r_ho_mc_g2_vs_step": _corr(ho_mc_g2, dy_s),
                    "cv_drmse_ho_mc_m2_vs_m1_disc": ho_mc_dr,
                }
            kl_sum_rows.append({
                "env_name": ev,
                "kl_target": kl_t,
                "n_points": len(sub),
                "reachable_frac": reach,
                "mean_alpha": float(np.mean([float(r["alpha"]) for r in sub])),
                "mean_kl_achieved": float(np.mean(kl_v)),
                "mean_ess": float(np.nanmean(ess)),
                "mean_abs_i2": float(np.mean(np.abs(i2))),
                "mean_abs_g1": float(np.mean(np.abs(g1))),
                "r_g1_vs_disc_ep": _corr(g1, dy_d),
                "r_g2_vs_disc_ep": _corr(g2, dy_d),
                "r_covpp_vs_disc_ep": _corr(cpp, dy_d),
                "r_jis_vs_disc_ep": _corr(jis, dy_d),
                "r_i2_vs_residual": _corr(i2, dy_d),
                "cv_rmse_m1_disc": r1_cv,
                "cv_rmse_m2_disc": r2_cv,
                "cv_drmse_m2_vs_m1_disc": dr_cv,
                "r_g1_vs_step": _corr(g1, dy_s),
                "r_g2_vs_step": _corr(g2, dy_s),
                **ho_extra,
            })
    write_csv(output_dir / "matched_kl_summary.csv", kl_sum_rows)

    # Summarize Experiment C
    mc_sum_rows: list[dict[str, Any]] = []
    for ev in ["all"] + sorted({str(r["env_name"]) for r in mc_ref_rows}):
        sub = [r for r in mc_ref_rows if ev == "all" or str(r["env_name"]) == ev]
        if not sub:
            continue
        adv_c = np.array([float(r["adv_corr_gae_vs_mc"]) for r in sub], dtype=np.float64)
        dy_d = np.array([float(r["eval_diff_complete_disc_ep_return"]) for r in sub], dtype=np.float64)
        ep_len = np.array([float(r["eval_mean_episode_len"]) for r in sub], dtype=np.float64)
        g_star = np.array([float(r["g_star_mc"]) for r in sub], dtype=np.float64)
        gae_g1 = np.array([float(r["gae_sub_g1"]) for r in sub], dtype=np.float64)
        gae_g2 = np.array([float(r["gae_sub_g2"]) for r in sub], dtype=np.float64)
        mc_g1 = np.array([float(r["mc_sub_g1"]) for r in sub], dtype=np.float64)
        mc_i2 = np.array([float(r["mc_sub_i2"]) for r in sub], dtype=np.float64)
        mc_g2 = np.array([float(r["mc_sub_g2"]) for r in sub], dtype=np.float64)
        gae_i2 = np.array([float(r["gae_sub_i2"]) for r in sub], dtype=np.float64)

        mc_sum_rows.append({
            "env_name": ev,
            "n_points": len(sub),
            "mean_adv_corr_gae_vs_mc": float(np.nanmean(adv_c)),
            "mean_adv_rmse_gae_vs_mc": float(np.nanmean([float(r["adv_rmse_gae_vs_mc"]) for r in sub])),
            "mean_abs_gae_i2": float(np.nanmean(np.abs(gae_i2))),
            "mean_abs_mc_i2": float(np.nanmean(np.abs(mc_i2))),
            "corr_gae_i2_vs_mc_i2": _corr(gae_i2, mc_i2),
            "corr_mc_g2_vs_g_star_mc": _corr(mc_g2, g_star),
            "corr_mc_g1_vs_g_star_mc": _corr(mc_g1, g_star),
            "corr_gae_g1_vs_g_star_mc": _corr(gae_g1, g_star),
            "corr_gae_g2_vs_g_star_mc": _corr(gae_g2, g_star),
            "corr_g_star_mc_vs_disc_ep": _corr(g_star, dy_d),
            "corr_mc_g1_vs_disc_ep": _corr(mc_g1, dy_d),
            "corr_mc_g2_vs_disc_ep": _corr(mc_g2, dy_d),
            "corr_gae_g1_vs_disc_ep": _corr(gae_g1, dy_d),
            "corr_gae_g2_vs_disc_ep": _corr(gae_g2, dy_d),
            "rmse_mc_g1_vs_g_star": float(np.sqrt(np.mean((mc_g1 - g_star) ** 2))),
            "rmse_mc_g2_vs_g_star": float(np.sqrt(np.mean((mc_g2 - g_star) ** 2))),
            "rmse_gae_g1_vs_g_star": float(np.sqrt(np.mean((gae_g1 - g_star) ** 2))),
            "rmse_gae_g2_vs_g_star": float(np.sqrt(np.mean((gae_g2 - g_star) ** 2))),
            "mean_abs_scale_ratio_ep_vs_gstar": float(np.mean(np.abs(dy_d)) / max(1e-12, float(np.mean(np.abs(g_star))))),
            "mean_ep_len": float(np.mean(ep_len)),
        })
    write_csv(output_dir / "mc_continuation_summary.csv", mc_sum_rows)

    # Summarize Experiment D label reliability
    rel_sum_rows: list[dict[str, Any]] = []
    if reliability_rows:
        combos = sorted({(str(r["env_name"]), str(r["cand_label"]), int(r["eval_envs"])) for r in reliability_rows})
        for ev, clbl, nb in combos:
            sub = [
                r for r in reliability_rows
                if str(r["env_name"]) == ev and str(r["cand_label"]) == clbl and int(r["eval_envs"]) == nb
            ]
            # Group by checkpoint (train_seed, update_step) across replicates
            ckpts = sorted({(int(r["train_seed"]), int(r["update_step"])) for r in sub})
            reps = sorted({int(r["replicate"]) for r in sub})
            mat_d = np.full((len(ckpts), len(reps)), np.nan)
            mat_se = np.full((len(ckpts), len(reps)), np.nan)
            mat_s = np.full((len(ckpts), len(reps)), np.nan)
            ck_map = {ck: i for i, ck in enumerate(ckpts)}
            rp_map = {rp: j for j, rp in enumerate(reps)}
            for r in sub:
                i = ck_map[(int(r["train_seed"]), int(r["update_step"]))]
                j = rp_map[int(r["replicate"])]
                mat_d[i, j] = float(r["diff_complete_disc_ep_return"])
                mat_se[i, j] = float(r["diff_complete_disc_ep_se"])
                mat_s[i, j] = float(r["diff_step_return"])

            pair_corrs = []
            sign_agree = []
            conf_flip = []
            for a in range(len(reps)):
                for b in range(a + 1, len(reps)):
                    c_ab = _corr(mat_d[:, a], mat_d[:, b])
                    if c_ab is not None:
                        pair_corrs.append(c_ab)
                    sign_agree.append(float(np.mean((mat_d[:, a] > 0) == (mat_d[:, b] > 0))))
                    ca = np.where(mat_d[:, a] > 1.96 * mat_se[:, a], 1, np.where(mat_d[:, a] < -1.96 * mat_se[:, a], -1, 0))
                    cb = np.where(mat_d[:, b] > 1.96 * mat_se[:, b], 1, np.where(mat_d[:, b] < -1.96 * mat_se[:, b], -1, 0))
                    both_res = (ca != 0) & (cb != 0)
                    if np.any(both_res):
                        conf_flip.append(float(np.mean(ca[both_res] != cb[both_res])))

            within_sd = float(np.sqrt(np.mean(np.var(mat_d, axis=1, ddof=1))))
            mean_rep_se = float(np.mean(mat_se))
            mean_corr = float(np.mean(pair_corrs)) if pair_corrs else float("nan")
            y_pool = np.mean(mat_d, axis=1)
            g1_v = np.array([
                next(float(r["gae_env_g1"]) for r in sub if (int(r["train_seed"]), int(r["update_step"])) == ck and int(r["replicate"]) == reps[0])
                for ck in ckpts
            ])
            g2_v = np.array([
                next(float(r["gae_env_g2"]) for r in sub if (int(r["train_seed"]), int(r["update_step"])) == ck and int(r["replicate"]) == reps[0])
                for ck in ckpts
            ])
            rel_sum_rows.append({
                "env_name": ev,
                "cand_label": clbl,
                "eval_envs": nb,
                "n_checkpoints": len(ckpts),
                "n_replicates": len(reps),
                "mean_crn_se_disc": mean_rep_se,
                "emp_within_ckpt_sd_disc": within_sd,
                "se_calibration_ratio": within_sd / max(1e-12, mean_rep_se),
                "mean_replicate_corr_disc": mean_corr,
                "implied_corr_ceiling_single": math.sqrt(max(0.0, mean_corr)) if math.isfinite(mean_corr) else float("nan"),
                "raw_sign_agreement": float(np.mean(sign_agree)) if sign_agree else float("nan"),
                "resolved_sign_flip_rate": float(np.mean(conf_flip)) if conf_flip else 0.0,
                "pooled_corr_g1": _corr(g1_v, y_pool),
                "pooled_corr_g2": _corr(g2_v, y_pool),
                "single_rep0_corr_g1": _corr(g1_v, mat_d[:, 0]),
                "single_rep0_corr_g2": _corr(g2_v, mat_d[:, 0]),
            })
    write_csv(output_dir / "label_reliability_summary.csv", rel_sum_rows)

    # Summarize recurrent conditioning audit
    rec_sum_rows: list[dict[str, Any]] = []
    for ev in ["all"] + sorted({str(r["env_name"]) for r in recurrent_rows}):
        for cm in ("stored_carry", "zero_carry", "burnin", "post_reset_full_episode"):
            sub = [r for r in recurrent_rows if r["conditioning"] == cm and (ev == "all" or r["env_name"] == ev)]
            if not sub:
                continue
            rec_sum_rows.append({
                "env_name": ev,
                "conditioning": cm,
                "n": len(sub),
                "mean_kl": float(np.nanmean([float(r["team_kl_mean"]) for r in sub])),
                "mean_g1": float(np.nanmean([float(r["g1"]) for r in sub])),
                "mean_i2": float(np.nanmean([float(r["i2"]) for r in sub])),
                "mean_cov_pp": float(np.nanmean([float(r["cov_pp"]) for r in sub])),
            })
    write_csv(output_dir / "recurrent_conditioning_summary.csv", rec_sum_rows)

    lines = [
        "# PR #4.1 Empirical Diagnostics: Experiments B, C, D & Recurrent Audit",
        "",
        "## Experiment B — Matched-KL Parameter Interpolation (`theta_old + alpha * dtheta`)",
        "",
        "| Env | KL Target | n | Reach (%) | Mean `alpha` | ESS | `|I2|` | `r(g1, dy_d)` | `r(g2, dy_d)` | `r(cov_pp, dy_d)` | OOS `d_RMSE(M2-M1)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in kl_sum_rows:
        rg1 = f"{r['r_g1_vs_disc_ep']:+.3f}" if r["r_g1_vs_disc_ep"] is not None else "—"
        rg2 = f"{r['r_g2_vs_disc_ep']:+.3f}" if r["r_g2_vs_disc_ep"] is not None else "—"
        rcp = f"{r['r_covpp_vs_disc_ep']:+.3f}" if r["r_covpp_vs_disc_ep"] is not None else "—"
        lines.append(
            f"| `{r['env_name']}` | {r['kl_target']:.3f} | {r['n_points']} | {100.0 * r['reachable_frac']:.0f}% | "
            f"{r['mean_alpha']:.2f} | {r['mean_ess']:.3f} | {r['mean_abs_i2']:.4f} | {rg1} | {rg2} | {rcp} | {r['cv_drmse_m2_vs_m1_disc']:+.5f} |"
        )

    lines.extend([
        "",
        "## Experiment C — Higher-Budget Rollout Continuation MC Reference vs GAE",
        "",
        "| Env | n | `r(A_gae, A_mc)` | `|I2_gae|` | `|I2_mc|` | `r(I2_gae, I2_mc)` | `r(mc_g2, G*_mc)` | `r(mc_g1, G*_mc)` | `r(G*_mc, dJ)` | `r(mc_g1, dJ)` | `r(mc_g2, dJ)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in mc_sum_rows:
        def _f(k: str) -> str:
            v = r[k]
            return f"{v:+.3f}" if v is not None and math.isfinite(v) else "—"
        lines.append(
            f"| `{r['env_name']}` | {r['n_points']} | {r['mean_adv_corr_gae_vs_mc']:+.3f} | {r['mean_abs_gae_i2']:.4f} | "
            f"{r['mean_abs_mc_i2']:.4f} | {_f('corr_gae_i2_vs_mc_i2')} | {_f('corr_mc_g2_vs_g_star_mc')} | "
            f"{_f('corr_mc_g1_vs_g_star_mc')} | {_f('corr_g_star_mc_vs_disc_ep')} | {_f('corr_mc_g1_vs_disc_ep')} | {_f('corr_mc_g2_vs_disc_ep')} |"
        )

    lines.extend([
        "",
        "## Experiment D — Paired Evaluation-Label Reliability Across Budgets",
        "",
        "| Env | Cand | Eval Envs | Mean CRN SE | Emp SD | SD/SE | Replicate `r` | Sign Agree | `r(g1, pool)` | `r(g2, pool)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rel_sum_rows:
        pg1 = f"{r['pooled_corr_g1']:+.3f}" if r["pooled_corr_g1"] is not None else "—"
        pg2 = f"{r['pooled_corr_g2']:+.3f}" if r["pooled_corr_g2"] is not None else "—"
        lines.append(
            f"| `{r['env_name']}` | `{r['cand_label']}` | {r['eval_envs']} | {r['mean_crn_se_disc']:.4f} | "
            f"{r['emp_within_ckpt_sd_disc']:.4f} | {r['se_calibration_ratio']:.2f} | {r['mean_replicate_corr_disc']:+.3f} | "
            f"{100.0 * r['raw_sign_agreement']:.1f}% | {pg1} | {pg2} |"
        )

    lines.extend([
        "",
        "## Recurrent Conditioning Convention Audit",
        "",
        "| Env | Conditioning | n | Mean KL | Mean G1 | Mean I2 | Mean Cov-PP |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in rec_sum_rows:
        lines.append(
            f"| `{r['env_name']}` | `{r['conditioning']}` | {r['n']} | {r['mean_kl']:.5f} | {r['mean_g1']:.5f} | {r['mean_i2']:.5f} | {r['mean_cov_pp']:.5f} |"
        )

    (output_dir / "transfer_report.md").write_text("\n".join(lines) + "\n")
    return {
        "matched_kl_summary": kl_sum_rows,
        "mc_summary": mc_sum_rows,
        "reliability_summary": rel_sum_rows,
        "recurrent_summary": rec_sum_rows,
        "report_path": str(output_dir / "transfer_report.md"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run PR #4.1 MPE transfer-failure diagnostics (Experiments B, C, D).")
    p.add_argument("--output", type=Path, default=Path("results/pr41_transfer_mpe"))
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--eval-envs", type=int, default=128)
    p.add_argument("--mc-slices", type=int, default=16)
    p.add_argument("--mc-rollouts", type=int, default=16)
    args = p.parse_args()
    res = run_mpe_transfer_diagnostics(
        args.output,
        seed=args.seed,
        eval_envs=args.eval_envs,
        n_mc_time_slices=args.mc_slices,
        n_mc_rollouts=args.mc_rollouts,
    )
    print(f"Wrote PR #4.1 transfer failure diagnostics to {res['report_path']}")


if __name__ == "__main__":
    main()
