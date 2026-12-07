"""PR #5.1 Neural OC-MAPPO passive instrumentation runner (Stages A, B, C)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import jax
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import numpy as np

from ..pr5_diagnostics import categorical_kl_and_chi2_exact
from .baseline import (
    _build_mappo_components,
    count_params,
    default_mpe_config,
    prepare_mappo_env,
    run_mappo_instrumented,
)
from .diagnostics import (
    _eval_actor_sequence_logits,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    unflatten_actor_axis,
)
from .eval import (
    derive_stream_seeds,
    evaluate_candidate_against_cached_old,
    make_crn_evaluator,
    make_heldout_old_rollout_fn,
    split_eval_keys,
)
from .neural_grad_cov import compute_neural_gradient_diagnostics
from .neural_oc_analysis import analyze_neural_oc_results


def _tree_index(tree: Any, idx: int) -> Any:
    return jax.tree.map(lambda x: x[idx], tree)


def _effective_lr(cfg: dict[str, Any], update_step: int) -> float:
    lr = float(cfg["LR"])
    if not bool(cfg.get("ANNEAL_LR", True)):
        return lr
    frac = max(0.0, 1.0 - float(update_step) / float(max(int(cfg["NUM_UPDATES"]), 1)))
    return float(lr * frac)


def _surrogate_and_divergences(
    *,
    old_logits: np.ndarray,
    old_logp: np.ndarray,
    cand_logits: np.ndarray,
    cand_logp: np.ndarray,
    adv_norm_te: np.ndarray,
    num_agents: int,
    num_envs: int,
    clip_eps: float,
    active_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute first-order surrogate, clipped PPO objective, exact categorical KL/chi2, and ratio stats."""
    t_steps = old_logp.shape[0]
    old_lp_ten = unflatten_actor_axis(old_logp, num_agents, num_envs)
    cand_lp_ten = unflatten_actor_axis(cand_logp, num_agents, num_envs)
    logratio = cand_lp_ten - old_lp_ten
    ratio = np.exp(np.clip(logratio, -20.0, 20.0))

    adv = adv_norm_te[:, :, None]
    unclipped = ratio * adv
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv

    if active_mask is not None:
        w = unflatten_actor_axis(active_mask.astype(np.float64), num_agents, num_envs)
        w_sum = max(float(np.sum(w)), 1.0)
        g1 = float(np.sum(((ratio - 1.0) * adv) * w) / w_sum)
        ppo_clip = float(np.sum((np.minimum(unclipped, clipped) - adv) * w) / w_sum)
        clip_frac = float(np.sum((np.abs(ratio - 1.0) > clip_eps) * w) / w_sum)
    else:
        g1 = float(np.mean((ratio - 1.0) * adv))
        ppo_clip = float(np.mean(np.minimum(unclipped, clipped) - adv))
        clip_frac = float(np.mean(np.abs(ratio - 1.0) > clip_eps))

    # Exact categorical KL & chi2 from softmax probabilities
    old_l = old_logits - np.max(old_logits, axis=-1, keepdims=True)
    p = np.exp(old_l)
    p = p / np.sum(p, axis=-1, keepdims=True)

    cand_l = cand_logits - np.max(cand_logits, axis=-1, keepdims=True)
    q = np.exp(cand_l)
    q = q / np.sum(q, axis=-1, keepdims=True)

    p_flat = p.reshape((-1, p.shape[-1]))
    q_flat = q.reshape((-1, q.shape[-1]))
    if active_mask is not None:
        m_flat = active_mask.reshape((-1,)) > 0
        if np.any(m_flat):
            p_flat = p_flat[m_flat]
            q_flat = q_flat[m_flat]

    div = categorical_kl_and_chi2_exact(p_flat, q_flat)
    r_flat = ratio.reshape((-1,))
    ess_frac = float((np.mean(r_flat) ** 2) / max(np.mean(r_flat ** 2), 1e-18))

    return {
        "g1": g1,
        "ppo_clip": ppo_clip,
        "clip_frac": clip_frac,
        "forward_kl": float(div["kl_p_q"]),
        "reverse_kl": float(div["kl_q_p"]),
        "chi2_q_p": float(div["chi2_q_p"]),
        "ess_fraction": ess_frac,
    }


def _run_limited_logo_refits(
    *,
    actor_net: Any,
    old_actor_params: Any,
    old_actor_opt_state: Any,
    ac_init_hstate: jax.Array,
    traj_batch: Any,
    adv_norm_te: np.ndarray,
    cfg: dict[str, Any],
    use_avail: bool,
    rng_seed: int,
    n_groups: int = 4,
) -> list[dict[str, float]]:
    """Run K-fold leave-one-trajectory-group-out neural refits as expensive optimism reference."""
    import optax
    from flax.training.train_state import TrainState

    num_envs = int(cfg["NUM_ENVS"])
    num_agents = int(cfg["NUM_AGENTS"])
    n_ep = int(cfg["UPDATE_EPOCHS"])
    clip_eps = float(cfg["CLIP_EPS_EFF"])
    ent_coef = float(cfg["ENT_COEF"])
    if num_envs < n_groups or num_envs % n_groups != 0:
        n_groups = math.gcd(num_envs, n_groups) if num_envs >= 2 else 1
    if n_groups < 2:
        return []
    group_size = num_envs // n_groups

    def _lr_fn(_count):
        return float(cfg["LR"])

    lr = _lr_fn if not bool(cfg.get("ANNEAL_LR", True)) else float(cfg["LR"])
    actor_tx = optax.chain(optax.clip_by_global_norm(cfg["MAX_GRAD_NORM"]), optax.adam(lr, eps=1e-5))

    # Reshape (T, N*E, ...) -> (T, N, E, ...)
    t_steps = traj_batch.obs.shape[0]
    obs_tne = np.asarray(traj_batch.obs).reshape((t_steps, num_agents, num_envs, -1))
    done_tne = np.asarray(traj_batch.done).reshape((t_steps, num_agents, num_envs))
    act_tne = np.asarray(traj_batch.action).reshape((t_steps, num_agents, num_envs))
    logp_tne = np.asarray(traj_batch.log_prob).reshape((t_steps, num_agents, num_envs))
    avail_tne = np.asarray(traj_batch.avail_actions).reshape((t_steps, num_agents, num_envs, -1))
    ih_ne = np.asarray(ac_init_hstate).reshape((num_agents, num_envs, -1))
    adv_tne = np.broadcast_to(adv_norm_te[:, None, :], (t_steps, num_agents, num_envs))

    train_sums = np.zeros(n_ep + 1, dtype=np.float64)
    val_sums = np.zeros(n_ep + 1, dtype=np.float64)

    for g in range(n_groups):
        val_idx = np.arange(g * group_size, (g + 1) * group_size)
        tr_idx = np.setdiff1d(np.arange(num_envs), val_idx)

        def _slice_envs(idx_arr):
            n_e = len(idx_arr)
            return {
                "obs": jnp.asarray(obs_tne[:, :, idx_arr].reshape((t_steps, num_agents * n_e, -1))),
                "done": jnp.asarray(done_tne[:, :, idx_arr].reshape((t_steps, num_agents * n_e))),
                "act": jnp.asarray(act_tne[:, :, idx_arr].reshape((t_steps, num_agents * n_e))),
                "logp": jnp.asarray(logp_tne[:, :, idx_arr].reshape((t_steps, num_agents * n_e))),
                "avail": jnp.asarray(avail_tne[:, :, idx_arr].reshape((t_steps, num_agents * n_e, -1))),
                "ih": jnp.asarray(ih_ne[:, idx_arr].reshape((num_agents * n_e, -1))),
                "adv": jnp.asarray(adv_tne[:, :, idx_arr].reshape((t_steps, num_agents * n_e))),
            }

        tr = _slice_envs(tr_idx)
        vl = _slice_envs(val_idx)
        ts = TrainState.create(apply_fn=actor_net.apply, params=old_actor_params, tx=actor_tx)
        ts = ts.replace(opt_state=old_actor_opt_state)

        @jax.jit
        def _eval_g1(params, batch):
            ac_in = (batch["obs"], batch["done"], batch["avail"]) if use_avail else (batch["obs"], batch["done"])
            _, pi = actor_net.apply(params, batch["ih"], ac_in)
            lp = pi.log_prob(batch["act"])
            ratio = jnp.exp(lp - batch["logp"])
            return jnp.mean((ratio - 1.0) * batch["adv"])

        @jax.jit
        def _epoch_step(train_state, perm_key):
            n_tr_actors = tr["ih"].shape[0]
            n_mb = min(int(cfg["NUM_MINIBATCHES"]), n_tr_actors)
            while n_tr_actors % n_mb != 0 and n_mb > 1:
                n_mb -= 1
            perm = jax.random.permutation(perm_key, n_tr_actors)
            mb_size = n_tr_actors // n_mb

            def _loss_fn(params, mb_idx):
                ac_in = (
                    (tr["obs"][:, mb_idx], tr["done"][:, mb_idx], tr["avail"][:, mb_idx])
                    if use_avail
                    else (tr["obs"][:, mb_idx], tr["done"][:, mb_idx])
                )
                _, pi = actor_net.apply(params, tr["ih"][mb_idx], ac_in)
                lp = pi.log_prob(tr["act"][:, mb_idx])
                ratio = jnp.exp(lp - tr["logp"][:, mb_idx])
                gae_n = tr["adv"][:, mb_idx]
                l1 = ratio * gae_n
                l2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * gae_n
                loss_actor = -jnp.minimum(l1, l2).mean()
                return loss_actor - ent_coef * pi.entropy().mean()

            for m in range(n_mb):
                mb_idx = perm[m * mb_size : (m + 1) * mb_size]
                grads = jax.grad(_loss_fn)(train_state.params, mb_idx)
                train_state = train_state.apply_gradients(grads=grads)
            return train_state

        train_sums[0] += float(_eval_g1(ts.params, tr))
        val_sums[0] += float(_eval_g1(ts.params, vl))
        rng = jax.random.PRNGKey(rng_seed + g * 97)
        for ep in range(1, n_ep + 1):
            rng, k_perm = jax.random.split(rng)
            ts = _epoch_step(ts, k_perm)
            train_sums[ep] += float(_eval_g1(ts.params, tr))
            val_sums[ep] += float(_eval_g1(ts.params, vl))

    rows = []
    for ep in range(n_ep + 1):
        tr_mean = float(train_sums[ep] / n_groups)
        vl_mean = float(val_sums[ep] / n_groups)
        rows.append({
            "actor_epoch": ep,
            "logo_train_g1": tr_mean,
            "logo_val_g1": vl_mean,
            "logo_optimism_ref": float(tr_mean - vl_mean),
        })
    return rows


def run_neural_oc_experiment(config_spec: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Execute passive PR #5.1 Neural OC-MAPPO diagnostics across configured runs/seeds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(config_spec.get("seed", 0))
    runs = config_spec["runs"]

    checkpoint_rows: list[dict[str, Any]] = []
    logo_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for run_idx, run_cfg in enumerate(runs):
        run_id = str(run_cfg["run_id"])
        regime = str(run_cfg.get("regime", "nominal"))
        seeds = [int(s) for s in run_cfg.get("seeds", [0])]
        mappo_overrides = dict(run_cfg.get("mappo", {}))
        eval_envs = int(run_cfg.get("eval_envs", 32))
        eval_steps = int(run_cfg.get("eval_steps", 64))
        max_diag_updates = int(run_cfg.get("max_diag_updates", 4))
        max_logo_updates = int(run_cfg.get("max_logo_updates", 1))
        logo_groups = int(run_cfg.get("logo_groups", 4))
        n_proj = int(run_cfg.get("grad_sketch_proj", 64))

        for s_val in seeds:
            train_cfg = default_mpe_config(**mappo_overrides, SEED=s_val)
            _, cfg_eff, _ = prepare_mappo_env(train_cfg)
            n_up = int(cfg_eff["NUM_UPDATES"])
            if max_diag_updates >= n_up:
                diag_updates = list(range(n_up))
            else:
                diag_updates = sorted({int(x) for x in np.linspace(0, n_up - 1, max_diag_updates)})
            logo_set = set(diag_updates[:max_logo_updates]) if max_logo_updates > 0 else set()

            eval_cache: dict[str, Any] = {}
            t_seed_start = time.perf_counter()

            def _on_snapshot(u_step: int, aux: dict[str, Any], ctx: dict[str, Any]) -> None:
                actor_net = ctx["actor_network"]
                critic_net = ctx["critic_network"]
                env_ctx = ctx["env"]
                cfg_ctx = ctx["config"]
                use_av = ctx["use_avail_actions"]

                if "eval_fn" not in eval_cache:
                    is_smax = "SMAX" in str(cfg_ctx["ENV_NAME"])
                    include_wins = bool(run_cfg.get("include_wins", is_smax))
                    eval_cache["include_wins"] = include_wins
                    eval_cache["eval_fn"] = make_crn_evaluator(
                        env_ctx, actor_net, use_av, cfg_ctx,
                        n_eval_envs=eval_envs, eval_steps=eval_steps, include_wins=include_wins,
                    )
                    eval_cache["ho_rollout_fn"] = make_heldout_old_rollout_fn(
                        env_ctx, actor_net, critic_net, use_av, cfg_ctx,
                        n_eval_envs=eval_envs, eval_steps=eval_steps, include_wins=False,
                    )
                    eval_cache["actor_param_count"] = count_params(aux["old_actor_params"])
                    eval_cache["critic_param_count"] = count_params(aux["old_critic_params"])

                ev_fn = eval_cache["eval_fn"]
                ho_rollout_fn = eval_cache["ho_rollout_fn"]
                include_wins = bool(eval_cache["include_wins"])
                n_ag = env_ctx.num_agents
                n_ev = cfg_ctx["NUM_ENVS"]
                tb = aux["traj_batch"]

                # Stream A advantages (standardized once)
                rewards_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
                values_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
                last_ws = aux["last_obs_world_state"].swapaxes(0, 1).reshape((cfg_ctx["NUM_ACTORS"], -1))
                _, last_v = critic_net.apply(
                    aux["old_critic_params"], aux["last_cr_hstate"], (last_ws[None, :], aux["last_done"][None, :])
                )
                last_v_en = np.asarray(last_v).squeeze().reshape((n_ag, n_ev)).T
                global_done_te = unflatten_actor_axis(np.asarray(tb.global_done), n_ag, n_ev)[:, :, 0]
                team_adv_raw, team_adv_norm = compute_shared_team_gae(
                    rewards_ten, values_ten, last_v_en, global_done_te, cfg_ctx["GAMMA"], cfg_ctx["GAE_LAMBDA"]
                )
                adv_mean = float(np.mean(team_adv_raw))
                adv_std = float(np.std(team_adv_raw))

                old_p = aux["old_actor_params"]
                old_opt = aux["old_actor_opt_state"]
                old_c = aux["old_critic_params"]
                old_flat, _ = ravel_pytree(old_p)
                old_flat_np = np.asarray(old_flat, dtype=np.float64)

                diag_seed_base, eval_seed_base = derive_stream_seeds(base_seed, run_idx, s_val, u_step)
                _, eval_seed_base_c2 = derive_stream_seeds(base_seed + 900_000, run_idx, s_val, u_step)

                # Cache Stream A old-policy logits
                train_old_logits, train_old_logp = _eval_actor_sequence_logits(
                    actor_net, old_p, aux["ac_init_hstate"], tb, use_av
                )
                train_active = np.asarray(tb.active) if use_av else None

                # Stream B: independent held-out rollout, scaled with Stream A (adv_mean, adv_std)
                kb_reset, kb_env, kb_act_old, _ = split_eval_keys(diag_seed_base)
                _, _, ho_tb, ho_ac_h0, ho_last_v = ho_rollout_fn(old_p, old_c, kb_reset, kb_env, kb_act_old)
                ho_rew_ten = unflatten_actor_axis(np.asarray(ho_tb.reward), n_ag, eval_envs)
                ho_val_ten = unflatten_actor_axis(np.asarray(ho_tb.value), n_ag, eval_envs)
                ho_last_v_en = np.asarray(ho_last_v).reshape((n_ag, eval_envs)).T
                ho_gd_te = unflatten_actor_axis(np.asarray(ho_tb.global_done), n_ag, eval_envs)[:, :, 0].astype(bool)
                ho_adv_gae_raw, _ = compute_shared_team_gae(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, cfg_ctx["GAMMA"], cfg_ctx["GAE_LAMBDA"]
                )
                ho_adv_mc_raw, _, ho_completed_frac = compute_shared_team_mc_advantages(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, cfg_ctx["GAMMA"]
                )
                ho_adv_gae_norm = (ho_adv_gae_raw - adv_mean) / (adv_std + 1e-8)
                ho_adv_mc_norm = (ho_adv_mc_raw - adv_mean) / (adv_std + 1e-8)
                ho_old_logits, ho_old_logp = _eval_actor_sequence_logits(
                    actor_net, old_p, ho_ac_h0, ho_tb, use_av
                )
                ho_active = np.asarray(ho_tb.active) if use_av else None

                # Stream C1 & C2: two independent CRN baseline rollouts (winner's curse control)
                def _rollout_eval_base(seed_base: int):
                    kr, ke, ka, _ = split_eval_keys(seed_base)
                    out = ev_fn(old_p, kr, ke, ka)
                    if len(out) == 3:
                        return np.asarray(out[0]), np.asarray(out[1]), np.asarray(out[2])
                    return np.asarray(out[0]), np.asarray(out[1]), None

                r_old_c1, d_old_c1, w_old_c1 = _rollout_eval_base(eval_seed_base)
                r_old_c2, d_old_c2, w_old_c2 = _rollout_eval_base(eval_seed_base_c2)

                # Matrix-free gradient covariance at theta_old
                grad_cov_old = compute_neural_gradient_diagnostics(
                    actor_net, old_p, aux["ac_init_hstate"], tb, team_adv_norm,
                    num_agents=n_ag, num_envs=n_ev, use_avail_actions=use_av,
                    opt_state=old_opt, cand_actor_params=None, n_proj=n_proj,
                    sketch_seed=base_seed + u_step, measure_overhead=(u_step == diag_updates[0]),
                )

                # Limited LOGO refit reference on selected updates
                logo_map: dict[int, dict[str, float]] = {}
                if u_step in logo_set:
                    l_rows = _run_limited_logo_refits(
                        actor_net=actor_net, old_actor_params=old_p, old_actor_opt_state=old_opt,
                        ac_init_hstate=aux["ac_init_hstate"], traj_batch=tb, adv_norm_te=team_adv_norm,
                        cfg=cfg_ctx, use_avail=use_av, rng_seed=base_seed + 1000 * s_val + u_step,
                        n_groups=logo_groups,
                    )
                    for lr_row in l_rows:
                        logo_map[int(lr_row["actor_epoch"])] = lr_row
                        logo_rows.append({
                            "run_id": run_id, "regime": regime, "seed": s_val, "update_step": u_step,
                            "actor_arch": str(cfg_ctx.get("ACTOR_ARCH", "gru")),
                            "width": int(cfg_ctx["GRU_HIDDEN_DIM"]),
                            "share_actor_params": bool(cfg_ctx.get("SHARE_ACTOR_PARAMS", True)),
                            "num_envs": n_ev, "num_agents": n_ag,
                            "update_epochs": int(cfg_ctx["UPDATE_EPOCHS"]),
                            "lr": float(cfg_ctx["LR"]),
                            **lr_row,
                        })

                eta_eff = _effective_lr(cfg_ctx, u_step)
                req_comp = bool(run_cfg.get("require_complete_episodes", False))
                n_ep = int(cfg_ctx["UPDATE_EPOCHS"])

                for ep_idx in range(0, n_ep + 1):
                    if ep_idx == 0:
                        cand_p = old_p
                        cand_opt = old_opt
                        step_norm = 0.0
                        dir_grad_var = 0.0
                        step_dot_grad = 0.0
                    else:
                        cand_p = _tree_index(aux["epoch_actor_params"], ep_idx - 1)
                        cand_opt = _tree_index(aux["epoch_actor_opt_states"], ep_idx - 1)
                        cand_flat, _ = ravel_pytree(cand_p)
                        delta_theta = np.asarray(cand_flat, dtype=np.float64) - old_flat_np
                        step_norm = float(np.linalg.norm(delta_theta))
                        dir_stats = compute_neural_gradient_diagnostics(
                            actor_net, old_p, aux["ac_init_hstate"], tb, team_adv_norm,
                            num_agents=n_ag, num_envs=n_ev, use_avail_actions=use_av,
                            opt_state=cand_opt, cand_actor_params=cand_p, n_proj=None,
                            measure_overhead=False,
                        )
                        dir_grad_var = float(dir_stats["directional_grad_var"])
                        step_dot_grad = float(dir_stats["step_dot_grad"])

                    tr_logits, tr_logp = _eval_actor_sequence_logits(
                        actor_net, cand_p, aux["ac_init_hstate"], tb, use_av
                    )
                    tr_m = _surrogate_and_divergences(
                        old_logits=train_old_logits, old_logp=train_old_logp,
                        cand_logits=tr_logits, cand_logp=tr_logp,
                        adv_norm_te=team_adv_norm, num_agents=n_ag, num_envs=n_ev,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]), active_mask=train_active,
                    )

                    ho_logits, ho_logp = _eval_actor_sequence_logits(
                        actor_net, cand_p, ho_ac_h0, ho_tb, use_av
                    )
                    ho_gae_m = _surrogate_and_divergences(
                        old_logits=ho_old_logits, old_logp=ho_old_logp,
                        cand_logits=ho_logits, cand_logp=ho_logp,
                        adv_norm_te=ho_adv_gae_norm, num_agents=n_ag, num_envs=eval_envs,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]), active_mask=ho_active,
                    )
                    ho_mc_m = _surrogate_and_divergences(
                        old_logits=ho_old_logits, old_logp=ho_old_logp,
                        cand_logits=ho_logits, cand_logp=ho_logp,
                        adv_norm_te=ho_adv_mc_norm, num_agents=n_ag, num_envs=eval_envs,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]), active_mask=ho_active,
                    )

                    if ep_idx == 0:
                        ev_c1_diff, ev_c1_se = 0.0, 0.0
                        ev_c2_diff, ev_c2_se = 0.0, 0.0
                    else:
                        ev_c1 = evaluate_candidate_against_cached_old(
                            ev_fn, r_old_c1, d_old_c1, cand_p, eval_seed_base,
                            gamma=float(cfg_ctx["GAMMA"]), wins_old=w_old_c1,
                            require_complete_episodes=req_comp,
                        )
                        ev_c2 = evaluate_candidate_against_cached_old(
                            ev_fn, r_old_c2, d_old_c2, cand_p, eval_seed_base_c2,
                            gamma=float(cfg_ctx["GAMMA"]), wins_old=w_old_c2,
                            require_complete_episodes=req_comp,
                        )
                        c1_comp = float(ev_c1["diff_complete_disc_ep_return"])
                        ev_c1_diff = c1_comp if np.isfinite(c1_comp) else float(ev_c1["diff_disc_ep_return"])
                        c1_se = float(ev_c1["diff_complete_disc_ep_se"])
                        ev_c1_se = c1_se if np.isfinite(c1_se) else float(ev_c1["diff_disc_ep_se"])

                        c2_comp = float(ev_c2["diff_complete_disc_ep_return"])
                        ev_c2_diff = c2_comp if np.isfinite(c2_comp) else float(ev_c2["diff_disc_ep_return"])
                        c2_se = float(ev_c2["diff_complete_disc_ep_se"])
                        ev_c2_se = c2_se if np.isfinite(c2_se) else float(ev_c2["diff_disc_ep_se"])

                    # Optimism corrections (epoch-0 strictly == 0.0)
                    if ep_idx == 0:
                        opt_sgd_heur = 0.0
                        opt_adam_precond = 0.0
                        opt_adam_infl = 0.0
                    else:
                        opt_sgd_heur = float(ep_idx * eta_eff * grad_cov_old["grad_noise_trace"] / float(n_ev))
                        if grad_cov_old["adam_has_moments"] and np.isfinite(grad_cov_old["adam_precond_trace"]):
                            opt_adam_precond = float(
                                ep_idx * eta_eff * grad_cov_old["adam_precond_trace"] / float(n_ev)
                            )
                        else:
                            opt_adam_precond = float("nan")
                        opt_adam_infl = float(step_norm * math.sqrt(max(dir_grad_var, 0.0) / float(n_ev)))

                    logo_ref = logo_map.get(ep_idx, {})
                    checkpoint_rows.append({
                        "run_id": run_id,
                        "regime": regime,
                        "seed": s_val,
                        "update_step": u_step,
                        "actor_epoch": ep_idx,
                        "is_final_epoch": int(ep_idx == n_ep),
                        "actor_arch": str(cfg_ctx.get("ACTOR_ARCH", "gru")),
                        "width": int(cfg_ctx["GRU_HIDDEN_DIM"]),
                        "share_actor_params": int(bool(cfg_ctx.get("SHARE_ACTOR_PARAMS", True))),
                        "actor_param_count": int(eval_cache["actor_param_count"]),
                        "critic_param_count": int(eval_cache["critic_param_count"]),
                        "num_envs": n_ev,
                        "num_agents": n_ag,
                        "update_epochs": n_ep,
                        "lr": float(cfg_ctx["LR"]),
                        "eta_eff": eta_eff,
                        "train_g1": tr_m["g1"],
                        "train_ppo_clip": tr_m["ppo_clip"],
                        "train_clip_frac": tr_m["clip_frac"],
                        "train_forward_kl": tr_m["forward_kl"],
                        "train_reverse_kl": tr_m["reverse_kl"],
                        "train_chi2_q_p": tr_m["chi2_q_p"],
                        "train_ess_fraction": tr_m["ess_fraction"],
                        "ho_gae_g1": ho_gae_m["g1"],
                        "ho_gae_ppo_clip": ho_gae_m["ppo_clip"],
                        "ho_mc_g1": ho_mc_m["g1"],
                        "ho_mc_ppo_clip": ho_mc_m["ppo_clip"],
                        "ho_clip_frac": ho_gae_m["clip_frac"],
                        "ho_forward_kl": ho_gae_m["forward_kl"],
                        "ho_reverse_kl": ho_gae_m["reverse_kl"],
                        "ho_chi2_q_p": ho_gae_m["chi2_q_p"],
                        "ho_completed_frac": float(ho_completed_frac),
                        "empirical_optimism_gae": float(tr_m["g1"] - ho_gae_m["g1"]),
                        "empirical_optimism_mc": float(tr_m["g1"] - ho_mc_m["g1"]),
                        "opt_sgd_heuristic": opt_sgd_heur,
                        "opt_adam_precond": opt_adam_precond,
                        "opt_adam_influence": opt_adam_infl,
                        "score_uncorr": tr_m["g1"],
                        "score_ho_gae": ho_gae_m["g1"],
                        "score_ho_mc": ho_mc_m["g1"],
                        "score_oc_sgd_heuristic": float(tr_m["g1"] - opt_sgd_heur),
                        "score_oc_adam_precond": (
                            float(tr_m["g1"] - opt_adam_precond) if np.isfinite(opt_adam_precond) else float("nan")
                        ),
                        "score_oc_adam_influence": float(tr_m["g1"] - opt_adam_infl),
                        "step_norm": step_norm,
                        "directional_grad_var": dir_grad_var,
                        "step_dot_grad": step_dot_grad,
                        "grad_norm": float(grad_cov_old["grad_norm"]),
                        "grad_noise_trace": float(grad_cov_old["grad_noise_trace"]),
                        "grad_snr": float(grad_cov_old["grad_snr"]),
                        "cross_agent_grad_cov": float(grad_cov_old["cross_agent_grad_cov"]),
                        "cross_agent_cov_ratio": float(grad_cov_old["cross_agent_cov_ratio"]),
                        "adam_precond_trace": float(grad_cov_old["adam_precond_trace"]),
                        "adam_step_count": int(grad_cov_old["adam_step_count"]),
                        "adam_mu_norm": float(grad_cov_old["adam_mu_norm"]),
                        "adam_nu_norm": float(grad_cov_old["adam_nu_norm"]),
                        "sketch_noise_trace": float(grad_cov_old.get("sketch_noise_trace", float("nan"))),
                        "grad_cov_wall_ms": float(grad_cov_old["grad_cov_wall_ms"]),
                        "grad_cov_peak_mem_mb": float(grad_cov_old["grad_cov_peak_mem_mb"]),
                        "eval_delta_j_c1": ev_c1_diff,
                        "eval_se_c1": ev_c1_se,
                        "eval_delta_j_c2": ev_c2_diff,
                        "eval_se_c2": ev_c2_se,
                        "logo_optimism_ref": float(logo_ref.get("logo_optimism_ref", float("nan"))),
                    })

            res = run_mappo_instrumented(
                train_cfg,
                jax.random.PRNGKey(s_val),
                diag_updates=diag_updates,
                on_update_snapshot=_on_snapshot,
            )
            run_summaries.append({
                "run_id": run_id,
                "regime": regime,
                "seed": s_val,
                "actor_arch": str(cfg_eff.get("ACTOR_ARCH", "gru")),
                "width": int(cfg_eff["GRU_HIDDEN_DIM"]),
                "share_actor_params": bool(cfg_eff.get("SHARE_ACTOR_PARAMS", True)),
                "actor_param_count": int(eval_cache.get("actor_param_count", count_params(res["actor_params"]))),
                "num_updates": n_up,
                "final_train_return": float(res["history"][-1]["mean_returned_episode_return"]),
                "wall_seconds": float(time.perf_counter() - t_seed_start),
            })

    ckpt_csv = output_dir / "neural_oc_checkpoints.csv"
    if checkpoint_rows:
        with ckpt_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(checkpoint_rows[0].keys()))
            writer.writeheader()
            writer.writerows(checkpoint_rows)

    if logo_rows:
        logo_csv = output_dir / "neural_oc_logo.csv"
        with logo_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(logo_rows[0].keys()))
            writer.writeheader()
            writer.writerows(logo_rows)

    summary_json = output_dir / "neural_oc_runs.json"
    summary_json.write_text(json.dumps(run_summaries, indent=2) + "\n")

    analysis = analyze_neural_oc_results(checkpoint_rows, output_dir)
    return {"runs": run_summaries, "n_checkpoints": len(checkpoint_rows), "analysis": analysis}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run PR #5.1 Neural OC-MAPPO passive experiment")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.config.read_text())
    run_neural_oc_experiment(spec, args.output_dir)


if __name__ == "__main__":
    main()
