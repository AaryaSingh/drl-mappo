"""Resumable Hanabi Neural MAPPO / IPPO / OC-MAPPO runner, evaluator, and aggregator."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from flax import serialization
import jax
import numpy as np

from ..pr5_diagnostics import categorical_kl_and_chi2_exact
from .baseline import (
    _build_mappo_components,
    count_params,
    default_hanabi_config,
    default_hanabi_ippo_config,
    default_hanabi_original_mappo_config,
    prepare_mappo_env,
    run_mappo_instrumented,
)
from .diagnostics import (
    _eval_actor_sequence_logits,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    unflatten_actor_axis,
)
from .eval import derive_stream_seeds, make_heldout_old_rollout_fn, split_eval_keys
from .hanabi_eval import (
    evaluate_hanabi_crossplay,
    evaluate_hanabi_mixed_checkpoints,
    evaluate_hanabi_obl_crossplay,
    make_hanabi_pair_evaluator,
    make_hanabi_selfplay_evaluator,
    summarize_hanabi_rollout,
)
from .neural_grad_cov import compute_neural_gradient_diagnostics


def _tree_index(tree: Any, idx: int) -> Any:
    return jax.tree.map(lambda x: x[idx], tree)


def _gpu_peak_memory_mb() -> float:
    try:
        dev = jax.devices()[0]
        if hasattr(dev, "memory_stats"):
            stats = dev.memory_stats() or {}
            peak = stats.get("peak_bytes_in_use", 0)
            return float(peak) / (1024.0 * 1024.0)
    except Exception:
        pass
    return float("nan")


def _build_train_cfg(run_cfg: dict[str, Any], seed_val: int) -> dict[str, Any]:
    preset = str(run_cfg.get("baseline_preset", "jaxmarl_mappo"))
    overrides = dict(run_cfg.get("mappo", {}))
    overrides["SEED"] = seed_val
    if preset == "original_mappo":
        return default_hanabi_original_mappo_config(**overrides)
    if preset == "ippo":
        return default_hanabi_ippo_config(**overrides)
    return default_hanabi_config(**overrides)


def _surrogate_masked(
    *,
    old_logits: np.ndarray,
    old_logp: np.ndarray,
    cand_logits: np.ndarray,
    cand_logp: np.ndarray,
    adv_norm_te: np.ndarray,
    active_mask: np.ndarray,
    num_agents: int,
    num_envs: int,
    clip_eps: float,
) -> dict[str, float]:
    old_lp = unflatten_actor_axis(old_logp, num_agents, num_envs)
    cand_lp = unflatten_actor_axis(cand_logp, num_agents, num_envs)
    ratio = np.exp(np.clip(cand_lp - old_lp, -20.0, 20.0))
    w = unflatten_actor_axis(active_mask.astype(np.float64), num_agents, num_envs)
    w_sum = max(float(np.sum(w)), 1.0)
    adv = adv_norm_te[:, :, None]

    g1 = float(np.sum(((ratio - 1.0) * adv) * w) / w_sum)
    unclipped = ratio * adv
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    ppo_clip = float(np.sum((np.minimum(unclipped, clipped) - adv) * w) / w_sum)

    ol = old_logits - np.max(old_logits, axis=-1, keepdims=True)
    p = np.exp(ol) / np.sum(np.exp(ol), axis=-1, keepdims=True)
    cl = cand_logits - np.max(cand_logits, axis=-1, keepdims=True)
    q = np.exp(cl) / np.sum(np.exp(cl), axis=-1, keepdims=True)

    m_flat = active_mask.reshape((-1,)) > 0
    p_flat = p.reshape((-1, p.shape[-1]))[m_flat]
    q_flat = q.reshape((-1, q.shape[-1]))[m_flat]
    div = categorical_kl_and_chi2_exact(p_flat, q_flat)
    return {
        "g1": g1,
        "ppo_clip": ppo_clip,
        "forward_kl": float(div["kl_p_q"]),
        "reverse_kl": float(div["kl_q_p"]),
        "chi2_q_p": float(div["chi2_q_p"]),
    }


def _save_checkpoint(path: Path, carry: tuple[Any, int]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(serialization.to_bytes(jax.device_get(carry)))
    tmp.replace(path)


def _load_checkpoint(path: Path, template_carry: tuple[Any, int]) -> tuple[Any, int]:
    restored = serialization.from_bytes(jax.device_get(template_carry), path.read_bytes())
    return jax.device_put(restored)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_hanabi_oc_experiment(
    config_spec: dict[str, Any],
    output_dir: Path,
    *,
    resume: bool = False,
    seed_override: int | None = None,
) -> dict[str, Any]:
    """Run Hanabi Neural MAPPO/IPPO/OC-MAPPO experiment with profiling and resumability."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(config_spec.get("seed", 0))
    runs = config_spec["runs"]
    obl_weights_path = config_spec.get("obl_weights_path")

    ckpt_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    xp_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for run_idx, run_cfg in enumerate(runs):
        run_id = str(run_cfg["run_id"])
        regime = str(run_cfg.get("regime", "nominal"))
        seeds = [int(seed_override)] if seed_override is not None else [int(s) for s in run_cfg.get("seeds", [0])]
        eval_envs = int(run_cfg.get("eval_envs", 32))
        final_eval_envs = int(run_cfg.get("final_eval_envs", eval_envs))
        eval_steps = int(run_cfg.get("eval_steps", 128))
        eval_deterministic = bool(run_cfg.get("eval_deterministic", False))
        req_comp = bool(run_cfg.get("require_complete_episodes", True))
        max_diag_updates = int(run_cfg.get("max_diag_updates", 4))
        ckpt_every = int(run_cfg.get("checkpoint_every", 0))
        curve_stride = max(1, int(run_cfg.get("curve_stride", 1)))

        trained_actors: dict[int, tuple[Any, Any, Any, dict[str, Any]]] = {}

        for s_val in seeds:
            train_cfg = _build_train_cfg(run_cfg, s_val)
            _, cfg_eff, _ = prepare_mappo_env(train_cfg)
            n_up = int(cfg_eff["NUM_UPDATES"])
            diag_updates = (
                []
                if max_diag_updates <= 0
                else (
                    list(range(n_up))
                    if max_diag_updates >= n_up
                    else sorted({int(x) for x in np.linspace(0, n_up - 1, max_diag_updates)})
                )
            )

            ckpt_file = output_dir / f"ckpt_{run_id}_s{s_val}.bin"
            if resume and ckpt_file.exists():
                _, _, _, _, _, init_state_fn, _, _ = _build_mappo_components(train_cfg)
                template = (jax.jit(init_state_fn)(jax.random.PRNGKey(s_val)), 0)
                init_carry = _load_checkpoint(ckpt_file, template)
            else:
                init_carry = None

            eval_cache: dict[str, Any] = {"diag_wall_s": 0.0}
            t_start = time.perf_counter()

            def _on_ckpt(u_step: int, carry: tuple[Any, int]) -> None:
                if ckpt_every > 0 and ((u_step + 1) % ckpt_every == 0 or (u_step + 1) == n_up):
                    _save_checkpoint(ckpt_file, carry)

            def _on_snapshot(u_step: int, aux: dict[str, Any], ctx: dict[str, Any]) -> None:
                td0 = time.perf_counter()
                actor_net = ctx["actor_network"]
                critic_net = ctx["critic_network"]
                env_ctx = ctx["env"]
                cfg_ctx = ctx["config"]
                use_av = ctx["use_avail_actions"]
                n_ag = env_ctx.num_agents
                n_ev = cfg_ctx["NUM_ENVS"]

                if "sp_eval_fn" not in eval_cache:
                    if n_ag == 2:
                        eval_cache["pair_eval_fn"] = make_hanabi_pair_evaluator(
                            env_ctx, actor_net, actor_net,
                            int(cfg_ctx["GRU_HIDDEN_DIM"]), int(cfg_ctx["GRU_HIDDEN_DIM"]),
                            n_eval_envs=eval_envs, eval_steps=eval_steps, deterministic=eval_deterministic,
                        )
                    else:
                        eval_cache["pair_eval_fn"] = None
                    eval_cache["sp_eval_fn"] = make_hanabi_selfplay_evaluator(
                        env_ctx, actor_net, int(cfg_ctx["GRU_HIDDEN_DIM"]),
                        n_eval_envs=eval_envs, eval_steps=eval_steps, deterministic=eval_deterministic,
                    )
                    eval_cache["ho_rollout_fn"] = make_heldout_old_rollout_fn(
                        env_ctx, actor_net, critic_net, use_av, cfg_ctx,
                        n_eval_envs=eval_envs, eval_steps=eval_steps, include_wins=False,
                    )
                    eval_cache["actor_param_count"] = count_params(aux["old_actor_params"])

                pair_fn = eval_cache["pair_eval_fn"]
                sp_fn = eval_cache["sp_eval_fn"]
                ho_rollout_fn = eval_cache["ho_rollout_fn"]
                tb = aux["traj_batch"]

                rewards_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
                values_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
                last_ws = aux["last_critic_input"]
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

                diag_seed_base, eval_seed_base = derive_stream_seeds(base_seed, run_idx, s_val, u_step)
                _, eval_seed_c2 = derive_stream_seeds(base_seed + 900_000, run_idx, s_val, u_step)

                tr_old_logits, tr_old_logp = _eval_actor_sequence_logits(
                    actor_net, old_p, aux["ac_init_hstate"], tb, use_av
                )
                tr_active = np.asarray(tb.active)

                # Stream B held-out rollout (only when critic is centralized or mapped to same obs)
                kb_r, kb_e, kb_a, _ = split_eval_keys(diag_seed_base)
                _, _, ho_tb, ho_ac_h0, ho_last_v = ho_rollout_fn(old_p, old_c, kb_r, kb_e, kb_a)
                ho_rew_ten = unflatten_actor_axis(np.asarray(ho_tb.reward), n_ag, eval_envs)
                ho_val_ten = unflatten_actor_axis(np.asarray(ho_tb.value), n_ag, eval_envs)
                ho_last_v_en = np.asarray(ho_last_v).reshape((n_ag, eval_envs)).T
                ho_gd_te = unflatten_actor_axis(np.asarray(ho_tb.global_done), n_ag, eval_envs)[:, :, 0].astype(bool)
                ho_adv_gae_raw, _ = compute_shared_team_gae(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, cfg_ctx["GAMMA"], cfg_ctx["GAE_LAMBDA"]
                )
                ho_adv_mc_raw, _, _ = compute_shared_team_mc_advantages(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, cfg_ctx["GAMMA"]
                )
                ho_adv_gae_norm = (ho_adv_gae_raw - adv_mean) / (adv_std + 1e-8)
                ho_adv_mc_norm = (ho_adv_mc_raw - adv_mean) / (adv_std + 1e-8)
                ho_old_logits, ho_old_logp = _eval_actor_sequence_logits(
                    actor_net, old_p, ho_ac_h0, ho_tb, use_av
                )
                ho_active = np.asarray(ho_tb.active)

                kr1, ke1, ka1, _ = split_eval_keys(eval_seed_base)
                kr2, ke2, ka2, _ = split_eval_keys(eval_seed_c2)
                if pair_fn is not None:
                    j00_c1 = summarize_hanabi_rollout(
                        pair_fn(old_p, old_p, kr1, ke1, ka1),
                        gamma=float(cfg_ctx["GAMMA"]), require_complete_episodes=req_comp,
                    )
                    j00_c2 = summarize_hanabi_rollout(
                        pair_fn(old_p, old_p, kr2, ke2, ka2),
                        gamma=float(cfg_ctx["GAMMA"]), require_complete_episodes=req_comp,
                    )
                else:
                    j00_c1 = {"mean_score": float("nan"), "perfect_game_rate": float("nan"), "life_exhaustion_rate": float("nan"), "discard_freq": float("nan"), "play_freq": float("nan"), "hint_freq": float("nan")}
                    j00_c2 = {"mean_score": float("nan")}

                grad_cov = compute_neural_gradient_diagnostics(
                    actor_net, old_p, aux["ac_init_hstate"], tb, team_adv_norm,
                    num_agents=n_ag, num_envs=n_ev, use_avail_actions=use_av,
                    opt_state=old_opt, n_proj=32, sketch_seed=base_seed + u_step,
                )

                n_ep = int(cfg_ctx["UPDATE_EPOCHS"])
                for ep_idx in range(0, n_ep + 1):
                    cand_p = old_p if ep_idx == 0 else _tree_index(aux["epoch_actor_params"], ep_idx - 1)
                    tr_l, tr_lp = _eval_actor_sequence_logits(
                        actor_net, cand_p, aux["ac_init_hstate"], tb, use_av
                    )
                    tr_m = _surrogate_masked(
                        old_logits=tr_old_logits, old_logp=tr_old_logp, cand_logits=tr_l, cand_logp=tr_lp,
                        adv_norm_te=team_adv_norm, active_mask=tr_active, num_agents=n_ag, num_envs=n_ev,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]),
                    )
                    ho_l, ho_lp = _eval_actor_sequence_logits(
                        actor_net, cand_p, ho_ac_h0, ho_tb, use_av
                    )
                    ho_gae_m = _surrogate_masked(
                        old_logits=ho_old_logits, old_logp=ho_old_logp, cand_logits=ho_l, cand_logp=ho_lp,
                        adv_norm_te=ho_adv_gae_norm, active_mask=ho_active, num_agents=n_ag, num_envs=eval_envs,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]),
                    )
                    ho_mc_m = _surrogate_masked(
                        old_logits=ho_old_logits, old_logp=ho_old_logp, cand_logits=ho_l, cand_logp=ho_lp,
                        adv_norm_te=ho_adv_mc_norm, active_mask=ho_active, num_agents=n_ag, num_envs=eval_envs,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]),
                    )

                    if pair_fn is None:
                        mix_c1 = {k: float("nan") for k in ("J00", "J0k", "Jk0", "Jkk", "self_play_gain", "mixed_score", "interaction_contrast", "compatibility_gap", "perfect_game_rate", "life_exhaustion_rate", "discard_freq", "play_freq", "hint_freq")}
                        sp_gain_c2 = float("nan")
                    elif ep_idx == 0:
                        mix_c1 = {
                            "J00": float(j00_c1["mean_score"]), "J0k": float(j00_c1["mean_score"]),
                            "Jk0": float(j00_c1["mean_score"]), "Jkk": float(j00_c1["mean_score"]),
                            "self_play_gain": 0.0, "mixed_score": float(j00_c1["mean_score"]),
                            "interaction_contrast": 0.0, "compatibility_gap": 0.0,
                            "perfect_game_rate": float(j00_c1["perfect_game_rate"]),
                            "life_exhaustion_rate": float(j00_c1["life_exhaustion_rate"]),
                            "discard_freq": float(j00_c1["discard_freq"]),
                            "play_freq": float(j00_c1["play_freq"]),
                            "hint_freq": float(j00_c1["hint_freq"]),
                        }
                        sp_gain_c2 = 0.0
                    else:
                        mix_c1 = evaluate_hanabi_mixed_checkpoints(
                            pair_fn, old_p, cand_p, eval_seed_base,
                            gamma=float(cfg_ctx["GAMMA"]), require_complete_episodes=req_comp, cached_j00=j00_c1,
                        )
                        jkk_c2 = summarize_hanabi_rollout(
                            pair_fn(cand_p, cand_p, kr2, ke2, ka2),
                            gamma=float(cfg_ctx["GAMMA"]), require_complete_episodes=req_comp,
                        )
                        sp_gain_c2 = float(jkk_c2["mean_score"] - j00_c2["mean_score"])

                    ckpt_rows.append({
                        "run_id": run_id, "regime": regime, "seed": s_val,
                        "optimizer_mode": str(cfg_ctx.get("OPTIMIZER_MODE", "standard")),
                        "critic_type": str(cfg_ctx.get("CRITIC_TYPE", "centralized")),
                        "update_step": u_step, "actor_epoch": ep_idx,
                        "width": int(cfg_ctx["GRU_HIDDEN_DIM"]),
                        "actor_param_count": int(eval_cache["actor_param_count"]),
                        "update_epochs": n_ep, "num_envs": n_ev, "lr": float(cfg_ctx["LR"]),
                        "train_g1": tr_m["g1"], "ho_gae_g1": ho_gae_m["g1"], "ho_mc_g1": ho_mc_m["g1"],
                        "optimism_gae": float(tr_m["g1"] - ho_gae_m["g1"]),
                        "optimism_mc": float(tr_m["g1"] - ho_mc_m["g1"]),
                        "train_ppo_clip": tr_m["ppo_clip"],
                        "forward_kl": tr_m["forward_kl"], "reverse_kl": tr_m["reverse_kl"],
                        "chi2_q_p": tr_m["chi2_q_p"],
                        "grad_noise_trace": float(grad_cov["grad_noise_trace"]),
                        "adam_precond_trace": float(grad_cov["adam_precond_trace"]),
                        "cross_agent_grad_cov": float(grad_cov["cross_agent_grad_cov"]),
                        "grad_snr": float(grad_cov["grad_snr"]),
                        "J00": mix_c1["J00"], "J0k": mix_c1["J0k"], "Jk0": mix_c1["Jk0"], "Jkk": mix_c1["Jkk"],
                        "self_play_gain_c1": mix_c1["self_play_gain"],
                        "self_play_gain_c2": sp_gain_c2,
                        "mixed_score": mix_c1["mixed_score"],
                        "interaction_contrast": mix_c1["interaction_contrast"],
                        "compatibility_gap": mix_c1["compatibility_gap"],
                        "perfect_game_rate": mix_c1["perfect_game_rate"],
                        "life_exhaustion_rate": mix_c1["life_exhaustion_rate"],
                        "discard_freq": mix_c1["discard_freq"],
                        "play_freq": mix_c1["play_freq"],
                        "hint_freq": mix_c1["hint_freq"],
                    })
                eval_cache["diag_wall_s"] += float(time.perf_counter() - td0)

            res = run_mappo_instrumented(
                train_cfg, jax.random.PRNGKey(s_val),
                diag_updates=diag_updates, on_update_snapshot=_on_snapshot,
                initial_carry=init_carry, on_checkpoint_save=_on_ckpt if ckpt_every > 0 else None,
            )

            # Final independent complete-episode evaluation
            t_fin_ev0 = time.perf_counter()
            fin_env = res["env"]
            fin_anet = res["actor_network"]
            fin_p = res["actor_params"]
            _, fin_eval_seed = derive_stream_seeds(base_seed + 420_000, run_idx, s_val, n_up)
            krf, kef, kaf, _ = split_eval_keys(fin_eval_seed)
            if fin_env.num_agents == 2:
                fin_fn = make_hanabi_pair_evaluator(
                    fin_env, fin_anet, fin_anet,
                    int(cfg_eff["GRU_HIDDEN_DIM"]), int(cfg_eff["GRU_HIDDEN_DIM"]),
                    n_eval_envs=final_eval_envs, eval_steps=eval_steps, deterministic=eval_deterministic,
                )
                fin_stats = summarize_hanabi_rollout(
                    fin_fn(fin_p, fin_p, krf, kef, kaf),
                    gamma=float(cfg_eff["GAMMA"]), require_complete_episodes=req_comp,
                )
            else:
                fin_sp = make_hanabi_selfplay_evaluator(
                    fin_env, fin_anet, int(cfg_eff["GRU_HIDDEN_DIM"]),
                    n_eval_envs=final_eval_envs, eval_steps=eval_steps, deterministic=eval_deterministic,
                )
                rew_te, done_te, bombed_te, d_te, p_te, hc_te, hr_te = [np.asarray(x) for x in fin_sp(fin_p, krf, kef, kaf)]
                scores_e = []
                bombed_e = []
                for e_idx in range(final_eval_envs):
                    di = np.flatnonzero(done_te[:, e_idx])
                    if di.size > 0:
                        et = int(di[0])
                        scores_e.append(float(np.sum(rew_te[: et + 1, e_idx])))
                        bombed_e.append(float(bool(bombed_te[et, e_idx])))
                sc_arr = np.asarray(scores_e, dtype=np.float64)
                fin_stats = {
                    "mean_score": float(np.mean(sc_arr)) if sc_arr.size else float("nan"),
                    "score_se": float(np.std(sc_arr, ddof=1) / math.sqrt(sc_arr.size)) if sc_arr.size >= 2 else 0.0,
                    "perfect_game_rate": float(np.mean(sc_arr >= 24.99)) if sc_arr.size else float("nan"),
                    "life_exhaustion_rate": float(np.mean(bombed_e)) if bombed_e else float("nan"),
                    "discard_freq": float(np.mean(d_te)),
                    "play_freq": float(np.mean(p_te)),
                    "hint_freq": float(np.mean(hc_te | hr_te)),
                }
            final_eval_wall_s = float(time.perf_counter() - t_fin_ev0)

            for idx_h, h in enumerate(res["history"]):
                if (idx_h % curve_stride == 0) or (idx_h == len(res["history"]) - 1):
                    curve_rows.append({
                        "run_id": run_id,
                        "regime": regime,
                        "seed": s_val,
                        "optimizer_mode": str(cfg_eff.get("OPTIMIZER_MODE", "standard")),
                        "critic_type": str(cfg_eff.get("CRITIC_TYPE", "centralized")),
                        "width": int(cfg_eff["GRU_HIDDEN_DIM"]),
                        "num_agents": int(fin_env.num_agents),
                        **h,
                    })

            total_wall_s = float(time.perf_counter() - t_start)
            diag_wall_s = float(eval_cache["diag_wall_s"])
            train_only_wall_s = max(float(res["train_wall_s"]) - diag_wall_s, 1e-6)
            total_env_steps = int(n_up * cfg_eff["ENV_STEPS_PER_UPDATE"])
            trained_actors[s_val] = (fin_env, fin_anet, fin_p, cfg_eff)

            run_summaries.append({
                "run_id": run_id,
                "regime": regime,
                "seed": s_val,
                "optimizer_mode": str(cfg_eff.get("OPTIMIZER_MODE", "standard")),
                "critic_type": str(cfg_eff.get("CRITIC_TYPE", "centralized")),
                "critic_state_mode": str(cfg_eff.get("CRITIC_STATE_MODE", "concat_obs")),
                "num_agents": int(fin_env.num_agents),
                "width": int(cfg_eff["GRU_HIDDEN_DIM"]),
                "actor_param_count": count_params(fin_p),
                "num_updates": n_up,
                "total_env_steps": total_env_steps,
                "compile_wall_s": float(res["compile_wall_s"]),
                "train_wall_s": train_only_wall_s,
                "diag_overhead_s": diag_wall_s,
                "final_eval_wall_s": final_eval_wall_s,
                "total_wall_s": total_wall_s,
                "train_steps_per_sec": float(total_env_steps / train_only_wall_s),
                "effective_steps_per_sec": float(total_env_steps / max(total_wall_s, 1e-6)),
                "gpu_peak_memory_mb": _gpu_peak_memory_mb(),
                "final_train_return": float(res["history"][-1]["mean_returned_episode_return"]) if res["history"] else float("nan"),
                "final_eval_score": float(fin_stats["mean_score"]),
                "final_eval_se": float(fin_stats["score_se"]),
                "final_perfect_rate": float(fin_stats["perfect_game_rate"]),
                "final_life_exhaustion_rate": float(fin_stats["life_exhaustion_rate"]),
                "final_hint_freq": float(fin_stats["hint_freq"]),
                "final_play_freq": float(fin_stats["play_freq"]),
                "final_discard_freq": float(fin_stats["discard_freq"]),
            })

        # Cross-play across seeds (for 2-player runs)
        seed_list = sorted(trained_actors.keys())
        if len(seed_list) >= 2 and trained_actors[seed_list[0]][0].num_agents == 2:
            env0, anet0, _, cfg0 = trained_actors[seed_list[0]]
            xp_fn = make_hanabi_pair_evaluator(
                env0, anet0, anet0, int(cfg0["GRU_HIDDEN_DIM"]), int(cfg0["GRU_HIDDEN_DIM"]),
                n_eval_envs=eval_envs, eval_steps=eval_steps, deterministic=eval_deterministic,
            )
            for i in range(len(seed_list)):
                for j in range(i + 1, len(seed_list)):
                    sa, sb = seed_list[i], seed_list[j]
                    xp = evaluate_hanabi_crossplay(
                        xp_fn, trained_actors[sa][2], trained_actors[sb][2],
                        base_seed + 555_000 + sa * 100 + sb,
                        gamma=float(cfg0["GAMMA"]), require_complete_episodes=req_comp,
                    )
                    xp_rows.append({"run_id": run_id, "seed_a": sa, "seed_b": sb, **xp})

        if obl_weights_path:
            for s_val, (env_s, anet_s, p_s, cfg_s) in trained_actors.items():
                if env_s.num_agents == 2:
                    obl_res = evaluate_hanabi_obl_crossplay(
                        env_s, anet_s, p_s, int(cfg_s["GRU_HIDDEN_DIM"]),
                        base_seed + 777_000 + s_val, obl_weights_path=obl_weights_path,
                        n_eval_envs=eval_envs, eval_steps=eval_steps,
                        gamma=float(cfg_s["GAMMA"]), require_complete_episodes=req_comp,
                    )
                    xp_rows.append({"run_id": run_id, "seed_a": s_val, "seed_b": "OBL_R2D2", **obl_res})

    suffix = f"_s{seed_override}" if seed_override is not None else ""
    _write_csv(output_dir / f"hanabi_checkpoints{suffix}.csv", ckpt_rows)
    _write_csv(output_dir / f"hanabi_learning_curves{suffix}.csv", curve_rows)
    _write_csv(output_dir / f"hanabi_crossplay{suffix}.csv", xp_rows)
    (output_dir / f"hanabi_runs{suffix}.json").write_text(json.dumps(run_summaries, indent=2) + "\n")

    if seed_override is None:
        aggregate_hanabi_results(output_dir, output_dir)
    return {
        "runs": run_summaries,
        "n_checkpoints": len(ckpt_rows),
        "n_curve_rows": len(curve_rows),
        "n_crossplay": len(xp_rows),
    }


def _ci95_mean(vals: np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(np.mean(arr))
    if arr.size < 2:
        return m, m, m
    se = float(np.std(arr, ddof=1) / math.sqrt(float(arr.size)))
    return m, m - 1.96 * se, m + 1.96 * se


def aggregate_hanabi_results(input_dir: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Aggregate single- or multi-seed Hanabi runs, curves, AUCs, thresholds, and CIs."""
    out_dir = output_dir or input_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    run_summaries: list[dict[str, Any]] = []
    for p in sorted(input_dir.glob("hanabi_runs*.json")):
        run_summaries.extend(json.loads(p.read_text()))

    curves_by_rs: dict[tuple[str, int], list[dict[str, float]]] = defaultdict(list)
    for p in sorted(input_dir.glob("hanabi_learning_curves*.csv")):
        with p.open() as f:
            for r in csv.DictReader(f):
                curves_by_rs[(str(r["run_id"]), int(r["seed"]))].append({
                    "env_steps": float(r["env_steps"]),
                    "wall_s": float(r["wall_s"]),
                    "ret": float(r["mean_returned_episode_return"]),
                    "selected_epoch": float(r.get("selected_epoch", 4.0)),
                })

    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rs in run_summaries:
        by_run[str(rs["run_id"])].append(rs)

    agg_rows: list[dict[str, Any]] = []
    for run_id, rlist in by_run.items():
        r0 = rlist[0]
        scores = np.array([float(r["final_eval_score"]) for r in rlist])
        trains = np.array([float(r["final_train_return"]) for r in rlist])
        aucs_steps = []
        aucs_wall = []
        steps_to_5 = []
        steps_to_15 = []
        mean_sel_ep = []
        for r in rlist:
            pts = sorted(curves_by_rs.get((run_id, int(r["seed"])), []), key=lambda x: x["env_steps"])
            if len(pts) >= 2:
                xs = np.array([pt["env_steps"] for pt in pts])
                wt = np.array([pt["wall_s"] for pt in pts])
                ys = np.array([pt["ret"] for pt in pts])
                aucs_steps.append(float(np.trapezoid(ys, xs) / max(xs[-1] - xs[0], 1.0)))
                aucs_wall.append(float(np.trapezoid(ys, wt) / max(wt[-1] - wt[0], 1e-6)))
                mean_sel_ep.append(float(np.mean([pt["selected_epoch"] for pt in pts])))
                idx5 = np.flatnonzero(ys >= 5.0)
                idx15 = np.flatnonzero(ys >= 15.0)
                steps_to_5.append(float(xs[idx5[0]]) if idx5.size else float("nan"))
                steps_to_15.append(float(xs[idx15[0]]) if idx15.size else float("nan"))

        sc_m, sc_lo, sc_hi = _ci95_mean(scores)
        tr_m, _, _ = _ci95_mean(trains)
        auc_m, auc_lo, auc_hi = _ci95_mean(np.array(aucs_steps))
        agg_rows.append({
            "run_id": run_id,
            "n_seeds": len(rlist),
            "optimizer_mode": str(r0["optimizer_mode"]),
            "critic_type": str(r0["critic_type"]),
            "width": int(r0["width"]),
            "num_agents": int(r0["num_agents"]),
            "total_env_steps": int(r0["total_env_steps"]),
            "final_eval_score_mean": sc_m,
            "final_eval_score_ci95": [sc_lo, sc_hi],
            "final_train_return_mean": tr_m,
            "auc_env_steps_mean": auc_m,
            "auc_env_steps_ci95": [auc_lo, auc_hi],
            "auc_wall_s_mean": float(np.nanmean(aucs_wall)) if aucs_wall else float("nan"),
            "steps_to_5": float(np.nanmean(steps_to_5)) if np.any(np.isfinite(steps_to_5)) else float("nan"),
            "steps_to_15": float(np.nanmean(steps_to_15)) if np.any(np.isfinite(steps_to_15)) else float("nan"),
            "mean_selected_epoch": float(np.nanmean(mean_sel_ep)) if mean_sel_ep else float("nan"),
            "mean_compile_wall_s": float(np.nanmean([float(r["compile_wall_s"]) for r in rlist])),
            "mean_train_steps_per_sec": float(np.nanmean([float(r["train_steps_per_sec"]) for r in rlist])),
            "mean_diag_overhead_s": float(np.nanmean([float(r["diag_overhead_s"]) for r in rlist])),
        })

    (out_dir / "hanabi_aggregated.json").write_text(json.dumps(agg_rows, indent=2) + "\n")

    md = [
        "# Hanabi Neural MAPPO vs. OC-MAPPO Report",
        "",
        "| Run ID | Seeds | Mode | Critic | Width | N | Env Steps | Eval Score [95% CI] | AUC (Env Steps) | Mean Sel Epoch | Train Steps/s | Diag Overhead (s) |",
        "|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for a in agg_rows:
        lo, hi = a["final_eval_score_ci95"]
        md.append(
            f"| `{a['run_id']}` | {a['n_seeds']} | `{a['optimizer_mode']}` | `{a['critic_type']}` | "
            f"{a['width']} | {a['num_agents']} | {a['total_env_steps']} | "
            f"{a['final_eval_score_mean']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{a['auc_env_steps_mean']:.3f} | {a['mean_selected_epoch']:.2f} | "
            f"{a['mean_train_steps_per_sec']:.1f} | {a['mean_diag_overhead_s']:.2f} |"
        )
    (out_dir / "hanabi_report.md").write_text("\n".join(md) + "\n")
    return {"aggregated": agg_rows}


def evaluate_saved_checkpoint(
    ckpt_path: Path,
    config_path: Path,
    run_id: str,
    seed: int,
    eval_envs: int,
    eval_steps: int,
    deterministic: bool = False,
) -> dict[str, float]:
    """Load a saved training checkpoint and run high-budget complete-episode evaluation."""
    spec = json.loads(config_path.read_text())
    matches = [r for r in spec["runs"] if str(r["run_id"]) == run_id]
    if not matches:
        raise ValueError(f"Run ID '{run_id}' not found in {config_path}")
    train_cfg = _build_train_cfg(matches[0], seed)
    env, cfg_eff, _, actor_net, _, init_state_fn, _, _ = _build_mappo_components(train_cfg)
    template = (jax.jit(init_state_fn)(jax.random.PRNGKey(seed)), 0)
    carry = _load_checkpoint(ckpt_path, template)
    actor_params = carry[0][0][0].params

    kr, ke, ka, _ = split_eval_keys(int(spec.get("seed", 0)) + 888_000 + seed)
    if env.num_agents != 2:
        raise NotImplementedError("eval-checkpoint currently reports full stats for 2-player Hanabi")
    pair_fn = make_hanabi_pair_evaluator(
        env, actor_net, actor_net,
        int(cfg_eff["GRU_HIDDEN_DIM"]), int(cfg_eff["GRU_HIDDEN_DIM"]),
        n_eval_envs=eval_envs, eval_steps=eval_steps, deterministic=deterministic,
    )
    stats = summarize_hanabi_rollout(
        pair_fn(actor_params, actor_params, kr, ke, ka),
        gamma=float(cfg_eff["GAMMA"]), require_complete_episodes=True,
    )
    print(json.dumps(stats, indent=2))
    return stats


def main(argv: list[str] | None = None) -> None:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in {"train", "eval-checkpoint", "aggregate"}:
        cmd = args_list[0]
        rest = args_list[1:]
    else:
        cmd = "train"
        rest = args_list

    if cmd == "train":
        p = argparse.ArgumentParser(description="Train Hanabi MAPPO/IPPO/OC-MAPPO")
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--resume", action="store_true")
        p.add_argument("--seed-override", type=int, default=None)
        a = p.parse_args(rest)
        run_hanabi_oc_experiment(
            json.loads(a.config.read_text()), a.output_dir, resume=a.resume, seed_override=a.seed_override
        )
    elif cmd == "eval-checkpoint":
        p = argparse.ArgumentParser(description="Evaluate saved Hanabi checkpoint")
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--run-id", type=str, required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--eval-envs", type=int, default=256)
        p.add_argument("--eval-steps", type=int, default=128)
        p.add_argument("--deterministic", action="store_true")
        a = p.parse_args(rest)
        evaluate_saved_checkpoint(
            a.checkpoint, a.config, a.run_id, a.seed, a.eval_envs, a.eval_steps, a.deterministic
        )
    else:
        p = argparse.ArgumentParser(description="Aggregate Hanabi experiment outputs")
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--output", type=Path, default=None)
        a = p.parse_args(rest)
        aggregate_hanabi_results(a.input, a.output)


if __name__ == "__main__":
    main()
