"""Resumable PR #5.1 Hanabi Neural MAPPO passive optimism & compatibility runner."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import pickle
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
    summarize_hanabi_rollout,
)
from .neural_grad_cov import compute_neural_gradient_diagnostics


def _tree_index(tree: Any, idx: int) -> Any:
    return jax.tree.map(lambda x: x[idx], tree)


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


def run_hanabi_oc_experiment(
    config_spec: dict[str, Any],
    output_dir: Path,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Run Hanabi MAPPO passive optimism, mixed-checkpoint compatibility, and cross-play."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(config_spec.get("seed", 0))
    runs = config_spec["runs"]
    obl_weights_path = config_spec.get("obl_weights_path")

    ckpt_rows: list[dict[str, Any]] = []
    xp_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for run_idx, run_cfg in enumerate(runs):
        run_id = str(run_cfg["run_id"])
        regime = str(run_cfg.get("regime", "nominal"))
        seeds = [int(s) for s in run_cfg.get("seeds", [0])]
        mappo_overrides = dict(run_cfg.get("mappo", {}))
        eval_envs = int(run_cfg.get("eval_envs", 32))
        eval_steps = int(run_cfg.get("eval_steps", 80))
        req_comp = bool(run_cfg.get("require_complete_episodes", True))
        max_diag_updates = int(run_cfg.get("max_diag_updates", 4))
        ckpt_every = int(run_cfg.get("checkpoint_every", 0))

        trained_actors: dict[int, tuple[Any, Any, Any, dict[str, Any]]] = {}

        for s_val in seeds:
            train_cfg = default_hanabi_config(**mappo_overrides, SEED=s_val)
            _, cfg_eff, _ = prepare_mappo_env(train_cfg)
            n_up = int(cfg_eff["NUM_UPDATES"])
            diag_updates = (
                list(range(n_up))
                if max_diag_updates >= n_up
                else sorted({int(x) for x in np.linspace(0, n_up - 1, max_diag_updates)})
            )

            ckpt_file = output_dir / f"ckpt_{run_id}_s{s_val}.bin"
            if resume and ckpt_file.exists():
                _, _, _, _, _, init_state_fn, _, _ = _build_mappo_components(train_cfg)
                template = (jax.jit(init_state_fn)(jax.random.PRNGKey(s_val)), 0)
                init_carry = _load_checkpoint(ckpt_file, template)
            else:
                init_carry = None
            eval_cache: dict[str, Any] = {}
            t_start = time.perf_counter()

            def _on_ckpt(u_step: int, carry: tuple[Any, int]) -> None:
                if ckpt_every > 0 and ((u_step + 1) % ckpt_every == 0 or (u_step + 1) == n_up):
                    _save_checkpoint(ckpt_file, carry)

            def _on_snapshot(u_step: int, aux: dict[str, Any], ctx: dict[str, Any]) -> None:
                actor_net = ctx["actor_network"]
                critic_net = ctx["critic_network"]
                env_ctx = ctx["env"]
                cfg_ctx = ctx["config"]
                use_av = ctx["use_avail_actions"]

                if "pair_eval_fn" not in eval_cache:
                    eval_cache["pair_eval_fn"] = make_hanabi_pair_evaluator(
                        env_ctx, actor_net, actor_net,
                        int(cfg_ctx["GRU_HIDDEN_DIM"]), int(cfg_ctx["GRU_HIDDEN_DIM"]),
                        n_eval_envs=eval_envs, eval_steps=eval_steps,
                    )
                    eval_cache["ho_rollout_fn"] = make_heldout_old_rollout_fn(
                        env_ctx, actor_net, critic_net, use_av, cfg_ctx,
                        n_eval_envs=eval_envs, eval_steps=eval_steps, include_wins=False,
                    )
                    eval_cache["actor_param_count"] = count_params(aux["old_actor_params"])

                pair_fn = eval_cache["pair_eval_fn"]
                ho_rollout_fn = eval_cache["ho_rollout_fn"]
                n_ag = env_ctx.num_agents
                n_ev = cfg_ctx["NUM_ENVS"]
                tb = aux["traj_batch"]

                # Stream A advantages (standardized over active transitions)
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

                diag_seed_base, eval_seed_base = derive_stream_seeds(base_seed, run_idx, s_val, u_step)
                _, eval_seed_c2 = derive_stream_seeds(base_seed + 900_000, run_idx, s_val, u_step)

                tr_old_logits, tr_old_logp = _eval_actor_sequence_logits(
                    actor_net, old_p, aux["ac_init_hstate"], tb, use_av
                )
                tr_active = np.asarray(tb.active)

                # Stream B held-out rollout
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

                # Cache J00 once on Stream C1 and Stream C2
                kr1, ke1, ka1, _ = split_eval_keys(eval_seed_base)
                j00_c1 = summarize_hanabi_rollout(
                    pair_fn(old_p, old_p, kr1, ke1, ka1),
                    gamma=float(cfg_ctx["GAMMA"]), require_complete_episodes=req_comp,
                )
                kr2, ke2, ka2, _ = split_eval_keys(eval_seed_c2)
                j00_c2 = summarize_hanabi_rollout(
                    pair_fn(old_p, old_p, kr2, ke2, ka2),
                    gamma=float(cfg_ctx["GAMMA"]), require_complete_episodes=req_comp,
                )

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

                    if ep_idx == 0:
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

            res = run_mappo_instrumented(
                train_cfg, jax.random.PRNGKey(s_val),
                diag_updates=diag_updates, on_update_snapshot=_on_snapshot,
                initial_carry=init_carry, on_checkpoint_save=_on_ckpt if ckpt_every > 0 else None,
            )
            wall_s = float(time.perf_counter() - t_start)
            total_env_steps = int(cfg_eff["NUM_UPDATES"] * cfg_eff["NUM_STEPS"] * cfg_eff["NUM_ENVS"])
            trained_actors[s_val] = (res["env"], res["actor_network"], res["actor_params"], cfg_eff)
            run_summaries.append({
                "run_id": run_id, "regime": regime, "seed": s_val,
                "width": int(cfg_eff["GRU_HIDDEN_DIM"]),
                "actor_param_count": count_params(res["actor_params"]),
                "num_updates": n_up,
                "wall_seconds": wall_s,
                "throughput_steps_per_sec": float(total_env_steps / max(wall_s, 1e-6)),
                "final_train_return": float(res["history"][-1]["mean_returned_episode_return"]) if res["history"] else float("nan"),
            })

        # Cross-play across seeds within the run
        seed_list = sorted(trained_actors.keys())
        if len(seed_list) >= 2:
            env0, anet0, _, cfg0 = trained_actors[seed_list[0]]
            xp_fn = make_hanabi_pair_evaluator(
                env0, anet0, anet0, int(cfg0["GRU_HIDDEN_DIM"]), int(cfg0["GRU_HIDDEN_DIM"]),
                n_eval_envs=eval_envs, eval_steps=eval_steps,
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

        # Optional OBL partner cross-play
        if obl_weights_path:
            for s_val, (env_s, anet_s, p_s, cfg_s) in trained_actors.items():
                obl_res = evaluate_hanabi_obl_crossplay(
                    env_s, anet_s, p_s, int(cfg_s["GRU_HIDDEN_DIM"]),
                    base_seed + 777_000 + s_val, obl_weights_path=obl_weights_path,
                    n_eval_envs=eval_envs, eval_steps=eval_steps,
                    gamma=float(cfg_s["GAMMA"]), require_complete_episodes=req_comp,
                )
                xp_rows.append({"run_id": run_id, "seed_a": s_val, "seed_b": "OBL_R2D2", **obl_res})

    if ckpt_rows:
        with (output_dir / "hanabi_checkpoints.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ckpt_rows[0].keys()))
            w.writeheader()
            w.writerows(ckpt_rows)
    if xp_rows:
        with (output_dir / "hanabi_crossplay.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(xp_rows[0].keys()))
            w.writeheader()
            w.writerows(xp_rows)
    (output_dir / "hanabi_runs.json").write_text(json.dumps(run_summaries, indent=2) + "\n")

    # Summary markdown report
    md = ["# Hanabi Neural MAPPO Passive Report", "", f"- Checkpoints: **{len(ckpt_rows)}**", ""]
    md.extend(["| Run ID | Seed | Width | Params | Throughput (steps/s) | Final Train Return |", "|---|---:|---:|---:|---:|---:|"])
    for rs in run_summaries:
        md.append(
            f"| `{rs['run_id']}` | {rs['seed']} | {rs['width']} | {rs['actor_param_count']} | "
            f"{rs['throughput_steps_per_sec']:.1f} | {rs['final_train_return']:.3f} |"
        )
    (output_dir / "hanabi_report.md").write_text("\n".join(md) + "\n")
    return {"runs": run_summaries, "n_checkpoints": len(ckpt_rows), "n_crossplay": len(xp_rows)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Hanabi Neural MAPPO passive experiment")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    spec = json.loads(args.config.read_text())
    run_hanabi_oc_experiment(spec, args.output_dir, resume=args.resume)


if __name__ == "__main__":
    main()
