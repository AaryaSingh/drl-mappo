"""Configurable PR #4 passive MAPPO instrumentation experiment runner."""
from __future__ import annotations

import argparse
import csv
from functools import partial
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..games import make_game
from .baseline import (
    UPSTREAM_JAXMARL_COMMIT,
    UPSTREAM_JAXMARL_LICENSE,
    UPSTREAM_JAXMARL_REPO,
    ScannedRNN,
    default_mpe_config,
    prepare_mappo_env,
    run_mappo_instrumented,
)
from .diagnostics import (
    _eval_actor_sequence_logits,
    compute_candidate_passive_diagnostics,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    unflatten_actor_axis,
)
from .eval import (
    derive_stream_seeds,
    evaluate_candidate_against_cached_old,
    evaluate_checkpoint_pair,
    make_crn_evaluator,
    make_heldout_old_rollout_fn,
    split_eval_keys,
)
from .wrappers import CooperativeMatrixEnv


def _tree_index(tree: Any, idx: int) -> Any:
    return jax.tree.map(lambda x: x[idx], tree)


def _compile_matrix_prob_fn(actor_net: Any, obs_eye: jax.Array, hidden_dim: int, n_ag: int):
    ob = obs_eye[None, :, :]
    dn = jnp.zeros((1, n_ag), dtype=bool)
    ih = ScannedRNN.initialize_carry(n_ag, hidden_dim)

    @jax.jit
    def _probs(params):
        _, pi = actor_net.apply(params, ih, (ob, dn))
        return jax.nn.softmax(pi.logits[0], axis=-1)[:, 1]

    return _probs


def run_passive_mappo_experiment(config_spec: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Run all configured MAPPO runs/seeds passively logging diagnostics & paired CRN evaluations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(config_spec.get("seed", 0))
    runs = config_spec["runs"]

    checkpoint_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for run_idx, run_cfg in enumerate(runs):
        run_id = str(run_cfg["run_id"])
        regime = str(run_cfg.get("regime", "nominal"))
        seeds = [int(s) for s in run_cfg.get("seeds", [0, 1])]
        env_kind = str(run_cfg.get("env_kind", "jaxmarl"))
        mappo_overrides = dict(run_cfg.get("mappo", {}))
        eval_envs = int(run_cfg.get("eval_envs", 32))
        eval_steps = int(run_cfg.get("eval_steps", 64))
        max_diag_updates = int(run_cfg.get("max_diag_updates", 8))

        for s_val in seeds:
            train_cfg = default_mpe_config(**mappo_overrides, SEED=s_val)
            raw_env = None
            matrix_game = None
            if env_kind == "matrix_game":
                rng_g = np.random.default_rng(base_seed + 1000 * run_idx + s_val)
                n_ag = int(run_cfg.get("agents", 4))
                topo = str(run_cfg.get("topology", "chain"))
                cpl = float(run_cfg.get("coupling", 1.0))
                trp = float(run_cfg.get("triple", 0.0))
                matrix_game = make_game(n_ag, topo, cpl, trp, rng_g)
                raw_env = CooperativeMatrixEnv(
                    matrix_game,
                    horizon=int(run_cfg.get("horizon", 1)),
                    include_prev_actions=bool(run_cfg.get("include_prev_actions", False)),
                )
                train_cfg["ENV_NAME"] = "CooperativeMatrixGame"

            _, cfg_eff, _ = prepare_mappo_env(train_cfg, raw_env=raw_env)
            n_up = int(cfg_eff["NUM_UPDATES"])
            if max_diag_updates >= n_up:
                diag_updates = list(range(n_up))
            else:
                diag_updates = sorted({int(x) for x in np.linspace(0, n_up - 1, max_diag_updates)})
            diag_updates_arr = list(diag_updates)
            eval_cache: dict[str, Any] = {}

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
                        env_ctx,
                        actor_net,
                        use_av,
                        cfg_ctx,
                        n_eval_envs=eval_envs,
                        eval_steps=eval_steps,
                        include_wins=include_wins,
                    )
                    eval_cache["ho_rollout_fn"] = make_heldout_old_rollout_fn(
                        env_ctx,
                        actor_net,
                        critic_net,
                        use_av,
                        cfg_ctx,
                        n_eval_envs=eval_envs,
                        eval_steps=eval_steps,
                        include_wins=False,
                    )
                    if matrix_game is not None and isinstance(raw_env, CooperativeMatrixEnv) and raw_env.horizon == 1:
                        eval_cache["matrix_probs"] = _compile_matrix_prob_fn(
                            actor_net, raw_env._agent_eye, int(cfg_ctx["GRU_HIDDEN_DIM"]), env_ctx.num_agents
                        )
                ev_fn = eval_cache["eval_fn"]
                ho_rollout_fn = eval_cache["ho_rollout_fn"]
                include_wins = bool(eval_cache["include_wins"])

                n_ag = env_ctx.num_agents
                n_ev = cfg_ctx["NUM_ENVS"]
                tb = aux["traj_batch"]
                rewards_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
                values_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
                # Recompute last team value with critic at t=T using aux last_ws / last_done
                last_ws = aux["last_obs_world_state"].swapaxes(0, 1).reshape((cfg_ctx["NUM_ACTORS"], -1))
                _, last_v = critic_net.apply(
                    aux["old_critic_params"], aux["last_cr_hstate"], (last_ws[None, :], aux["last_done"][None, :])
                )
                last_v_en = np.asarray(last_v).squeeze().reshape((n_ag, n_ev)).T
                global_done_te = unflatten_actor_axis(np.asarray(tb.global_done), n_ag, n_ev)[:, :, 0]
                team_adv_raw, team_adv_norm = compute_shared_team_gae(
                    rewards_ten, values_ten, last_v_en, global_done_te, cfg_ctx["GAMMA"], cfg_ctx["GAE_LAMBDA"]
                )

                old_p = aux["old_actor_params"]
                old_c = aux["old_critic_params"]
                prev_p = old_p
                # A shared pairing_group plus the diagnostic ordinal gives paired arms
                # identical Stream B/C keys even when their update counts differ.
                pairing_group = int(run_cfg.get("pairing_group", run_idx))
                diag_ordinal = diag_updates_arr.index(u_step)
                diag_seed_base, eval_seed_base = derive_stream_seeds(base_seed, pairing_group, s_val, diag_ordinal)
                n_ep = int(cfg_ctx["UPDATE_EPOCHS"])

                # Cache old-policy logits on the training batch once across all actor epochs
                train_old_cache = _eval_actor_sequence_logits(actor_net, old_p, aux["ac_init_hstate"], tb, use_av)

                # Stream B: held-out old-policy rollout ONCE per update on diag_seed_base (independent of Stream C)
                kb_reset, kb_env, kb_act_old, _ = split_eval_keys(diag_seed_base)
                _, _, ho_tb, ho_ac_h0, ho_last_v = ho_rollout_fn(old_p, old_c, kb_reset, kb_env, kb_act_old)
                ho_rew_ten = unflatten_actor_axis(np.asarray(ho_tb.reward), n_ag, eval_envs)
                ho_val_ten = unflatten_actor_axis(np.asarray(ho_tb.value), n_ag, eval_envs)
                ho_last_v_en = np.asarray(ho_last_v).reshape((n_ag, eval_envs)).T
                ho_gd_te = unflatten_actor_axis(np.asarray(ho_tb.global_done), n_ag, eval_envs)[:, :, 0].astype(bool)
                ho_adv_gae, _ = compute_shared_team_gae(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, cfg_ctx["GAMMA"], cfg_ctx["GAE_LAMBDA"]
                )
                ho_adv_mc, _, ho_completed_frac = compute_shared_team_mc_advantages(
                    ho_rew_ten, ho_val_ten, ho_last_v_en, ho_gd_te, cfg_ctx["GAMMA"]
                )
                ho_old_cache = _eval_actor_sequence_logits(actor_net, old_p, ho_ac_h0, ho_tb, use_av)

                # Stream C: independent paired CRN evaluation baseline rolled out ONCE per update on eval_seed_base
                kc_reset, kc_env, kc_act_old, _ = split_eval_keys(eval_seed_base)
                out_old_eval = ev_fn(old_p, kc_reset, kc_env, kc_act_old)
                if len(out_old_eval) == 3:
                    r_old_eval, d_old_eval, w_old_eval = out_old_eval
                    w_old_eval_np: np.ndarray | None = np.asarray(w_old_eval)
                else:
                    r_old_eval, d_old_eval = out_old_eval
                    w_old_eval_np = None
                r_old_eval_np = np.asarray(r_old_eval)
                d_old_eval_np = np.asarray(d_old_eval)

                req_comp = bool(run_cfg.get("require_complete_episodes", False))
                for ep_idx in range(n_ep):
                    cand_p = _tree_index(aux["epoch_actor_params"], ep_idx)
                    ckpt_id = f"{run_id}_s{s_val}_u{u_step}_e{ep_idx}"
                    diag_old = compute_candidate_passive_diagnostics(
                        actor_network=actor_net,
                        base_actor_params=old_p,
                        cand_actor_params=cand_p,
                        ac_init_hstate=aux["ac_init_hstate"],
                        traj_batch=tb,
                        team_adv_raw=team_adv_raw,
                        team_adv_norm=team_adv_norm,
                        global_done_te=global_done_te,
                        old_logits_logp_cache=train_old_cache,
                        use_avail_actions=use_av,
                        num_agents=n_ag,
                        num_envs=n_ev,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]),
                        measure_overhead=(ep_idx == 0 and u_step == diag_updates_arr[0]),
                    )
                    diag_ho = compute_candidate_passive_diagnostics(
                        actor_network=actor_net,
                        base_actor_params=old_p,
                        cand_actor_params=cand_p,
                        ac_init_hstate=ho_ac_h0,
                        traj_batch=ho_tb,
                        named_advantages={"gae_": ho_adv_gae, "mc_": ho_adv_mc},
                        global_done_te=ho_gd_te,
                        old_logits_logp_cache=ho_old_cache,
                        key_prefix="ho_",
                        use_avail_actions=use_av,
                        num_agents=n_ag,
                        num_envs=eval_envs,
                        clip_eps=float(cfg_ctx["CLIP_EPS_EFF"]),
                        measure_overhead=False,
                    )
                    eval_old = evaluate_candidate_against_cached_old(
                        ev_fn,
                        r_old_eval_np,
                        d_old_eval_np,
                        cand_p,
                        eval_seed=eval_seed_base,
                        gamma=float(cfg_ctx["GAMMA"]),
                        wins_old=w_old_eval_np,
                        require_complete_episodes=req_comp,
                    )
                    eval_prev = (
                        eval_old
                        if ep_idx == 0
                        else evaluate_checkpoint_pair(
                            ev_fn,
                            prev_p,
                            cand_p,
                            eval_seed=eval_seed_base + 500 + ep_idx,
                            gamma=float(cfg_ctx["GAMMA"]),
                            require_complete_episodes=req_comp,
                        )
                    )

                    row: dict[str, Any] = {
                        "run_id": run_id,
                        "group_id": f"{run_id}__seed{s_val}",
                        "regime": regime,
                        "env_name": str(cfg_ctx["ENV_NAME"]),
                        "train_seed": s_val,
                        "diag_seed": diag_seed_base,
                        "eval_seed": eval_seed_base,
                        "rollout_id": u_step,
                        "update_step": u_step,
                        "actor_epoch": ep_idx,
                        "checkpoint_id": ckpt_id,
                        "env_steps_so_far": (u_step + 1) * int(cfg_ctx["NUM_STEPS"]) * int(cfg_ctx["NUM_ENVS"]),
                        "lr": float(cfg_ctx["LR"]),
                        "update_epochs": int(cfg_ctx["UPDATE_EPOCHS"]),
                        "clip_eps": float(cfg_ctx["CLIP_EPS"]),
                        **diag_old,
                        **diag_ho,
                        "ho_completed_step_frac": ho_completed_frac,
                        "train_heldout_surrogate_gap_g1": float(diag_old["raw_ep_g1"] - diag_ho["ho_gae_ep_g1"]),
                        "train_heldout_surrogate_gap_g2": float(diag_old["raw_ep_g2"] - diag_ho["ho_gae_ep_g2"]),
                        "train_heldout_surrogate_gap_cov_pp": float(diag_old["raw_ep_g_cov_pp"] - diag_ho["ho_gae_ep_g_cov_pp"]),
                        "gae_mc_surrogate_gap_g1": float(diag_ho["ho_gae_ep_g1"] - diag_ho["ho_mc_ep_g1"]),
                        "gae_mc_surrogate_gap_g2": float(diag_ho["ho_gae_ep_g2"] - diag_ho["ho_mc_ep_g2"]),
                        "return_surrogate_residual_g2": float(eval_old["diff_step_return"] - diag_ho["ho_mc_ep_g2"]),
                        "return_surrogate_residual_jis": float(eval_old["diff_step_return"] - diag_ho["ho_mc_joint_is"]),
                        "old_step_return": eval_old["old_step_return"],
                        "cand_step_return": eval_old["cand_step_return"],
                        "eval_diff_step_return": eval_old["diff_step_return"],
                        "eval_diff_step_se": eval_old["diff_step_se"],
                        "old_fixed_horizon_disc_return": eval_old["old_fixed_horizon_disc_return"],
                        "cand_fixed_horizon_disc_return": eval_old["cand_fixed_horizon_disc_return"],
                        "eval_diff_fixed_horizon_disc_return": eval_old["diff_fixed_horizon_disc_return"],
                        "eval_diff_fixed_horizon_disc_se": eval_old["diff_fixed_horizon_disc_se"],
                        "old_disc_ep_return": eval_old["old_disc_ep_return"],
                        "cand_disc_ep_return": eval_old["cand_disc_ep_return"],
                        "eval_diff_disc_ep_return": eval_old["diff_disc_ep_return"],
                        "eval_diff_disc_ep_se": eval_old["diff_disc_ep_se"],
                        "old_ep_return": eval_old["old_ep_return"],
                        "cand_ep_return": eval_old["cand_ep_return"],
                        "eval_diff_ep_return": eval_old["diff_ep_return"],
                        "eval_diff_ep_se": eval_old["diff_ep_se"],
                        "old_complete_ep_return": eval_old["old_complete_ep_return"],
                        "cand_complete_ep_return": eval_old["cand_complete_ep_return"],
                        "eval_diff_complete_ep_return": eval_old["diff_complete_ep_return"],
                        "eval_diff_complete_ep_se": eval_old["diff_complete_ep_se"],
                        "old_complete_disc_ep_return": eval_old["old_complete_disc_ep_return"],
                        "cand_complete_disc_ep_return": eval_old["cand_complete_disc_ep_return"],
                        "eval_diff_complete_disc_ep_return": eval_old["diff_complete_disc_ep_return"],
                        "eval_diff_complete_disc_ep_se": eval_old["diff_complete_disc_ep_se"],
                        "old_win_rate": eval_old["old_win_rate"],
                        "cand_win_rate": eval_old["cand_win_rate"],
                        "eval_diff_win_rate": eval_old["diff_win_rate"],
                        "eval_diff_win_se": eval_old["diff_win_se"],
                        "eval_diff_vs_prev_ep_return": eval_prev["diff_ep_return"],
                        "eval_diff_vs_prev_ep_se": eval_prev["diff_ep_se"],
                        "eval_complete_ep_frac_old": eval_old["complete_ep_frac_old"],
                        "eval_complete_ep_frac_cand": eval_old["complete_ep_frac_cand"],
                        "eval_paired_complete_ep_frac": eval_old["paired_complete_ep_frac"],
                        "eval_mean_episode_len": eval_old["mean_episode_len"],
                        "eval_n_episodes": eval_old["n_completed_episodes"],
                        "eval_n_envs": eval_old["n_eval_envs"],
                    }
                    # Attach exact analytical gain on single-step matrix game if available
                    if "matrix_probs" in eval_cache and matrix_game is not None:
                        m_fn = eval_cache["matrix_probs"]
                        p_old_m = np.clip(np.asarray(m_fn(old_p), dtype=np.float64), 1e-7, 1.0 - 1e-7)
                        p_new_m = np.clip(np.asarray(m_fn(cand_p), dtype=np.float64), 1e-7, 1.0 - 1e-7)
                        exact_ords = matrix_game.exact_orders(p_old_m, p_new_m)
                        row["oracle_matrix_gain"] = float(matrix_game.expected(p_new_m) - matrix_game.expected(p_old_m))
                        row["oracle_matrix_g1"] = float(exact_ords[1])
                        row["oracle_matrix_i2"] = float(exact_ords[2])
                        row["oracle_matrix_r3"] = float(exact_ords[3])
                    else:
                        row["oracle_matrix_gain"] = float("nan")
                        row["oracle_matrix_g1"] = float("nan")
                        row["oracle_matrix_i2"] = float("nan")
                        row["oracle_matrix_r3"] = float("nan")

                    checkpoint_rows.append(row)
                    prev_p = cand_p

            out_run = run_mappo_instrumented(
                train_cfg,
                jax.random.PRNGKey(s_val),
                raw_env=raw_env,
                diag_updates=diag_updates,
                on_update_snapshot=_on_snapshot,
            )
            for h in out_run["history"]:
                history_rows.append({"run_id": run_id, "train_seed": s_val, "regime": regime, **h})
            run_summaries.append({
                "run_id": run_id,
                "train_seed": s_val,
                "regime": regime,
                "env_name": str(out_run["config"]["ENV_NAME"]),
                "num_updates": int(out_run["config"]["NUM_UPDATES"]),
                "total_env_steps": int(out_run["config"]["NUM_UPDATES"] * out_run["config"]["ENV_STEPS_PER_UPDATE"]),
                "wall_s": float(out_run["history"][-1]["wall_s"]),
                "final_mean_returned_episode_return": out_run["history"][-1]["mean_returned_episode_return"],
                "n_diagnostic_updates": len(diag_updates),
            })
            print(
                f"Completed {run_id} seed {s_val}: "
                f"{out_run['config']['NUM_UPDATES'] * out_run['config']['ENV_STEPS_PER_UPDATE']} "
                f"environment interactions in {out_run['history'][-1]['wall_s']:.1f}s",
                flush=True,
            )

    _write_dicts_csv(output_dir / "checkpoints.csv", checkpoint_rows)
    _write_dicts_csv(output_dir / "training_history.csv", history_rows)
    meta = {
        "upstream_repo": UPSTREAM_JAXMARL_REPO,
        "upstream_commit": UPSTREAM_JAXMARL_COMMIT,
        "upstream_license": UPSTREAM_JAXMARL_LICENSE,
        "config": config_spec,
        "run_summaries": run_summaries,
        "n_checkpoint_rows": len(checkpoint_rows),
        "n_history_rows": len(history_rows),
    }
    (output_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _write_dicts_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Run passive MAPPO instrumentation experiments (PR #4).")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    spec = json.loads(args.config.read_text())
    out = args.output if args.output is not None else Path(spec["output"])
    res = run_passive_mappo_experiment(spec, out)
    print(f"Wrote {res['n_checkpoint_rows']} checkpoint diagnostic rows to {out}")


if __name__ == "__main__":
    main()
