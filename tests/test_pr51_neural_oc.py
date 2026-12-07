"""Stage A tests for PR #5.1 Neural OC-MAPPO architectures, matrix-free covariance, and passive runner."""
from __future__ import annotations

from pathlib import Path

import jax
from jax.flatten_util import ravel_pytree
import numpy as np

from ia_mappo.mappo.baseline import (
    _build_mappo_components,
    count_params,
    default_mpe_config,
    run_mappo_instrumented,
    run_upstream_scan_baseline,
)
from ia_mappo.mappo.neural_grad_cov import (
    compute_cluster_gradients,
    compute_neural_gradient_diagnostics,
    summarize_matrix_free_grad_cov,
)
from ia_mappo.mappo.neural_oc_runner import run_neural_oc_experiment


def test_configurable_neural_architectures_and_param_counts() -> None:
    counts = {}
    for arch in ("mlp", "gru"):
        for width in (32, 64, 128, 256):
            cfg = default_mpe_config(
                ENV_NAME="MPE_simple_spread_v3",
                ACTOR_ARCH=arch,
                SHARE_ACTOR_PARAMS=True,
                FC_DIM_SIZE=width,
                GRU_HIDDEN_DIM=width,
                NUM_ENVS=4,
                NUM_STEPS=8,
                TOTAL_TIMESTEPS=64,
                NUM_MINIBATCHES=2,
            )
            _, _, _, _, _, init_state, _, _ = _build_mappo_components(cfg)
            rs = init_state(jax.random.PRNGKey(0))
            counts[(arch, width, True)] = count_params(rs[0][0].params)

    for width in (32, 64, 128, 256):
        assert counts[("mlp", width, True)] < counts[("gru", width, True)]
    assert counts[("gru", 32, True)] < counts[("gru", 64, True)] < counts[("gru", 128, True)] < counts[("gru", 256, True)]

    cfg_ind = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        ACTOR_ARCH="gru",
        SHARE_ACTOR_PARAMS=False,
        FC_DIM_SIZE=64,
        GRU_HIDDEN_DIM=64,
        NUM_ENVS=4,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=64,
        NUM_MINIBATCHES=2,
    )
    env, _, _, _, _, init_ind, _, _ = _build_mappo_components(cfg_ind)
    rs_ind = init_ind(jax.random.PRNGKey(0))
    assert count_params(rs_ind[0][0].params) == env.num_agents * counts[("gru", 64, True)]


def test_baseline_trajectory_equivalence_preserved() -> None:
    cfg = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=4,
        NUM_STEPS=16,
        TOTAL_TIMESTEPS=128,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
    )
    key = jax.random.PRNGKey(17)
    base = run_upstream_scan_baseline(cfg, key)
    inst = run_mappo_instrumented(cfg, key, diag_updates=[0, 1])

    for a, b in zip(jax.tree.leaves(base["actor_params"]), jax.tree.leaves(inst["actor_params"])):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-6)


def test_matrix_free_gradient_covariance_matches_exact_dense() -> None:
    cfg = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        ACTOR_ARCH="mlp",
        SHARE_ACTOR_PARAMS=True,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        NUM_ENVS=8,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=64,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
    )
    captured: dict[str, object] = {}

    def _snap(u_step, aux, ctx):
        if u_step == 0:
            captured["aux"] = aux
            captured["ctx"] = ctx

    run_mappo_instrumented(cfg, jax.random.PRNGKey(3), diag_updates=[0], on_update_snapshot=_snap)
    aux = captured["aux"]  # type: ignore[assignment]
    ctx = captured["ctx"]  # type: ignore[assignment]

    n_ag = ctx["env"].num_agents  # type: ignore[index]
    n_ev = cfg["NUM_ENVS"]
    tb = aux["traj_batch"]  # type: ignore[index]
    adv_te = np.asarray(aux["advantages"], dtype=np.float64).reshape((cfg["NUM_STEPS"], n_ag, n_ev))[:, 0, :]
    adv_te = (adv_te - adv_te.mean()) / (adv_te.std() + 1e-8)

    grads_ed = compute_cluster_gradients(
        ctx["actor_network"],  # type: ignore[index]
        aux["old_actor_params"],  # type: ignore[index]
        aux["ac_init_hstate"],  # type: ignore[index]
        tb,
        adv_te,
        num_agents=n_ag,
        num_envs=n_ev,
        use_avail_actions=ctx["use_avail_actions"],  # type: ignore[index]
    )
    sigma_dense = np.cov(grads_ed, rowvar=False, ddof=1)
    rng = np.random.default_rng(7)
    p_diag = rng.uniform(0.5, 2.0, size=(grads_ed.shape[1],))
    u_vec = rng.normal(size=(grads_ed.shape[1],))
    u_unit = u_vec / np.linalg.norm(u_vec)

    mf = summarize_matrix_free_grad_cov(
        grads_ed, p_diag=p_diag, update_dir_d=u_vec, n_proj=512, sketch_seed=11
    )
    assert np.isclose(mf["grad_noise_trace"], np.trace(sigma_dense), rtol=1e-7, atol=1e-10)
    assert np.isclose(mf["adam_precond_trace"], np.trace(np.diag(p_diag) @ sigma_dense), rtol=1e-7, atol=1e-10)
    assert np.isclose(mf["directional_grad_var"], float(u_unit @ sigma_dense @ u_unit), rtol=1e-7, atol=1e-10)
    assert abs(mf["sketch_noise_trace"] - mf["grad_noise_trace"]) / max(mf["grad_noise_trace"], 1e-12) < 0.25

    # Exact cross-agent covariance check
    per_agent = [
        compute_cluster_gradients(
            ctx["actor_network"],  # type: ignore[index]
            aux["old_actor_params"],  # type: ignore[index]
            aux["ac_init_hstate"],  # type: ignore[index]
            tb,
            adv_te,
            num_agents=n_ag,
            num_envs=n_ev,
            use_avail_actions=ctx["use_avail_actions"],  # type: ignore[index]
            agent_index=i,
        )
        for i in range(n_ag)
    ]
    exact_cross = 0.0
    for i in range(n_ag):
        for j in range(n_ag):
            if i == j:
                continue
            ci = per_agent[i] - per_agent[i].mean(axis=0)
            cj = per_agent[j] - per_agent[j].mean(axis=0)
            exact_cross += float(np.sum(ci * cj) / float(n_ev - 1))

    diag_full = compute_neural_gradient_diagnostics(
        ctx["actor_network"],  # type: ignore[index]
        aux["old_actor_params"],  # type: ignore[index]
        aux["ac_init_hstate"],  # type: ignore[index]
        tb,
        adv_te,
        num_agents=n_ag,
        num_envs=n_ev,
        use_avail_actions=ctx["use_avail_actions"],  # type: ignore[index]
        opt_state=aux["old_actor_opt_state"],  # type: ignore[index]
        measure_overhead=True,
    )
    assert np.isclose(diag_full["cross_agent_grad_cov"], exact_cross, rtol=1e-5, atol=1e-7)
    assert diag_full["grad_cov_peak_mem_mb"] >= 0.0


def test_neural_oc_runner_smoke_and_epoch_zero_invariants(tmp_path: Path) -> None:
    spec = {
        "seed": 123,
        "runs": [
            {
                "run_id": "smoke_mlp32",
                "regime": "nominal",
                "seeds": [0],
                "eval_envs": 8,
                "eval_steps": 16,
                "max_diag_updates": 2,
                "max_logo_updates": 1,
                "logo_groups": 2,
                "grad_sketch_proj": 16,
                "mappo": {
                    "ENV_NAME": "MPE_simple_spread_v3",
                    "ACTOR_ARCH": "mlp",
                    "SHARE_ACTOR_PARAMS": True,
                    "FC_DIM_SIZE": 32,
                    "GRU_HIDDEN_DIM": 32,
                    "NUM_ENVS": 4,
                    "NUM_STEPS": 16,
                    "TOTAL_TIMESTEPS": 128,
                    "UPDATE_EPOCHS": 2,
                    "NUM_MINIBATCHES": 2,
                },
            }
        ],
    }
    res = run_neural_oc_experiment(spec, tmp_path)
    assert res["n_checkpoints"] == 2 * (2 + 1)  # 2 diag updates * (epoch 0 + 2 epochs)
    assert (tmp_path / "neural_oc_checkpoints.csv").exists()
    assert (tmp_path / "neural_oc_logo.csv").exists()
    assert (tmp_path / "neural_oc_summary.json").exists()
    assert (tmp_path / "neural_oc_report.md").exists()

    import csv

    with (tmp_path / "neural_oc_checkpoints.csv").open() as f:
        rows = list(csv.DictReader(f))
    ep0_rows = [r for r in rows if int(r["actor_epoch"]) == 0]
    assert len(ep0_rows) == 2
    for r in ep0_rows:
        assert float(r["opt_sgd_heuristic"]) == 0.0
        assert float(r["opt_adam_precond"]) == 0.0
        assert float(r["opt_adam_influence"]) == 0.0
        assert float(r["train_g1"]) == 0.0
