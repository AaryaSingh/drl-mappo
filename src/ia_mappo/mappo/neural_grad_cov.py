"""Matrix-free trajectory-cluster neural gradient covariance and Adam preconditioning diagnostics."""
from __future__ import annotations

import time
import tracemalloc
from typing import Any

import jax
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import numpy as np


def extract_adam_moments(
    opt_state: Any,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """Extract Adam `(count, mu, nu)` and bias-corrected diagonal preconditioner from optax state."""
    adam_state = None

    def _find_adam(node: Any) -> None:
        nonlocal adam_state
        if adam_state is not None:
            return
        if hasattr(node, "mu") and hasattr(node, "nu") and hasattr(node, "count"):
            adam_state = node
            return
        if isinstance(node, (tuple, list)):
            for item in node:
                _find_adam(item)

    _find_adam(opt_state)
    if adam_state is None:
        return {
            "has_moments": False,
            "count": 0,
            "mu_norm": 0.0,
            "nu_norm": 0.0,
            "p_diag": None,
        }

    count_val = int(np.asarray(adam_state.count))
    mu_flat, _ = ravel_pytree(adam_state.mu)
    nu_flat, _ = ravel_pytree(adam_state.nu)
    mu_np = np.asarray(mu_flat, dtype=np.float64)
    nu_np = np.asarray(nu_flat, dtype=np.float64)

    if count_val <= 0:
        return {
            "has_moments": False,
            "count": 0,
            "mu_norm": float(np.linalg.norm(mu_np)),
            "nu_norm": float(np.linalg.norm(nu_np)),
            "p_diag": None,
        }

    v_hat = np.maximum(nu_np / (1.0 - (beta2 ** count_val)), 0.0)
    p_diag = 1.0 / (np.sqrt(v_hat) + float(eps))
    return {
        "has_moments": True,
        "count": count_val,
        "mu_norm": float(np.linalg.norm(mu_np)),
        "nu_norm": float(np.linalg.norm(nu_np)),
        "p_diag": p_diag,
    }


def _reshape_traj_to_env_agent_time(
    traj_batch: Any,
    ac_init_hstate: jax.Array,
    num_agents: int,
    num_envs: int,
    use_avail_actions: bool,
) -> dict[str, jax.Array]:
    """Reshape `(T, N*E, ...)` trajectory batch into `(E, T, N, ...)` for vmap over env clusters."""
    t_steps = traj_batch.obs.shape[0]
    obs_e = jnp.swapaxes(traj_batch.obs.reshape((t_steps, num_agents, num_envs, -1)), 0, 2)  # (E, N, T, D)
    obs_e = jnp.swapaxes(obs_e, 1, 2)  # (E, T, N, D)

    done_e = jnp.swapaxes(traj_batch.done.reshape((t_steps, num_agents, num_envs)), 0, 2)
    done_e = jnp.swapaxes(done_e, 1, 2)  # (E, T, N)

    act_e = jnp.swapaxes(traj_batch.action.reshape((t_steps, num_agents, num_envs)), 0, 2)
    act_e = jnp.swapaxes(act_e, 1, 2)  # (E, T, N)

    logp_e = jnp.swapaxes(traj_batch.log_prob.reshape((t_steps, num_agents, num_envs)), 0, 2)
    logp_e = jnp.swapaxes(logp_e, 1, 2)  # (E, T, N)

    h0_e = jnp.swapaxes(ac_init_hstate.reshape((num_agents, num_envs, -1)), 0, 1)  # (E, N, H)

    if use_avail_actions:
        avail_e = jnp.swapaxes(traj_batch.avail_actions.reshape((t_steps, num_agents, num_envs, -1)), 0, 2)
        avail_e = jnp.swapaxes(avail_e, 1, 2)
    else:
        avail_e = jnp.ones((num_envs, t_steps, num_agents, 1), dtype=jnp.float32)

    return {
        "obs_e": obs_e,
        "done_e": done_e,
        "act_e": act_e,
        "logp_e": logp_e,
        "h0_e": h0_e,
        "avail_e": avail_e,
    }


def compute_cluster_gradients(
    actor_network: Any,
    actor_params: Any,
    ac_init_hstate: jax.Array,
    traj_batch: Any,
    adv_te: np.ndarray,
    *,
    num_agents: int,
    num_envs: int,
    use_avail_actions: bool,
    agent_index: int | None = None,
) -> np.ndarray:
    """Compute per-environment trajectory-cluster gradients `(E, D)` via JAX `vmap(grad)`.

    If `agent_index` is None, differentiates the agent-averaged surrogate `(1/N) sum_i L_{e,i}`.
    If `agent_index` is an int `i`, differentiates `L_{e,i}` for that single agent.
    """
    packed = _reshape_traj_to_env_agent_time(
        traj_batch, ac_init_hstate, num_agents, num_envs, use_avail_actions
    )
    adv_et = jnp.asarray(adv_te.T, dtype=jnp.float32)  # (E, T)

    def _env_grad(obs_tna, done_tna, act_tna, logp_tna, h0_na, avail_tna, adv_t):
        def _loss(params):
            ac_in = (obs_tna, done_tna, avail_tna) if use_avail_actions else (obs_tna, done_tna)
            _, pi = actor_network.apply(params, h0_na, ac_in)
            logp = pi.log_prob(act_tna)
            ratio = jnp.exp(logp - logp_tna)
            surr_tn = ratio * adv_t[:, None]
            if agent_index is None:
                return jnp.mean(surr_tn)
            return jnp.mean(surr_tn[:, agent_index])

        g_tree = jax.grad(_loss)(actor_params)
        g_flat, _ = ravel_pytree(g_tree)
        return g_flat

    grads_ed = jax.jit(
        jax.vmap(_env_grad, in_axes=(0, 0, 0, 0, 0, 0, 0))
    )(
        packed["obs_e"],
        packed["done_e"],
        packed["act_e"],
        packed["logp_e"],
        packed["h0_e"],
        packed["avail_e"],
        adv_et,
    )
    return np.asarray(grads_ed, dtype=np.float64)


def summarize_matrix_free_grad_cov(
    cluster_grads_ed: np.ndarray,
    *,
    p_diag: np.ndarray | None = None,
    update_dir_d: np.ndarray | None = None,
    n_proj: int | None = None,
    sketch_seed: int = 0,
) -> dict[str, float]:
    """Compute exact matrix-free gradient-noise statistics from `(E, D)` cluster gradients.

    Never allocates a `D x D` covariance matrix. Optionally computes a reproducible
    Rademacher sketch (`n_proj` projections) as a randomized cross-check.
    """
    cg = np.asarray(cluster_grads_ed, dtype=np.float64)
    if cg.ndim != 2 or cg.shape[0] < 2:
        raise ValueError(f"Expected 2D cluster_grads with E >= 2, got {cg.shape}")
    b = cg.shape[0]
    g_bar = cg.mean(axis=0)
    centered = cg - g_bar
    g_norm_sq = float(np.dot(g_bar, g_bar))
    g_norm = float(np.sqrt(g_norm_sq))

    noise_trace = float(np.sum(centered * centered) / float(b - 1))
    grad_snr = float(g_norm_sq / max(noise_trace / float(b), 1e-18))

    if update_dir_d is not None:
        u = np.asarray(update_dir_d, dtype=np.float64)
        u_norm = float(np.linalg.norm(u))
        if u_norm > 1e-15:
            u_unit = u / u_norm
            proj = centered @ u_unit
            dir_var = float(np.sum(proj * proj) / float(b - 1))
            step_dot_g = float(np.dot(u, g_bar))
        else:
            dir_var = 0.0
            step_dot_g = 0.0
    else:
        dir_var = float("nan")
        step_dot_g = float("nan")

    if p_diag is not None:
        pd = np.asarray(p_diag, dtype=np.float64)
        adam_precond_trace = float(np.sum((centered * centered) * pd[None, :]) / float(b - 1))
        adam_step_norm = float(np.sqrt(np.sum((g_bar * g_bar) * (pd * pd))))
    else:
        adam_precond_trace = float("nan")
        adam_step_norm = float("nan")

    out: dict[str, float] = {
        "n_clusters": float(b),
        "param_dim": float(cg.shape[1]),
        "grad_norm": g_norm,
        "grad_noise_trace": noise_trace,
        "grad_snr": grad_snr,
        "directional_grad_var": dir_var,
        "step_dot_grad": step_dot_g,
        "adam_precond_trace": adam_precond_trace,
        "adam_precond_grad_norm": adam_step_norm,
    }

    if n_proj is not None and int(n_proj) > 0:
        rng = np.random.default_rng(int(sketch_seed))
        z = rng.choice([-1.0, 1.0], size=(int(n_proj), cg.shape[1]))
        cz = centered @ z.T
        sketch_trace = float(np.mean(np.sum(cz * cz, axis=0)) / float(b - 1))
        out["sketch_noise_trace"] = sketch_trace
        if p_diag is not None:
            pd = np.asarray(p_diag, dtype=np.float64)
            pz = z * pd[None, :]
            cpz = centered @ pz.T
            out["sketch_adam_precond_trace"] = float(np.mean(np.sum(cz * cpz, axis=0)) / float(b - 1))
        else:
            out["sketch_adam_precond_trace"] = float("nan")

    return out


def compute_neural_gradient_diagnostics(
    actor_network: Any,
    actor_params: Any,
    ac_init_hstate: jax.Array,
    traj_batch: Any,
    adv_te: np.ndarray,
    *,
    num_agents: int,
    num_envs: int,
    use_avail_actions: bool,
    opt_state: Any | None = None,
    cand_actor_params: Any | None = None,
    n_proj: int | None = 64,
    sketch_seed: int = 0,
    measure_overhead: bool = False,
) -> dict[str, Any]:
    """Compute full matrix-free trajectory-cluster gradient covariance diagnostics."""
    t0 = time.perf_counter()
    if measure_overhead:
        tracemalloc.start()

    moments = extract_adam_moments(opt_state) if opt_state is not None else {
        "has_moments": False,
        "count": 0,
        "mu_norm": 0.0,
        "nu_norm": 0.0,
        "p_diag": None,
    }

    update_dir_d: np.ndarray | None = None
    if cand_actor_params is not None:
        base_flat, _ = ravel_pytree(actor_params)
        cand_flat, _ = ravel_pytree(cand_actor_params)
        update_dir_d = np.asarray(cand_flat, dtype=np.float64) - np.asarray(base_flat, dtype=np.float64)

    mean_grads_ed = compute_cluster_gradients(
        actor_network,
        actor_params,
        ac_init_hstate,
        traj_batch,
        adv_te,
        num_agents=num_agents,
        num_envs=num_envs,
        use_avail_actions=use_avail_actions,
        agent_index=None,
    )
    stats = summarize_matrix_free_grad_cov(
        mean_grads_ed,
        p_diag=moments["p_diag"],
        update_dir_d=update_dir_d,
        n_proj=n_proj,
        sketch_seed=sketch_seed,
    )

    # Per-agent gradient variance and cross-agent covariance (O(E*D) peak memory per agent)
    per_agent_traces: list[float] = []
    for i in range(int(num_agents)):
        g_i_ed = compute_cluster_gradients(
            actor_network,
            actor_params,
            ac_init_hstate,
            traj_batch,
            adv_te,
            num_agents=num_agents,
            num_envs=num_envs,
            use_avail_actions=use_avail_actions,
            agent_index=i,
        )
        c_i = g_i_ed - g_i_ed.mean(axis=0)
        per_agent_traces.append(float(np.sum(c_i * c_i) / float(num_envs - 1)))

    sum_agent_var = float(sum(per_agent_traces))
    cross_agent_cov = float((num_agents ** 2) * stats["grad_noise_trace"] - sum_agent_var)

    peak_mem_mb = float("nan")
    if measure_overhead:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes / (1024.0 * 1024.0))

    elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
    return {
        **stats,
        "per_agent_grad_var_sum": sum_agent_var,
        "per_agent_grad_var_mean": float(sum_agent_var / max(num_agents, 1)),
        "cross_agent_grad_cov": cross_agent_cov,
        "cross_agent_cov_ratio": float(cross_agent_cov / max(sum_agent_var, 1e-18)),
        "adam_has_moments": bool(moments["has_moments"]),
        "adam_step_count": int(moments["count"]),
        "adam_mu_norm": float(moments["mu_norm"]),
        "adam_nu_norm": float(moments["nu_norm"]),
        "grad_cov_wall_ms": elapsed_ms,
        "grad_cov_peak_mem_mb": peak_mem_mb,
    }
