"""Error budget with imperfect critics and same-batch candidates in the exact MDP (PR #4.2 Experiment F).

Experiment E (`multistep_temporal.py`) found that second-order corrections pay off at realistic batch
sizes only with exact advantages, and only for candidates independent of the batch. This experiment
fills the gap between those extremes, where the exact return change `Delta J` is still known:

* **Critic quality.** GAE at `lambda = 0.95` (MAPPO's setting) and `lambda = 0` (one-step TD), each
  with the exact old value function (`_e0`) and with a value function carrying a fixed per-`(t, s)`
  error of 2x or 8x the RMS advantage (`_e2`, `_e8`). Error levels were chosen from a calibration of
  advantage correlations only (no estimator outcomes): at `lambda = 0.95` they give correlations
  with the exact advantage of roughly 0.27, 0.23 and 0.10 at `H = 32`. The achieved correlations are
  recorded per cell. The real runs only report GAE-versus-MC correlations (0.126 on MPE, 0.039 on
  SMAX); the like-for-like figure here is the correlation with MC advantages, which came out at
  0.37-0.39 for `_e8`, so on that loose comparison the real runs are noisier than the noisiest
  setting here (an earlier version of this note compared them to the exact-advantage figure).
* **Same-batch candidates.** The candidate is built from the batch's own gradient estimate of the
  first-order surrogate (one step, or eight re-linearised steps, to a matched KL), then scored both
  on that batch (`in_sample`) and on an equal-size independent batch (`held_out`) against its own
  exact `Delta J`. The tabular policy has only `S * N` parameters, so the in-sample bias measured
  here is a lower bound on what a neural policy trained for several epochs shows.
* **Destructive interference.** A stratum of candidates whose exact first-order gain is positive
  while the exact return change is negative, with a magnitude floor, selected on exact quantities.

Pre-specified questions (fixed before any data from this sweep was seen). Primary slice: coupled
rewards, `KL = 0.03`, `H = 32`, transition modes pooled, each MDP size and each of `B = 64` and
`B = 256` reported separately. An estimator "helps" when its RMSE against `Delta J` is at least
10% below both G1 and, for T2 estimators, `cov_i2`, with the 95% MDP-clustered bootstrap CI of the
change against G1 excluding zero.

1. Critic quality: for independent candidates, does shrunk I2 (`cov_i2`) help under each GAE
   advantage kind?
2. Same batch: for batch-optimised candidates, does `cov_i2` help when evaluated on a held-out batch,
   and when evaluated in-sample? How large is the in-sample bias of G1 relative to `|Delta J|`?
3. Destructive interference: on that stratum, does `cov_i2` (or a T2 estimator) lower the
   false-accept rate relative to G1 by at least 10 percentage points, and at what cost in false
   rejections of beneficial candidates?

Report changes made after a look at one full-preset seed (seed 0, also one of the pooled seeds),
all descriptive, with slices, thresholds and the "helps" rules untouched: destructive-interference
incidence is taken over every MDP searched rather than only those with a hit, that table prints its
MDP and estimate counts, and the same-batch table prints the share of harmful candidates and the
held-out G1 bias next to the in-sample one.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np

from .multistep_mdp import (
    CooperativeMDP,
    ExactPolicyEvaluation,
    evaluate_policy_exact,
    exact_policy_gradient,
    joint_action_probs,
    make_cooperative_mdp,
    match_mdp_kl,
)
from .multistep_temporal import (
    ESTIMATORS,
    HARM_TOL,
    T2_ESTIMATORS,
    batch_estimates,
    load_validated_seed_trials,
    per_trajectory_statistics,
    ratio_tables,
    sample_old_trajectories,
    second_order_decomposition,
    trajectory_advantages,
)

# Advantage kinds: (name, GAE lambda, critic error in units of the RMS exact advantage); None = not GAE.
ADV_SPECS: tuple[tuple[str, float | None, float | None], ...] = (
    ("exact", None, None),
    ("mc", None, None),
    ("gae95_e0", 0.95, 0.0),
    ("gae95_e2", 0.95, 2.0),
    ("gae95_e8", 0.95, 8.0),
    ("gae0_e0", 0.0, 0.0),
    ("gae0_e2", 0.0, 2.0),
)
ADV_NAMES: tuple[str, ...] = tuple(spec[0] for spec in ADV_SPECS)
SAME_BATCH_STEPS: tuple[int, ...] = (1, 8)
EXACT_MODELS: tuple[str, ...] = ("g1", "g2", "g2t")
PRACTICAL_RMSE_REDUCTION = 0.10
PRACTICAL_FAR_REDUCTION = 0.10
DI_FLOOR_FRACTION = 0.10


# ---------------------------------------------------------------------------
# Advantage estimators
# ---------------------------------------------------------------------------


def advantage_rms(mdp: CooperativeMDP, eval_old: ExactPolicyEvaluation, p_old: np.ndarray) -> float:
    """RMS of the exact old advantage under the discounted old occupancy and old policy."""
    pi_old = joint_action_probs(p_old, mdp.action_bits)
    second = np.einsum("ts,sk,tsk->", eval_old.d, pi_old, eval_old.adv ** 2)
    return float(np.sqrt(second / eval_old.z_norm))


def perturbed_value_function(
    eval_old: ExactPolicyEvaluation,
    error_scale: float,
    noise: np.ndarray,
) -> np.ndarray:
    """`V_hat[t, s] = V_old[t, s] + error_scale * noise[t, s]` for `t < H`; the terminal row stays zero.

    `noise` is a fixed `(H, S)` array, so the error is a systematic function of `(t, s)` (as for a
    misfitted critic) rather than noise redrawn per transition.
    """
    v_hat = eval_old.v.copy()
    v_hat[:-1] += float(error_scale) * noise
    return v_hat


def gae_advantages(
    mdp: CooperativeMDP,
    v_hat: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    lam: float,
) -> np.ndarray:
    """`(n_traj, H)` GAE advantages from a value table `v_hat` of shape `(H + 1, S)`."""
    t_idx = np.arange(mdp.horizon)[None, :]
    rewards = mdp.rewards[states, actions]
    v_now = v_hat[t_idx, states]
    v_next = np.zeros_like(v_now)
    v_next[:, :-1] = v_now[:, 1:]
    delta = rewards + mdp.gamma * v_next - v_now
    adv = np.empty_like(delta)
    acc = np.zeros(delta.shape[0], dtype=np.float64)
    for t in range(mdp.horizon - 1, -1, -1):
        acc = delta[:, t] + mdp.gamma * lam * acc
        adv[:, t] = acc
    return adv


def advantages_by_kind(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    critics: dict[float, np.ndarray],
    states: np.ndarray,
    actions: np.ndarray,
) -> dict[str, np.ndarray]:
    """All advantage kinds in `ADV_SPECS` for one set of trajectories; `critics` maps error level to `V_hat`."""
    out: dict[str, np.ndarray] = {}
    for name, lam, eps in ADV_SPECS:
        if lam is None or eps is None:
            out[name] = trajectory_advantages(mdp, eval_old, states, actions, name)
        else:
            out[name] = gae_advantages(mdp, critics[eps], states, actions, lam)
    return out


# ---------------------------------------------------------------------------
# Candidate construction
# ---------------------------------------------------------------------------


def batch_surrogate_gradient(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    p_now: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
) -> np.ndarray:
    """Gradient in logit space at `p_now` of the batch first-order surrogate `G1_hat(p)`.

    `G1_hat(p) = mean_traj sum_t gamma^t A_hat_t sum_i (pi_p,i / pi_old,i - 1) / z`, so the gradient
    with respect to `logit[s, i]` is `mean_traj sum_t gamma^t A_hat_t r_i (a_i - p_now[s, i]) 1[s_t = s] / z`.
    """
    disc = np.power(mdp.gamma, np.arange(mdp.horizon, dtype=np.float64)) / eval_old.z_norm
    w = (advantages * disc[None, :]).ravel()
    flat_s = states.ravel()
    bits = mdp.action_bits[actions.ravel()]  # (n, N)
    pn = np.clip(p_now, 1e-12, 1.0 - 1e-12)[flat_s]
    po = np.clip(p_old, 1e-12, 1.0 - 1e-12)[flat_s]
    ratio = np.where(bits == 1, pn / po, (1.0 - pn) / (1.0 - po))
    vals = w[:, None] * ratio * (bits - pn)
    grad = np.empty((mdp.n_states, mdp.n_agents), dtype=np.float64)
    for i in range(mdp.n_agents):
        grad[:, i] = np.bincount(flat_s, weights=vals[:, i], minlength=mdp.n_states)
    return grad / float(states.shape[0])


def same_batch_candidate(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    target_kl: float,
    n_steps: int,
) -> np.ndarray:
    """Candidate from `n_steps` re-linearised ascent steps on the batch surrogate, ending at `target_kl`.

    Each step adds the unit batch gradient at the current policy to the cumulative logit direction
    and moves to KL `target_kl * k / n_steps` along it, so every candidate ends at the same KL and
    only the direction depends on the number of steps.
    """
    direction = np.zeros_like(p_old)
    p_now = p_old
    for k in range(1, int(n_steps) + 1):
        grad = batch_surrogate_gradient(mdp, eval_old, p_old, p_now, states, actions, advantages)
        norm = float(np.linalg.norm(grad))
        if norm <= 1e-15:
            break
        direction = direction + grad / norm
        p_now = match_mdp_kl(eval_old.d, p_old, direction, target_kl * k / float(n_steps))
    return p_now


def find_destructive_candidates(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    target_kl: float,
    rng: np.random.Generator,
    n_try: int,
    n_keep: int,
) -> tuple[list[tuple[np.ndarray, dict[str, float]]], dict[str, float]]:
    """Search random matched-KL directions for destructive interference on exact quantities.

    A candidate qualifies when its exact first-order gain is positive and its exact return change
    is negative, each by at least `DI_FLOOR_FRACTION` of the median `|Delta J|` among the tried
    directions. The `n_keep` most harmful qualifying candidates are returned with incidence counts.
    """
    tried: list[tuple[np.ndarray, dict[str, float]]] = []
    for _ in range(int(n_try)):
        p_new = match_mdp_kl(eval_old.d, p_old, rng.normal(size=p_old.shape), target_kl)
        tried.append((p_new, second_order_decomposition(mdp, p_old, p_new, eval_old=eval_old)))
    dj = np.array([d["delta_j_norm"] for _, d in tried])
    g1 = np.array([d["g1_norm"] for _, d in tried])
    floor = DI_FLOOR_FRACTION * float(np.median(np.abs(dj)))
    sign_only = (g1 > HARM_TOL) & (dj < -HARM_TOL)
    qualified = (g1 >= floor) & (dj <= -floor) & sign_only
    order = [int(i) for i in np.argsort(dj) if qualified[i]][: int(n_keep)]
    g2_neg = np.array([d["g2_norm"] < 0.0 for _, d in tried])
    g2t_neg = np.array([d["g2t_norm"] < 0.0 for _, d in tried])
    n_q = int(qualified.sum())
    info = {
        "di_n_try": float(n_try),
        "di_n_sign_only": float(sign_only.sum()),
        "di_n_qualified": float(n_q),
        "di_n_exact_g2_negative": float((qualified & g2_neg).sum()),
        "di_n_exact_g2t_negative": float((qualified & g2t_neg).sum()),
    }
    return [tried[i] for i in order], info


# ---------------------------------------------------------------------------
# Sweep (one seed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetSweepConfig:
    """Grid for the error-budget sweep. `horizons` holds `(H, gamma)` pairs; `sizes` holds `(N, S)`."""

    sizes: tuple[tuple[int, int], ...] = ((3, 4), (5, 16))
    transition_modes: tuple[str, ...] = ("random_softmax", "directional_chain")
    horizons: tuple[tuple[int, float], ...] = ((8, 0.95), (32, 0.95), (64, 0.99))
    taus: tuple[float, ...] = (0.5,)
    couplings: tuple[float, ...] = (0.0, 1.0)
    kls: tuple[float, ...] = (0.03, 0.10)
    batch_sizes: tuple[int, ...] = (16, 64, 256, 1024)
    n_mdps_per_cell: int = 8
    n_reps: int = 2
    pool_size: int = 4096
    max_chunks_independent: int = 16
    max_chunks_same_batch: int = 8
    di_n_try: int = 48
    di_n_keep: int = 2


PRESETS: dict[str, BudgetSweepConfig] = {
    "full": BudgetSweepConfig(),
    "smoke": BudgetSweepConfig(
        sizes=((3, 4),),
        horizons=((8, 0.95),),
        couplings=(1.0,),
        kls=(0.10,),
        batch_sizes=(16, 64),
        n_mdps_per_cell=2,
        n_reps=1,
        pool_size=256,
        max_chunks_independent=4,
        max_chunks_same_batch=2,
        di_n_try=12,
    ),
}


class _Accumulator:
    """Sums over (candidate, batch) estimates for one output row."""

    def __init__(self) -> None:
        n_est = len(ESTIMATORS)
        self.n = 0.0
        self.n_harm = 0.0
        self.n_ben = 0.0
        self.n_di = 0.0
        self.n_cand = 0.0
        self.sum_dj = 0.0
        self.sum_abs_dj = 0.0
        self.sum_kl = 0.0
        self.sse = np.zeros(n_est)
        self.serr = np.zeros(n_est)
        self.acc_harm = np.zeros(n_est)
        self.rej_ben = np.zeros(n_est)
        self.acc_di = np.zeros(n_est)
        self.sse_exact = np.zeros(len(EXACT_MODELS))

    def add(self, est: np.ndarray, dec: dict[str, float]) -> None:
        target = dec["delta_j_norm"]
        k = float(est.shape[1])
        err = est - target
        accepted = np.sum(est > 0.0, axis=1).astype(np.float64)
        self.n += k
        self.n_cand += 1.0
        self.sum_dj += k * target
        self.sum_abs_dj += k * abs(target)
        self.sum_kl += k * dec["team_kl"]
        self.sse += np.sum(err * err, axis=1)
        self.serr += np.sum(err, axis=1)
        if target < -HARM_TOL:
            self.n_harm += k
            self.acc_harm += accepted
            if dec["g1_norm"] > HARM_TOL:
                self.n_di += k
                self.acc_di += accepted
        elif target > HARM_TOL:
            self.n_ben += k
            self.rej_ben += k - accepted
        exact = np.array([dec["g1_norm"], dec["g2_norm"], dec["g2t_norm"]])
        self.sse_exact += k * (exact - target) ** 2

    def as_row(self) -> dict[str, float]:
        row: dict[str, float] = {
            "n": self.n,
            "n_cand": self.n_cand,
            "n_harm": self.n_harm,
            "n_ben": self.n_ben,
            "n_di": self.n_di,
            "sum_dj": self.sum_dj,
            "sum_abs_dj": self.sum_abs_dj,
            "sum_kl": self.sum_kl,
        }
        for j, name in enumerate(EXACT_MODELS):
            row[f"sse_exact_{name}"] = float(self.sse_exact[j])
        for e, name in enumerate(ESTIMATORS):
            row[f"sse_{name}"] = float(self.sse[e])
            row[f"serr_{name}"] = float(self.serr[e])
            row[f"acch_{name}"] = float(self.acc_harm[e])
            row[f"rejb_{name}"] = float(self.rej_ben[e])
            row[f"accd_{name}"] = float(self.acc_di[e])
        return row


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 1e-14 or np.std(b) <= 1e-14:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def run_error_budget(
    output_dir: Path,
    *,
    seed: int,
    config: BudgetSweepConfig = PRESETS["full"],
    code_version: str = "",
) -> dict[str, Any]:
    """Run the error-budget sweep for one seed and write `trials.npz` and `config.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    cell_index = 0
    for n_agents, n_states in config.sizes:
        for mode in config.transition_modes:
            for h, gamma in config.horizons:
                for tau in config.taus:
                    for cpl in config.couplings:
                        for m_idx in range(config.n_mdps_per_cell):
                            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7001, cell_index, m_idx]))
                            mdp = make_cooperative_mdp(
                                n_agents, n_states, h, gamma, tau, cpl, 0.0, rng, transition_mode=mode
                            )
                            p_old = rng.uniform(0.15, 0.85, size=(n_states, n_agents))
                            eo = evaluate_policy_exact(mdp, p_old)
                            meta = {
                                "seed": int(seed),
                                "n_agents": n_agents,
                                "n_states": n_states,
                                "transition_mode": mode,
                                "horizon": h,
                                "gamma": gamma,
                                "tau": tau,
                                "coupling": cpl,
                                "mdp_id": f"s{seed}_n{n_agents}s{n_states}_{mode}_h{h}_t{tau}_c{cpl}_m{m_idx}",
                            }
                            rows.extend(_run_one_mdp(mdp, p_old, eo, rng, config, meta))
                        cell_index += 1

    columns = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(output_dir / "trials.npz", **columns)
    meta_out = {
        "experiment": "pr42_error_budget",
        "seed": int(seed),
        "config": {k: getattr(config, k) for k in config.__dataclass_fields__},
        "estimators": list(ESTIMATORS),
        "adv_specs": [list(s) for s in ADV_SPECS],
        "same_batch_steps": list(SAME_BATCH_STEPS),
        "n_rows": len(rows),
        "runtime_s": time.perf_counter() - t_start,
        "code_version": code_version,
    }
    (output_dir / "config.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    return meta_out


def _run_one_mdp(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    eo: ExactPolicyEvaluation,
    rng: np.random.Generator,
    config: BudgetSweepConfig,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    scale = advantage_rms(mdp, eo, p_old)
    noise = rng.normal(size=(mdp.horizon, mdp.n_states))
    critics = {eps: perturbed_value_function(eo, eps * scale, noise) for _, _, eps in ADV_SPECS if eps is not None}

    # Independent candidates: noisy exact gradient, random, and destructive-interference directions
    grad_logit = exact_policy_gradient(mdp, eo, p_old) * p_old * (1.0 - p_old)
    indep: list[tuple[str, float, dict[str, float], dict[str, np.ndarray]]] = []
    di_info: dict[float, dict[str, float]] = {}
    for kl in config.kls:
        for stratum, raw_dir in (
            ("standard", grad_logit + 0.35 * np.std(grad_logit) * rng.normal(size=grad_logit.shape)),
            ("standard", rng.normal(size=grad_logit.shape)),
        ):
            p_new = match_mdp_kl(eo.d, p_old, raw_dir, kl)
            indep.append((stratum, kl, second_order_decomposition(mdp, p_old, p_new, eval_old=eo), ratio_tables(mdp, p_old, p_new)))
        found, di_info[kl] = find_destructive_candidates(mdp, eo, p_old, kl, rng, config.di_n_try, config.di_n_keep)
        for p_new, dec in found:
            indep.append(("di", kl, dec, ratio_tables(mdp, p_old, p_new)))

    acc: dict[tuple[str, str, str, float, str, int], _Accumulator] = {}
    adv_corr_exact = {name: float("nan") for name in ADV_NAMES}
    adv_corr_mc = {name: float("nan") for name in ADV_NAMES}
    for rep in range(config.n_reps):
        sa, aa = sample_old_trajectories(mdp, p_old, config.pool_size, rng)
        sb, ab = sample_old_trajectories(mdp, p_old, config.pool_size, rng)
        adv_a = advantages_by_kind(mdp, eo, critics, sa, aa)
        adv_b = advantages_by_kind(mdp, eo, critics, sb, ab)
        if rep == 0:
            for name in ADV_NAMES:
                adv_corr_exact[name] = _corr(adv_a[name], adv_a["exact"])
                adv_corr_mc[name] = _corr(adv_a[name], adv_a["mc"])

        for stratum, kl, dec, tab in indep:
            for name in ADV_NAMES:
                stats = per_trajectory_statistics(mdp, eo, tab, sa, aa, adv_a[name])
                for bsz in config.batch_sizes:
                    est, _ = batch_estimates(stats, bsz, config.max_chunks_independent)
                    acc.setdefault(("indep", stratum, "fresh", kl, name, bsz), _Accumulator()).add(est, dec)

        for bsz in config.batch_sizes:
            n_chunks = min(config.pool_size // bsz, config.max_chunks_same_batch)
            for c in range(n_chunks):
                sl = slice(c * bsz, (c + 1) * bsz)
                for name in ADV_NAMES:
                    for kl in config.kls:
                        for steps in SAME_BATCH_STEPS:
                            p_new = same_batch_candidate(mdp, eo, p_old, sa[sl], aa[sl], adv_a[name][sl], kl, steps)
                            dec = second_order_decomposition(mdp, p_old, p_new, eval_old=eo)
                            tab = ratio_tables(mdp, p_old, p_new)
                            for eval_mode, s_, a_, adv_ in (
                                ("in_sample", sa[sl], aa[sl], adv_a[name][sl]),
                                ("held_out", sb[sl], ab[sl], adv_b[name][sl]),
                            ):
                                stats = per_trajectory_statistics(mdp, eo, tab, s_, a_, adv_)
                                est, _ = batch_estimates(stats, bsz, 1)
                                key = ("same_batch", f"steps{steps}", eval_mode, kl, name, bsz)
                                acc.setdefault(key, _Accumulator()).add(est, dec)

    rows: list[dict[str, Any]] = []
    for (arm, stratum, eval_mode, kl, name, bsz), a in acc.items():
        row: dict[str, Any] = dict(meta)
        row.update({
            "arm": arm,
            "stratum": stratum,
            "eval_mode": eval_mode,
            "kl_target": kl,
            "adv_kind": name,
            "batch_size": bsz,
            "adv_corr_exact": adv_corr_exact[name],
            "adv_corr_mc": adv_corr_mc[name],
        })
        row.update(di_info[kl])
        row.update(a.as_row())
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------------


def summarize_error_budget(
    input_dir: Path,
    output_dir: Path,
    *,
    n_boot: int = 500,
    seed: int = 0,
    expected_seeds: int | None = None,
    allow_mixed_meta: bool = False,
) -> dict[str, Any]:
    """Pool per-seed rows into slice-level tables with MDP-clustered bootstrap CIs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cols, agg_meta = load_validated_seed_trials(
        input_dir, expected_seeds=expected_seeds, allow_mixed_meta=allow_mixed_meta
    )
    n_seed_dirs = int(agg_meta["n_seeds"])
    n_rows = int(cols["seed"].size)
    rng = np.random.default_rng(seed)

    reward = np.where(cols["coupling"] == 0.0, "additive", "coupled")
    size = np.char.add(np.char.add(cols["n_agents"].astype(str), "x"), cols["n_states"].astype(str))
    _, cluster = np.unique(cols["mdp_id"], return_inverse=True)
    key_cols = [size, reward, cols["horizon"], cols["kl_target"], cols["adv_kind"], cols["batch_size"],
                cols["arm"], cols["stratum"], cols["eval_mode"]]
    combo = np.zeros(n_rows, dtype=np.int64)
    for c in key_cols:
        uniq, inv = np.unique(c, return_inverse=True)
        combo = combo * int(uniq.size) + inv
    order = np.argsort(combo, kind="stable")
    bounds = np.flatnonzero(np.diff(combo[order])) + 1

    def _stack(prefix: str) -> np.ndarray:
        return np.stack([cols[f"{prefix}_{e}"] for e in ESTIMATORS], axis=1)

    sse, serr, acch, rejb, accd = (_stack(p) for p in ("sse", "serr", "acch", "rejb", "accd"))
    sse_exact = np.stack([cols[f"sse_exact_{m}"] for m in EXACT_MODELS], axis=1)
    g1_i = ESTIMATORS.index("g1")
    ci_i = ESTIMATORS.index("cov_i2")
    boot_cache: dict[int, np.ndarray] = {}
    out_rows: list[dict[str, Any]] = []

    def _pct(x: np.ndarray, q: float) -> float:
        return float(np.nanpercentile(x, q)) if np.isfinite(x).any() else float("nan")

    with warnings.catch_warnings():
        # Slices with no harmful / beneficial / destructive candidates have undefined rates (kept as NaN)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for idx in np.split(order, bounds):
            cl_u, cl_inv = np.unique(cluster[idx], return_inverse=True)
            n_cl = int(cl_u.size)

            def _by_cluster(x: np.ndarray) -> np.ndarray:
                if x.ndim == 1:
                    return np.bincount(cl_inv, weights=x, minlength=n_cl)
                return np.stack([np.bincount(cl_inv, weights=x[:, j], minlength=n_cl) for j in range(x.shape[1])], axis=1)

            n_c = _by_cluster(cols["n"][idx])
            if n_cl not in boot_cache:
                boot_cache[n_cl] = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_boot).astype(np.float64)
            w = np.vstack([np.ones((1, n_cl)), boot_cache[n_cl]])
            wn = (w @ n_c)[:, None]
            rmse_b = np.sqrt((w @ _by_cluster(sse[idx])) / wn)
            rel_b = rmse_b / rmse_b[:, [g1_i]] - 1.0
            relc_b = rmse_b / rmse_b[:, [ci_i]] - 1.0
            bias_b = (w @ _by_cluster(serr[idx])) / wn
            abs_dj_b = (w @ _by_cluster(cols["sum_abs_dj"][idx])) / wn[:, 0]
            far_b = (w @ _by_cluster(acch[idx])) / (w @ _by_cluster(cols["n_harm"][idx]))[:, None]
            frr_b = (w @ _by_cluster(rejb[idx])) / (w @ _by_cluster(cols["n_ben"][idx]))[:, None]
            fard_b = (w @ _by_cluster(accd[idx])) / (w @ _by_cluster(cols["n_di"][idx]))[:, None]
            dfard_b = fard_b - fard_b[:, [g1_i]]
            dfrr_b = frr_b - frr_b[:, [g1_i]]
            exact_b = np.sqrt((w @ _by_cluster(sse_exact[idx])) / wn)

            first = idx[0]
            row: dict[str, Any] = {
                "size": str(size[first]),
                "reward": str(reward[first]),
                "horizon": int(cols["horizon"][first]),
                "kl_target": float(cols["kl_target"][first]),
                "adv_kind": str(cols["adv_kind"][first]),
                "batch_size": int(cols["batch_size"][first]),
                "arm": str(cols["arm"][first]),
                "stratum": str(cols["stratum"][first]),
                "eval_mode": str(cols["eval_mode"][first]),
                "n_clusters": n_cl,
                "n_estimates": float(np.sum(cols["n"][idx])),
                "n_candidates": float(np.sum(cols["n_cand"][idx])),
                "n_harm": float(np.sum(cols["n_harm"][idx])),
                "n_ben": float(np.sum(cols["n_ben"][idx])),
                "n_di": float(np.sum(cols["n_di"][idx])),
                "mean_delta_j": float(np.sum(cols["sum_dj"][idx]) / np.sum(cols["n"][idx])),
                "mean_abs_delta_j": float(abs_dj_b[0]),
                "mean_team_kl": float(np.sum(cols["sum_kl"][idx]) / np.sum(cols["n"][idx])),
                "adv_corr_exact": float(np.nanmean(cols["adv_corr_exact"][idx])),
                "adv_corr_mc": float(np.nanmean(cols["adv_corr_mc"][idx])),
                "di_incidence_sign_only": float(np.sum(cols["di_n_sign_only"][idx]) / np.sum(cols["di_n_try"][idx])),
                "di_incidence_qualified": float(np.sum(cols["di_n_qualified"][idx]) / np.sum(cols["di_n_try"][idx])),
                "di_frac_exact_g2_negative": float(
                    np.sum(cols["di_n_exact_g2_negative"][idx]) / max(1.0, np.sum(cols["di_n_qualified"][idx]))
                ),
                "di_frac_exact_g2t_negative": float(
                    np.sum(cols["di_n_exact_g2t_negative"][idx]) / max(1.0, np.sum(cols["di_n_qualified"][idx]))
                ),
                "bias_g1_over_abs_dj": float(bias_b[0, g1_i] / abs_dj_b[0]),
                "bias_g1_over_abs_dj_lo": _pct(bias_b[1:, g1_i] / abs_dj_b[1:], 2.5),
                "bias_g1_over_abs_dj_hi": _pct(bias_b[1:, g1_i] / abs_dj_b[1:], 97.5),
            }
            for j, name in enumerate(EXACT_MODELS):
                row[f"exact_rmse_{name}"] = float(exact_b[0, j])
            for e, name in enumerate(ESTIMATORS):
                row[f"rmse_{name}"] = float(rmse_b[0, e])
                row[f"bias_{name}"] = float(bias_b[0, e])
                row[f"rel_{name}"] = float(rel_b[0, e])
                row[f"rel_{name}_lo"] = _pct(rel_b[1:, e], 2.5)
                row[f"rel_{name}_hi"] = _pct(rel_b[1:, e], 97.5)
                row[f"relc_{name}"] = float(relc_b[0, e])
                row[f"far_{name}"] = float(far_b[0, e])
                row[f"frr_{name}"] = float(frr_b[0, e])
                row[f"dfrr_{name}"] = float(dfrr_b[0, e])
                row[f"fard_{name}"] = float(fard_b[0, e])
                row[f"dfard_{name}"] = float(dfard_b[0, e])
                row[f"dfard_{name}_lo"] = _pct(dfard_b[1:, e], 2.5)
                row[f"dfard_{name}_hi"] = _pct(dfard_b[1:, e], 97.5)
            out_rows.append(row)

    _write_csv(output_dir / "budget_summary.csv", out_rows)
    report = render_budget_report(out_rows, n_seed_dirs=n_seed_dirs, n_rows=n_rows, n_boot=n_boot)
    (output_dir / "budget_report.md").write_text(report)
    (output_dir / "aggregate_meta.json").write_text(json.dumps({**agg_meta, "n_rows": int(n_rows), "n_boot": n_boot}, indent=2) + "\n")
    return {
        "n_seeds": n_seed_dirs,
        "n_rows": n_rows,
        "summary": out_rows,
        "agg_meta": agg_meta,
        "report_path": str(output_dir / "budget_report.md"),
    }


def _helps(r: dict[str, Any], e: str) -> bool:
    """Pre-specified RMSE criterion: at least 10% below G1 (and `cov_i2` for T2 estimators), CI excluding zero."""
    ok = np.isfinite(r[f"rel_{e}_hi"]) and r[f"rel_{e}_hi"] < 0.0 and r[f"rel_{e}"] <= -PRACTICAL_RMSE_REDUCTION
    if e in T2_ESTIMATORS:
        ok = ok and r[f"relc_{e}"] <= -PRACTICAL_RMSE_REDUCTION
    return bool(ok)


def _rel_cell(r: dict[str, Any], e: str) -> str:
    star = "*" if (r[f"rel_{e}_hi"] < 0.0 or r[f"rel_{e}_lo"] > 0.0) else ""
    return f"{100 * r[f'rel_{e}']:+.1f}%{star}"


def render_budget_report(rows: list[dict[str, Any]], *, n_seed_dirs: int, n_rows: int, n_boot: int) -> str:
    """Markdown report answering the three pre-specified questions, then the supporting tables."""
    kls = sorted({r["kl_target"] for r in rows})
    horizons = sorted({r["horizon"] for r in rows})
    kl0 = 0.03 if any(abs(k - 0.03) < 1e-12 for k in kls) else kls[0]
    h0 = 32 if 32 in horizons else horizons[len(horizons) // 2]
    sizes = sorted({r["size"] for r in rows})
    batch_sizes = sorted({r["batch_size"] for r in rows})
    primary_b = [b for b in (64, 256) if b in batch_sizes] or batch_sizes

    def _find(**kw: Any) -> dict[str, Any] | None:
        for r in rows:
            if all((abs(r[k] - v) < 1e-12 if isinstance(v, float) else r[k] == v) for k, v in kw.items()):
                return r
        return None

    lines = [
        "# Experiment F: error budget with imperfect critics and same-batch candidates",
        "",
        f"- Seeds pooled: **{n_seed_dirs}**; rows: **{n_rows}**; bootstrap: {n_boot} resamples clustered by MDP.",
        "- Every estimate is scored against the candidate's own exact `Delta J`.",
        "- Advantage kinds: `exact`, `mc`, and GAE as `gae<lambda>_e<value error in RMS-advantage units>`: "
        + ", ".join(f"`{n}`" for n, lam, _ in ADV_SPECS if lam is not None) + ".",
        "- RMSE changes are relative to G1 on the same batches; `*` marks a 95% CI that excludes zero.",
        "- The tabular policy has `S * N` parameters (12 and 80), so in-sample bias here is a lower bound for neural policies.",
        "",
        f"## 1. Critic quality (independent candidates, coupled rewards, `KL = {kl0:g}`, `H = {h0}`)",
        "",
        "Pre-specified: does shrunk I2 (`cov_i2`) reach a 10% RMSE reduction against G1 with the CI excluding zero?",
        "",
        "| Size | Advantages | corr with exact A | corr with MC A | " + " | ".join(f"B={b}: `cov_i2` | helps?" for b in primary_b)
        + " | best T2 estimator at B=" + str(primary_b[-1]) + " |",
        "|---|---|---:|---:|" + "---:|---|" * len(primary_b) + "---|",
    ]
    for size_ in sizes:
        for name in ADV_NAMES:
            cells: list[str] = []
            base = None
            for b in primary_b:
                r = _find(size=size_, reward="coupled", horizon=h0, kl_target=float(kl0), adv_kind=name, batch_size=b,
                          arm="indep", stratum="standard", eval_mode="fresh")
                if r is None:
                    cells.extend(["—", "—"])
                    continue
                base = r
                cells.extend([_rel_cell(r, "cov_i2"), "yes" if _helps(r, "cov_i2") else "no"])
            if base is None:
                continue
            best = min(T2_ESTIMATORS, key=lambda e: base[f"rel_{e}"])
            lines.append(
                f"| {size_} | `{name}` | {base['adv_corr_exact']:.2f} | {base['adv_corr_mc']:.2f} | " + " | ".join(cells)
                + f" | `{best}` {_rel_cell(base, best)} ({'helps' if _helps(base, best) else 'no'}) |"
            )

    lines.extend([
        "",
        f"## 2. Same-batch candidates (coupled rewards, `KL = {kl0:g}`, `H = {h0}`)",
        "",
        "G1 bias is `mean(G1_hat - Delta J)` as a fraction of the mean `|Delta J|` of those candidates. Held-out bias is what a "
        "fresh batch leaves behind: the exact gap `G1 - Delta J` (the terms G1 omits), plus the critic's own bias for the "
        "`_e2` / `_e8` kinds. "
        "The in-sample excess over it is the same-batch optimism. `harmful` is the share of candidates with exact `Delta J` < 0; "
        "where it is near zero this arm tests estimation error only, not accept/reject decisions.",
        "",
        "| Size | Advantages | Steps | B | harmful | G1 bias / `|Delta J|`: in-sample [95% CI] | held-out | RMSE G1 / `|Delta J|`: in-sample | held-out | "
        "`cov_i2` vs G1: in-sample | helps? | held-out | helps? |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ])
    for size_ in sizes:
        for name in ADV_NAMES:
            for steps in SAME_BATCH_STEPS:
                for b in primary_b:
                    common = dict(size=size_, reward="coupled", horizon=h0, kl_target=float(kl0), adv_kind=name, batch_size=b,
                                  arm="same_batch", stratum=f"steps{steps}")
                    r_in = _find(eval_mode="in_sample", **common)
                    r_out = _find(eval_mode="held_out", **common)
                    if r_in is None or r_out is None:
                        continue
                    m = r_in["mean_abs_delta_j"]
                    lines.append(
                        f"| {size_} | `{name}` | {steps} | {b} | {100 * r_in['n_harm'] / r_in['n_estimates']:.1f}% | "
                        f"{r_in['bias_g1_over_abs_dj']:+.2f} [{r_in['bias_g1_over_abs_dj_lo']:+.2f}, {r_in['bias_g1_over_abs_dj_hi']:+.2f}] | "
                        f"{r_out['bias_g1_over_abs_dj']:+.2f} | "
                        f"{r_in['rmse_g1'] / m:.2f} | {r_out['rmse_g1'] / m:.2f} | "
                        f"{_rel_cell(r_in, 'cov_i2')} | {'yes' if _helps(r_in, 'cov_i2') else 'no'} | "
                        f"{_rel_cell(r_out, 'cov_i2')} | {'yes' if _helps(r_out, 'cov_i2') else 'no'} |"
                    )

    lines.extend([
        "",
        f"## 3. Destructive interference (independent candidates, `KL = {kl0:g}`, `H = {h0}`)",
        "",
        "Candidates have exact G1 > 0 and exact `Delta J` < 0 with a magnitude floor. False accepts are on this stratum; "
        "false rejects are on beneficial candidates from the standard stratum at the same cell. "
        f"Pre-specified: a false-accept reduction of at least {100 * PRACTICAL_FAR_REDUCTION:.0f} points against G1. "
        "`incidence` is qualifying directions over all random directions tried in every MDP of the cell; `MDPs` is those with a "
        "qualifying candidate over those searched, and is the number of bootstrap clusters behind the interval "
        "(an interval over one or two MDPs is not a measure of precision).",
        "",
        "| Size | Rewards | Advantages | B | incidence | MDPs | estimates | exact G1+I2 < 0 | exact G1+I2+T2 < 0 | FAR G1 | FAR `cov_i2` | "
        "FAR `cov_s2_d50` | change `cov_i2` [95% CI] | 10-pt drop? | FRR G1 | FRR change `cov_i2` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ])
    for size_ in sizes:
        for reward_ in ("coupled", "additive"):
            for name in ADV_NAMES:
                for b in primary_b:
                    common = dict(size=size_, reward=reward_, horizon=h0, kl_target=float(kl0), adv_kind=name, batch_size=b,
                                  arm="indep", eval_mode="fresh")
                    r_di = _find(stratum="di", **common)
                    r_std = _find(stratum="standard", **common)
                    if r_di is None or r_std is None or r_di["n_di"] <= 0:
                        continue
                    drop = r_di["dfard_cov_i2_hi"] < 0.0 and r_di["dfard_cov_i2"] <= -PRACTICAL_FAR_REDUCTION
                    lines.append(
                        f"| {size_} | {reward_} | `{name}` | {b} | {100 * r_std['di_incidence_qualified']:.1f}% | "
                        f"{r_di['n_clusters']}/{r_std['n_clusters']} | {r_di['n_di']:.0f} | "
                        f"{100 * r_std['di_frac_exact_g2_negative']:.0f}% | {100 * r_std['di_frac_exact_g2t_negative']:.0f}% | "
                        f"{100 * r_di['fard_g1']:.1f}% | {100 * r_di['fard_cov_i2']:.1f}% | {100 * r_di['fard_cov_s2_d50']:.1f}% | "
                        f"{100 * r_di['dfard_cov_i2']:+.1f} pt [{100 * r_di['dfard_cov_i2_lo']:+.1f}, {100 * r_di['dfard_cov_i2_hi']:+.1f}] | "
                        f"{'yes' if drop else 'no'} | {100 * r_std['frr_g1']:.1f}% | {100 * r_std['dfrr_cov_i2']:+.1f} pt |"
                    )

    lines.extend([
        "",
        "## 4. All cells: `cov_i2` RMSE change versus G1 (independent candidates, coupled rewards)",
        "",
        "| Size | H | KL | Advantages | " + " | ".join(f"B={b}" for b in batch_sizes) + " |",
        "|---|---:|---:|---|" + "---:|" * len(batch_sizes),
    ])
    for size_ in sizes:
        for h in horizons:
            for kl in kls:
                for name in ADV_NAMES:
                    cells = []
                    for b in batch_sizes:
                        r = _find(size=size_, reward="coupled", horizon=h, kl_target=float(kl), adv_kind=name, batch_size=b,
                                  arm="indep", stratum="standard", eval_mode="fresh")
                        cells.append(_rel_cell(r, "cov_i2") if r is not None else "—")
                    lines.append(f"| {size_} | {h} | {kl:g} | `{name}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> None:
    p = argparse.ArgumentParser(description="Error budget with imperfect critics and same-batch candidates.")
    sub = p.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Sweep for one seed (one job-array task).")
    p_run.add_argument("--output", type=Path, required=True, help="Run directory; writes into <output>/seed_<seed>.")
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--preset", choices=sorted(PRESETS), default="full")
    p_run.add_argument("--code-version", type=str, default="")
    p_agg = sub.add_parser("aggregate", help="Pool seed_* outputs into a summary table and a report.")
    p_agg.add_argument("--input", type=Path, required=True)
    p_agg.add_argument("--output", type=Path, default=None)
    p_agg.add_argument("--bootstrap", type=int, default=500)
    p_agg.add_argument("--seed", type=int, default=0)
    p_agg.add_argument("--expected-seeds", type=int, default=None)
    p_agg.add_argument("--allow-mixed-meta", action="store_true")
    args = p.parse_args()
    if args.command == "run":
        out = args.output / f"seed_{args.seed}"
        meta = run_error_budget(out, seed=args.seed, config=PRESETS[args.preset], code_version=args.code_version)
        print(f"Wrote {meta['n_rows']} rows to {out} in {meta['runtime_s']:.1f}s")
    else:
        out = args.output if args.output is not None else args.input / "analysis"
        res = summarize_error_budget(
            args.input,
            out,
            n_boot=args.bootstrap,
            seed=args.seed,
            expected_seeds=args.expected_seeds,
            allow_mixed_meta=args.allow_mixed_meta,
        )
        print(f"Pooled {res['n_seeds']} seeds ({res['n_rows']} rows) into {res['report_path']}")


if __name__ == "__main__":
    main()
