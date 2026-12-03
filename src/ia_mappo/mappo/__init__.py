"""Passive interaction diagnostics for faithful JaxMARL MAPPO baselines (PR #4)."""
from __future__ import annotations

from .baseline import (
    UPSTREAM_JAXMARL_COMMIT,
    UPSTREAM_JAXMARL_LICENSE,
    UPSTREAM_JAXMARL_REPO,
    ActorRNN,
    CriticRNN,
    ScannedRNN,
    Transition,
    batchify,
    default_mpe_config,
    prepare_mappo_env,
    run_mappo_instrumented,
    run_upstream_scan_baseline,
    unbatchify,
)
from .diagnostics import (
    categorical_kl_and_chi2,
    compute_candidate_passive_diagnostics,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    episode_segment_pseudo_values,
    unflatten_actor_axis,
)
from .eval import (
    evaluate_candidate_against_cached_old,
    evaluate_checkpoint_pair,
    make_crn_evaluator,
    make_heldout_old_rollout_fn,
    split_eval_keys,
    summarize_paired_returns,
)
from .runner import run_passive_mappo_experiment
from .wrappers import CooperativeMatrixEnv, WorldStateWrapper

__all__ = [
    "ActorRNN",
    "CooperativeMatrixEnv",
    "CriticRNN",
    "ScannedRNN",
    "Transition",
    "UPSTREAM_JAXMARL_COMMIT",
    "UPSTREAM_JAXMARL_LICENSE",
    "UPSTREAM_JAXMARL_REPO",
    "WorldStateWrapper",
    "batchify",
    "categorical_kl_and_chi2",
    "compute_candidate_passive_diagnostics",
    "compute_shared_team_gae",
    "compute_shared_team_mc_advantages",
    "default_mpe_config",
    "episode_segment_pseudo_values",
    "evaluate_candidate_against_cached_old",
    "evaluate_checkpoint_pair",
    "make_crn_evaluator",
    "make_heldout_old_rollout_fn",
    "prepare_mappo_env",
    "run_mappo_instrumented",
    "run_passive_mappo_experiment",
    "run_upstream_scan_baseline",
    "split_eval_keys",
    "summarize_paired_returns",
    "unbatchify",
    "unflatten_actor_axis",
]
