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
    compute_recurrent_conditioning_audit,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    episode_segment_crossfit_folds,
    episode_segment_pseudo_values,
    unflatten_actor_axis,
)
from .eval import (
    derive_stream_seeds,
    evaluate_candidate_against_cached_old,
    evaluate_checkpoint_pair,
    make_crn_evaluator,
    make_heldout_old_rollout_fn,
    split_eval_keys,
    summarize_paired_returns,
)
from .runner import run_passive_mappo_experiment
from .wrappers import CooperativeMatrixEnv, WorldStateWrapper

_TRANSFER_EXPORTS = (
    "MATCHED_KL_TARGETS",
    "interpolate_actor_params",
    "make_continuation_mc_evaluator",
    "run_mpe_transfer_diagnostics",
    "solve_matched_kl_alpha",
)


def __getattr__(name: str):
    if name in _TRANSFER_EXPORTS:
        from . import transfer_diagnostics

        return getattr(transfer_diagnostics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ActorRNN",
    "CooperativeMatrixEnv",
    "CriticRNN",
    "MATCHED_KL_TARGETS",
    "ScannedRNN",
    "Transition",
    "UPSTREAM_JAXMARL_COMMIT",
    "UPSTREAM_JAXMARL_LICENSE",
    "UPSTREAM_JAXMARL_REPO",
    "WorldStateWrapper",
    "batchify",
    "categorical_kl_and_chi2",
    "compute_candidate_passive_diagnostics",
    "compute_recurrent_conditioning_audit",
    "compute_shared_team_gae",
    "compute_shared_team_mc_advantages",
    "default_mpe_config",
    "derive_stream_seeds",
    "episode_segment_crossfit_folds",
    "episode_segment_pseudo_values",
    "evaluate_candidate_against_cached_old",
    "evaluate_checkpoint_pair",
    "interpolate_actor_params",
    "make_continuation_mc_evaluator",
    "make_crn_evaluator",
    "make_heldout_old_rollout_fn",
    "prepare_mappo_env",
    "run_mappo_instrumented",
    "run_mpe_transfer_diagnostics",
    "run_passive_mappo_experiment",
    "run_upstream_scan_baseline",
    "solve_matched_kl_alpha",
    "split_eval_keys",
    "summarize_paired_returns",
    "unbatchify",
    "unflatten_actor_axis",
]
