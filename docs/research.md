# Research protocol: simultaneous-update interaction diagnostics

For fixed pre-action information x and old factorized policy, define u_i = pi_new(a_i|x_i)/pi_old(a_i|x_i)-1. The unclipped joint surrogate gain is E_old[A (prod_i(1+u_i)-1)]. Its additive approximation retains E[A sum_i u_i]; the second-order term is E[A sum_{i<j} u_i u_j]. Prefix sums compute the latter in O(N) per aligned transition. This is not an expansion of the clipped PPO objective and is not a return-improvement guarantee for multi-step problems.

Conditionally, E[u_i|x]=0 and subset products are orthogonal under independent action sampling and common support. With c_i=E[u_i^2|x], the omitted-ratio squared norm is prod_i(1+c_i)-1-sum_i c_i. If A_int is the residual of projection onto additive action functions, the conditional first-order error is bounded by ||A_int||_2 times the square root of that quantity. The second-order omitted norm additionally subtracts sum_{i<j} c_i c_j. These are oracle bounds, not guarantees for noisy empirical advantages.

## Phase 0 design

- Binary actions; spin-polynomial rewards with up to three-way interactions. Each order's coefficients have sqrt(number of terms) normalization. This controls a uniform-policy reward scale but not every conditional variance.
- Old policies are interior Bernoullis. Candidate directions are random or aligned to the exact old logit gradient. Bisection matches forward team KL. A fresh game and old policy are drawn per trial; independent Monte Carlo batches reuse that trial's candidate.
- Use exact expected-return centering so this experiment isolates finite-sample ratio-estimation effects from critic bias. The oracle coefficient expansion is cross-checked against expected reward differences.
- Compare G1, G2, full joint IS, oracle G1 and oracle G2. Report RMSE, bias, MAE, false acceptance and false rejection conditional on the true gain sign. Empty classes yield blank CSV rates, not zero.
- Treat candidate as the unit of resampling, not the repeated MC batch. Before making claims, run candidate-cluster bootstrap intervals and compare paired errors. Sweep sample sizes and report acceptance coverage; do not cherry-pick coupling/KL cells. A KL-only gate at fixed KL cannot distinguish candidates within a cell, but in real training compare against KL plus first-order acceptance as well as KL alone.
- G2 is exactly correct in expectation for pairwise games; finite-sample G2 can be worse than G1. Three-way terms intentionally invalidate exact second-order truncation. This is a mechanism diagnostic, not evidence that PPO commonly fails.
- Next-stage real training: frozen old actor and critic targets, aligned joint transitions, unnormalized shared advantage for diagnostic, held-out trajectories for acceptance, paired checkpoint evaluation with independent seeds. Compare G1-only + KL versus G2 + KL under identical acceptance/retry/compute budgets. State visitation shift, recurrent conditioning, clipping, approximation error and selection bias must be addressed explicitly.

## Decision gate

Advance only if sampled second-order terms show practically meaningful predictive utility beyond first-order and KL diagnostics at realistic sample sizes. No flow policies, spectral parameterization or critic redesign in this phase. Novelty relative to coordinated PPO, sequential HAPPO, joint-constraint trust regions and existing higher-order interaction research remains to be verified before manuscript claims.
