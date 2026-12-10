# PR #3 Protocol: Adaptive Shrinkage, Covariance Control Variates, and Scaling

## 1. Surrogate Decomposition & Shrinkage Objective

For a cooperative policy factorized conditionally on joint context $x$, $\pi(a \mid x) = \prod_{i=1}^N \pi_i(a_i \mid h_i)$, define $r_i = \pi^{\text{new}}_i(a_i \mid h_i)/\pi^{\text{old}}_i(a_i \mid h_i)$ and $u_i = r_i - 1$. Under shared team advantage $A$:

- $G_1 = \mathbb{E}_{\text{old}}[A U_1]$, where $U_1 = \sum_i u_i$
- $I_2 = \mathbb{E}_{\text{old}}[A U_2]$, where $U_2 = \sum_{i < j} u_i u_j$
- $G_* = \mathbb{E}_{\text{old}}[A U_{\text{joint}}] = G_1 + I_2 + R_3$, where $U_{\text{joint}} = \prod_i (1 + u_i) - 1$

For batch estimators $\hat{G}_1 = G_1 + \epsilon_1$ and $\hat{I}_2 = I_2 + \epsilon_2$ with $\sigma_1^2 = \mathrm{Var}(\epsilon_1)$, $\sigma_2^2 = \mathrm{Var}(\epsilon_2)$, $\sigma_{12} = \mathrm{Cov}(\epsilon_1, \epsilon_2)$, shrinkage $\hat{G}_\lambda = \hat{G}_1 + \lambda \hat{I}_2$ ($\lambda \in [0, 1]$) has constrained MSE-optimal oracle coefficient:

$$\lambda_{\text{oracle}} = \operatorname{clip}\!\left(\frac{I_2 (I_2 + R_3) - \sigma_{12}}{I_2^2 + \sigma_2^2},\, 0,\, 1\right)$$

**Distinction across coefficients:**
1. Exact population oracle coefficients (unavailable in deployment).
2. Independent high-budget approximate oracle references (`lam_oracle_approx`).
3. Training-set-fitted global/stratum coefficients (`fit_global`, `fit_stratum`).
4. Practical inference-time adaptive coefficients (`pp`, `cov_pp`, `cf_half`, `cf_full`, `eb_tuned`, `adaptive_learned`) relying strictly on inference rollouts.
5. Post-hoc test-optimal references (`test_posthoc_global`, diagnostic reference only).

## 2. Functional ANOVA Decomposition & Remainder Bound

Under $\pi^{\text{old}}$ conditioned on $x$, expand $A(a) = \sum_V A_V(a_V)$ with $\mathbb{E}[A_V \mid a_{V \setminus \{m\}}] = 0$ for all $m \in V$ (orthogonal components). With Bernoulli per-agent chi-squared divergences $c_i = \mathbb{E}_{\text{old}}[u_i^2] = (q_i - p_i)^2 / (p_i (1 - p_i))$ and $S = \sum_i c_i$:

$$\mathbb{E}[U_2^2] = \sum_{i < j} c_i c_j, \qquad \mathbb{E}[U_{\ge 3}^2] = \prod_i (1 + c_i) - 1 - S - \sum_{i < j} c_i c_j \le e^S - 1 - S - \frac{S^2}{2}$$

Computed cancellation-free in $O(N)$ (`src/ia_mappo/moments.py`), yielding $|R_3| \le \|A_{\ge 3}\|_2 \sqrt{\mathbb{E}[U_{\ge 3}^2]}$.

## 3. Exact Additive Covariance Proposition

In exactly additive Bernoulli games $A = \sum_i w_i (a_i - p_i)$ (where $w_i = 2 c_i / \sigma_R$ under spin coefficients $c_i$ and reward normalization $\sigma_R$), $I_2 = R_3 = 0$, yet paired per-transition covariance need not vanish:

$$\mathrm{Cov}(A U_1, A U_2) = \sum_{i \neq j} \frac{\Delta_i^2}{p_i (1 - p_i)} \left(w_j^2 \Delta_j (1 - 2 p_j) + 2 w_i (1 - 2 p_i) w_j \Delta_j\right), \quad \Delta_i = q_i - p_i.$$

Under strictly improving updates ($w_i \Delta_i > 0$): uniform policies yield 0 covariance; reward-aligned skewed policies yield negative covariance (enabling variance reduction via positive $\lambda$); reward-opposed skewed policies yield positive covariance.

## 4. Two-Fold Cross-Fitting & Polynomial-Time Reward Normalization

- `src/ia_mappo/crossfit.py` compares `same_batch` ($B_{\text{fold}} = B_{\text{target}} = B$), `cf_half` ($B_{\text{fold}} = B_{\text{src}}, B_{\text{target}} = B_{\text{eval}}$), and `cf_full` ($B_{\text{fold}} = B_{\text{src}}, B_{\text{target}} = B_A + B_B$), combined with exact sample-count weights $B_A / (B_A + B_B)$ and $B_B / (B_A + B_B)$.
- `src/ia_mappo/normalization.py` expands bounded-order multilinear spin games into centered variables $z_i = s_i - (2p_i - 1)$ in polynomial time, normalizing $R / \sqrt{\mathrm{Var}_{\text{old}}(R)}$ so $\mathrm{Var}_{\text{old}}(A) = 1$ at team sizes up to $N = 64$.

## 5. Evaluation Hygiene & Reproducibility

- Disjoint `train / val / test` splits grouped by `group_id` (shared base games/policies across normalization or KL scalings) using dedicated `SeedSequence` streams and nested sample prefixes.
- Uncertainty-penalized acceptance (`pred - c * se > 0`, $c \in \{0, 0.5, 1.0, 1.96\}$) and matched-coverage thresholds fit strictly on `val` and evaluated once on untouched `test`.
- Non-prescriptive boundaries: no MAPPO actor/critic/clipping/GAE edits; passive real-environment instrumentation belongs to PR #4.
