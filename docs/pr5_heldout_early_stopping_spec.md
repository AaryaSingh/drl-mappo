# PR #5 Experimental Specification: Held-Out Surrogate Validation & Epoch Early Stopping for MAPPO

- **Status:** Scoped / Pre-registered Design (Pending PR #4.2 Cluster Aggregation & Approval)
- **Motivation:** PR #4.1 and PR #4.2 established that same-batch PPO optimization (`e=0..3`) induces severe in-sample surrogate optimism (`~4×`–`72×` over Stream B held-out `ho_gae` / `ho_mc` on SMAX `2s3z` and MPE), whereas scoring candidates on independent held-out rollouts reduces confident false-acceptance of harmful updates from `100.0%` to `25.0%` (`SMAX 2s3z`) and `43.5%` (`MPE`). Meanwhile, higher-order importance-ratio corrections (`I2`, `Cov-PP`, `T2`) fail to improve out-of-sample return prediction over `KL + G1` at realistic batch sizes.

---

## 1. Research Question & Stopping Signal

For actor update epoch $k \in \{0, \dots, K-1\}$ on frozen old policy $\theta_{\text{old}}$, let $\hat{G}_{1,\text{train}}(\theta_k)$ denote the first-order surrogate on the training rollout batch and $\hat{G}_{1,\text{holdout}}(\theta_k)$ denote the first-order surrogate on an independent held-out rollout (or held-out environment fold) collected under $\theta_{\text{old}}$. Define the **train–holdout optimism discrepancy**:
$$\mathcal{D}_k = \hat{G}_{1,\text{train}}(\theta_k) - \hat{G}_{1,\text{holdout}}(\theta_k).$$

**Core Hypothesis:** Stopping (or rolling back) actor epochs when held-out first-order generalization degrades ($\hat{G}_{1,\text{holdout}}(\theta_k)$ peaks or $\mathcal{D}_k$ exceeds a calibrated threshold) prevents late-epoch overfitting without sacrificing sample efficiency when compared at **strictly matched total environment interactions**.

---

## 2. Controlled Experimental Arms (Strict Sample-Budget Parity)

Every arm is evaluated at **identical total environment steps** $T_{\text{total}}$ (including any extra rollouts used for held-out validation):

1. **`standard_mappo`**: Standard multi-epoch MAPPO (`UPDATE_EPOCHS` $\in \{4, 8\}$, `CLIP_EPS` $\in \{0.2, 0.3\}$).
2. **`fewer_epochs`**: Fixed reduced-epoch baselines (`UPDATE_EPOCHS` $\in \{1, 2\}$) with identical $T_{\text{total}}$.
3. **`kl_early_stop`**: Standard KL-threshold epoch early stopping (stop epoch loop when $\widehat{\mathrm{KL}}(\theta_{\text{old}} \| \theta_k) > \delta_{\mathrm{KL}}$).
4. **`heldout_g1_early_stop`**:
   - **Variant A (Split-Batch, Zero Extra Env Steps):** Partition the $E$ training rollout environments into `train_envs` and `val_envs` (or alternate validation), charging zero extra environment steps.
   - **Variant B (Dedicated Held-Out Rollout, Budget-Deducted):** Collect a small Stream B held-out rollout of $E_{\text{ho}}$ environments per update and deduct $E_{\text{ho}} \cdot T_{\text{rollout}}$ steps from `TOTAL_TIMESTEPS` so total simulator interactions match `standard_mappo`.
   - **Stopping / Rollback Rule:** Track $\hat{G}_{1,\text{holdout}}(\theta_k)$ across epochs $k$; stop and revert to $\arg\max_{j \le k} \hat{G}_{1,\text{holdout}}(\theta_j)$ if $\hat{G}_{1,\text{holdout}}(\theta_k)$ declines relative to $\theta_{k-1}$ or $\mathcal{D}_k$ exceeds tolerance.
5. **`heldout_interaction_early_stop` (Ablation):** Identical budget and rule using held-out $\hat{G}_{\text{cov\_pp}}$ instead of $\hat{G}_1$, testing whether second-order shrinkage adds any value even inside an early-stopping loop.

---

## 3. Benchmarks, Metrics & Go/No-Go Gate

- **Environments & Regimes:**
  - `HeuristicEnemySMAX` (`2s3z`, `5`–`10` seeds, `TOTAL_TIMESTEPS = 524,288`).
  - `MPE_simple_spread_v3` (nominal `epochs=4, lr=0.002` and stress `epochs=8, lr=0.006`, `10` seeds each).
  - `MPE_simple_reference_v3` (`10` seeds).
- **Evaluation Metrics:**
  - Final evaluation return & win rate (`eval_envs = 256`, `require_complete_episodes = True`) at equal $T_{\text{total}}$.
  - Area under the learning curve (AUC) vs. cumulative environment steps.
  - Seed-grouped paired difference vs. `standard_mappo`, `fewer_epochs`, and `kl_early_stop` with 95% bootstrap CIs.
- **Pre-Registered Go/No-Go Gate:**
  - Advance only if `heldout_g1_early_stop` significantly improves final return/win rate or AUC (95% CI excluding zero) over **both** `standard_mappo` and `kl_early_stop` / `fewer_epochs` at equal total environment steps, without collapsing sample efficiency.
