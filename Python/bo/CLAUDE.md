# CLAUDE.md: Bayesian optimization (`bo/`, `bo_experiments/`)

This file covers the multi-fidelity Bayesian optimization (BO) project built on `MF_RFF_bayes`. The model itself, the environment and the active-learning (AL) project are described in `Python/CLAUDE.md`. BO and AL are separate projects that share `model/`; `bo/` reuses one helper from `al/active_learning.py` (`candidate_set`, in `space.py`) and nothing else.

**Scope (Dec 2026): augmented EI only.** The multi-fidelity knowledge gradient (MFKG, its BoTorch counterpart GP MFKG) and the α₁ = 1 / α₂ = 1 ablation of MF-LogEI were removed from the code. Studies run before that (`plots/*/bo*/reps/*.pkl` with MFKG, GP MFKG or "MF-LogEI a1=1 / a2=1" methods) are kept on disk, but they cannot be resumed (the settings signature changed) or re-summarized (their methods have no plot style) with the current code.

**Status (Nov 2026).** Phases 1–3 of the plan are done:
- phase 1: model API;
- phase 2: acquisition functions and the output transform;
- phase 3: search space, acquisition optimizer, and the BO loop with ask/tell and save/load;
- each with its checks.

Phase 4, the synthetic study, is closed for testing the model (Dec 2026). Its code and checks stay in place:
- the benchmarks in `harness/test_functions.py`;
- `harness/bo_baselines.py`, `harness/bo_experiment.py`;
- the drivers `bo_experiments/bo_noisy_<fn>.py`.

Phase 5, HPO, continues first with replay on public learning curves (LCBench, stage P), then with live training of real models (LLMs, CNNs, GNNs), which is postponed until stage P's gate: see **Testing roadmap** below. It replaces the earlier phase 6 list (`refit_posterior`, parallel evaluations, prefix mode, freeze–thaw costs), which is folded into stage C where still needed.

## Testing roadmap (Dec 2026)

**Goal:** MF-RFF as the surrogate in multi-fidelity BO for HPO of real models (LLMs, CNNs, GNNs), tested on live training. No more synthetic or PD1 studies. **First, stage P tests the model on public learning curves (LCBench). Live training (stages A–D) is postponed until stage P's gate.**

**Why, from the studies so far:**
- Before P4, no setting had shown a significant multi-fidelity gain over single-fidelity BO at equal cost (P4 found one on LCBench's informative datasets but did not pass its gate, and neither did P5's α₁² rule (20/35, one-sided p 0.068); see **P4 result** and **P5 result**). **P6, the held-out confirmation on TaskSet, passed:** rff_ad2 beat gp_ei on 92/100 tasks (p < 1e-4), and the two-level model beat the same model with one level on 88/100 (see **P6 result**). Perdikaris is promising (nl MF-LogEI median regret 0.0021 vs 0.0185 for L=1 LogEI, but p = 0.26 over 20 replicates); on Branin every MF method is slightly worse than L=1; Hartmann-6 has one replicate. So a single-fidelity arm stays in every comparison: it is the control for the project's central claim.
- PD1 could not separate any method, random search included: f* is an isolated spike of the XGBoost surrogates (none of 65,536 Sobol points within 0.01 of it), and random search's simulated best-of-30 regret matches every method's.
- At 10% of the epochs, PD1's low fidelity ranks the good configurations poorly (Spearman 0.10–0.31 on the target's best 10%, all four tasks); at ~33% it reaches 0.60–0.67 on lm1b and wmt, while imagenet stays near 0 up to 50%. The surrogates are fit to real learning curves, so fidelities for live training are chosen by measurement (B1).
- cifar100's surrogate returns identical values for every epoch from 1 to 66.
- For every MF-RFF variant on PD1, the global recommendation (argmin of μ_T over the cube) was worse than the in-sample one: report in-sample recommendations.
- Live training is expensive. Stage A's estimate is about 900 full trainings per task, so about 190–230 GPU-hours for the three tasks. Replaying real learning curves that are already public answers the first question, whether MF-RFF beats single-fidelity BO on real HPO curves, at CPU cost.

**MF-LogEI** here means the current `mf_logei` criterion (log augmented EI with α₁ and α₂).

**Order:** stage P (P1, P2 and P3 → P4 → gate, not passed → P5 → its gate, not passed → P6, held-out confirmation on TaskSet → its gate, **passed** 7 Dec 2026) → postponed live training: stage A → stage B data collection and B1 → B2 and B3, then the gate → C2 → stage D. C1 is done in P3. (Roadmap stages are letters, so they do not clash with `bo_test.py`'s numbered phases.)

**Stage P: replay on public learning curves (LCBench), the current stage**
- **Data.** LCBench (Zimmer, Lindauer and Hutter, 2021) covers 35 OpenML tabular datasets. On each, 2000 random MLP configurations (Auto-PyTorch) were each trained once for 50 epochs. Every epoch has validation and test metrics plus run time.
  - 7 numeric hyperparameters: learning rate, momentum, weight decay and dropout are floats; batch size, number of layers and maximum units are integers. All fit `SearchSpace`.
  - Each configuration has one seed, so seed noise cannot be measured.
  - Download the lightweight JSON (`data_2k_lw`, on figshare) once and keep the raw file outside the repo. Store one compact array per dataset under `Python/Data/lcbench/`.
- **Objective:** minimize the validation error at epoch 50, using the shared log transform. Report the test error of the in-sample recommendation. Regret is measured against the best configuration in the pool.
- **Fidelity:** epoch prefixes, in `run_bo_loop`'s 'prefix' mode. An evaluation at level l records levels 0..l at the cost of level l. Cost is counted in epochs; measured run time is a secondary analysis. This departs from "single mode first" under Settled choices, which are revisited after stage P.
- **P1, data and fidelity choice (no model).** For each dataset, compute the rank correlation of the validation metric at epoch e with epoch 50, among the best configurations. From the median over datasets, pick L (2 or 3) and the low-fidelity epochs, the same for every dataset. Datasets where no prefix ranks well stay in the study and are reported, because they are where MF should not help. Fix the dataset list before any BO run.
  - **Result (Dec 2026), median over the 35 datasets:**

    | Epoch e | Cost vs full run | Spearman, all configurations | Spearman, best 10% | Overlap of the best 10% |
    |---|---|---|---|---|
    | 5 | 0.10 | 0.87 | 0.35 | 57% |
    | 17 | 0.33 | 0.96 | 0.72 | 81% |

    Datasets vary widely. At e = 5 the best-10% Spearman is ≤ 0.15 on 13 datasets and ≥ 0.5 on 16. No final error is zero, so the log transform needs no floor.
  - **Decided:**
    - **Levels:** L = 2 with epochs {5, 51} is the primary setup; L = 3 with {5, 17, 51} is a variant. P2 decides which one P4 uses.
    - **Datasets:** all 35. They are split in advance by the best-10% Spearman at e = 5: the *informative* group (≥ 0.3, 18 datasets) and the *uninformative* group (17; segment, vehicle and Amazon_employee_access sit just below, at 0.28–0.29). Results are reported for both groups. The groups are stored in `Data/lcbench/fidelity.json`.
- **P2, surrogate test:** as B2, on LCBench. Compare MF-RFF (non-linear and linear links), `SingleTaskMultiFidelityGP` and a target-only `SingleTaskGP`. Fit them on many random subsets and measure accuracy and calibration at epoch 50 on held-out configurations, especially the best ones. This picks the MF-RFF link for P4.
  - **Setup:** 35 datasets × 2 sizes × 10 repeats = 700 subsets. Each subset is BO-shaped and every model in it has equal cost: small is 8 full curves + 32 at e = 5 (target-only: 11 full), large is 16 + 64 (target-only: 22). Paired Wilcoxon tests run across datasets.
  - **Result (Dec 2026), L = 2, small/large, default MF-RFF settings (Gaussian kernel, generic bandwidth box):**
    - MF GP: CRPS 0.109/0.092, 90% coverage 0.86/0.86.
    - MF-RFF (non-linear link): CRPS 0.131/0.106, coverage 0.72/0.78.
    - Target-only MF-RFF: coverage 0.62/0.65, NLL 9.6/3.3. On CRPS it beats the target-only GP on 0/35 datasets (small) and 1/35 (large).
    - The low fidelity helps both families. L = 3 ≈ L = 2. On CRPS the linear and non-linear links tie; linear has the better regret.
  - **Diagnosis:** MF-RFF is overconfident. At small N, maximum-likelihood tuning switches inputs off (bandwidth at the lower bound).
  - **Settings study (option 1: settings only, no model code changes), `--variant` in `lcbench_surrogate.py`:**
    - A nugget floor, Matérn 5/2, m_min = 300 and 10 restarts give small CRPS gains and do not fix calibration; 10 restarts make calibration worse.
    - A narrow upper bandwidth bound makes calibration worse.
    - `gp_box` fixes calibration. It restricts log10 η to (−0.34, 1.43), the 90% range of BoTorch's Gamma(3, 6) length-scale prior.
      - Coverage: target-only 0.79/0.81, non-linear 0.84/0.86, linear 0.81/0.83.
      - Target-only ties the target-only GP on CRPS (small: 17/35, p = 0.69).
      - The L = 2 linear model ties the MF GP on regret at small sizes (19/35).
      - 42–58% of the bandwidths sit at a box edge.
    - The MF models still lose to the MF GP on CRPS (1–3/35).
    - These settings lead to the length-scale hyperprior (`bandwidth_prior`, `docs/hyperprior_design.pdf`): the same information as `gp_box`, as a soft penalty instead of hard bounds.
  - **Hyperprior result (Dec 2026): Gamma(3, 6) fails the design doc's acceptance test.**
    - Variants: `prior_gamma`, and `prior_gamma_matern52` with Matérn 5/2.
    - What passes: coverage rises to 0.85–0.88, about the MF GP's 0.86, and no bandwidth sits at a box edge.
    - What fails: CRPS and rmse_top are significantly worse than `gp_box` (and than `gp_box_matern52`) for all three models at both sizes, p < 0.02. The non-linear link is hit hardest: CRPS +0.02 and rmse_top +0.04–0.07.
    - Cause: at these N the likelihood is nearly flat, so the prior's mode at ℓ = 1/3 decides.
      - Median level-0 ℓ for the target-only model: 0.36–0.38 with the prior, 1.05 (the box edge) under `gp_box`, and 2.35 with no constraint.
      - Moving one input from ℓ = 1/3 to ℓ ≈ 1 costs only about 2 nats, but across 7 inputs it adds up to about 14 nats.
      - The forced short length-scales widen the bands but make the mean noisier.
    - Matérn 5/2 does not change the picture.
    - η_f stays at a bound in 7–13% of fits, so leaving it unpenalized is not a problem.
    - `bandwidth_prior` stays off by default.
  - **LogNormal result (Dec 2026): BoTorch's `SingleTaskGP` prior (`bandwidth_prior='lognormal'`, mode ℓ = 0.54 at d = 7, at most 2.1 nats per input across the box) fails on coverage.**
    - Variants: `prior_lognormal`, and `prior_lognormal_matern52` with Matérn 5/2.
    - The non-linear L = 2 model has the best mean of any MF-RFF variant:
      - CRPS 0.115/0.098 and rmse_top 0.208/0.173 (small/large);
      - it beats `gp_box_matern52` on CRPS on 30/25 of 35 datasets;
      - it still loses to the MF GP on CRPS (3 and 7 of 35).
    - Coverage is 0.04–0.10 below `gp_box`: 0.81/0.80 non-linear, 0.77/0.77 linear, 0.73/0.71 target-only.
    - No input is switched off; the median ℓ is 0.9–1.0. So switched-off inputs are not the whole cause of the overconfidence.
    - Across the settings there is a single trade-off: shorter ℓ (Gamma) gives good coverage and a poor mean; longer ℓ (LogNormal) gives a good mean and poor coverage.
    - Untested hypothesis: too few random features at small N to express uncertainty. Next check: `prior_lognormal` with `m_min=300`.
    - Matérn 5/2 changes little: coverage +0.01–0.04, slightly worse mean.
  - **More features, `m_min=300` (Dec 2026).**
    - Under ML (`m300`) the extra features do not fix calibration.
    - With a prior they improve every metric.
    - **`prior_gamma_m300` (Gamma(3, 6) + `m_min=300`) is the first setting to pass the design doc's criteria, for the linear L = 2 model.**
      - Values are small/large designs; "wins" counts datasets out of 35 where the linear model is better.
      - Against `prior_gamma`: CRPS better on 35/35 datasets at both sizes; coverage +0.02.
      - CRPS 0.107/0.099, coverage 0.88/0.88 (MF GP 0.86), rmse_top 0.193/0.168.
      - Against `gp_box`: coverage +0.07/+0.06; CRPS tie at small sizes (p = 0.08) and better at large (27/35, p < 0.001); no input at a bound.
      - Regret ties the MF GP: 0.032/0.028 against 0.034/0.026 (18/35 p = 0.72, 15/35 p = 0.39).
      - On CRPS the MF GP still wins the paired test (linear wins on 5/35 and 4/35 datasets).
      - Fit time is 0.9/1.5 s, about the same as the MF GP.
    - Target-only with `prior_gamma_m300`: coverage 0.90/0.89; it ties the target-only GP on CRPS (13/35, 14/35).
    - The non-linear link keeps a poor mean under the Gamma prior even with 300 features: CRPS 0.129/0.116, behind `gp_box` on 2–3/35 datasets. Its best setting is `prior_lognormal_matern52_m300`: CRPS 0.119/0.097, coverage 0.84/0.82, at about 18 s per fit.
    - This supports the explanation that short Gamma length-scales need more random features. It held for the linear link, not the non-linear one.
    - `prior_gamma_matern52_m300` (the MF GP's own prior and kernel) is worse than the Gaussian kernel for the linear model:
      - CRPS is worse on 24/35 and 30/35 datasets, rmse_top on 28/35 and 23/35;
      - regret against the MF GP becomes a loss at large sizes (12/35, p = 0.012);
      - coverage rises by only +0.005.
      - Matching the GP's kernel does not close the gap. The Gaussian kernel stays.
  - **Split by dataset group (best setting per link).**
    - No group favors the non-linear link.
    - The linear model with Gamma + m300 ties the MF GP on regret in both groups: informative 12/18 and 10/18, uninformative 6/17 and 5/17, none significant.
    - The non-linear model with LogNormal + Matérn + m300 loses on regret to both the linear model (15/18 informative) and the MF GP.
    - MF models beat target-only on CRPS in both groups. In regret at large sizes, the low fidelity pays off only in the informative group.
  - **Where the remaining CRPS gap comes from (linear, Gamma + m300, against the MF GP):**
    - Over all held-out configurations the mean is worse: rmse_all on 33/35 and 34/35 datasets, rho_all on 30/35 and 31/35.
    - On the best 10% it ties: rmse_top and rho_top not significant, regret tied.
    - The gap is in the global mean, not the spread, and coverage is already 0.88.
    - So a prior on λ, or leave-one-out tuning of λ, would not close it. Both are deferred, not used in replay. Revisit them if P4 shows overconfident BO behavior, or in live training, where seed noise is real and measurable.
  - **Decided for P4 (Dec 2026, approved):**
    - the linear L = 2 link as the single primary MF-RFF arm;
    - `bandwidth_prior='gamma'` and `m_min=300` in `BAYES_BO`, Gaussian kernel;
    - the non-linear arm dropped from the main run; possible later on the cluster with LogNormal + Matérn + m300.
- **P3, replay code (former C1). Code and pilot done (Dec 2026):**
  - **Pool mode** (`bo/loop.py`): `bo_select(..., candidates, cand_mask)` scores every allowed (candidate, level) pair exactly and returns the candidate's `index`. `candidate_mask(seen, mode)` gives the pairs worth evaluating: in prefix mode, levels above every observed one. `BayesOptMF(..., candidates=)` tracks `cand_seen`, and `tell(..., index=i)` records candidate i.
  - **Gradient-free moments** for pool scoring. `model.trajectory_moments` (approved model change) and `grad=False` in `ei_target`, `mf_ei` and `_log_aei_factors` give identical values. 2000 candidates take 0.24 s instead of 80 s.
  - **Replay harness** (`harness/replay.py`):
    - `Curves` stores the val and test curves and the level epochs.
    - An evaluation at level l records the new levels 0..l and is charged c_l once. A promotion restarts the run and is charged c_l in full, the same for every arm; no continuation from checkpoints.
    - No pair is evaluated twice. Regret is the final validation error of the recommendation minus the pool's best, and the test error is kept too.
    - Arms: `run_rff` (MF-RFF via `BayesOptMF` pool mode, MF-LogEI), `run_rff_mfkg` (MF-RFF with the pool MFKG), `run_gp` ('logei': SingleTaskGP + qLogNEI as `bo_gp.py`; 'mfkg': SingleTaskMultiFidelityGP with the pool MFKG; `bo_gp.py` itself unchanged), `random_search`, `hyperband`, `bohb` and `dehb` with any rung list. Model arms recommend in-sample; the others the best observed target value.
  - **First pilot (Dec 2026, `Data/lcbench/bo/pilot_v1/`, adult and credit-g, one replicate): GP MF-LogEI collapsed.** `gp_mf` (BoTorch's MF GP with the augmented EI) spent the whole budget after the initial design at epoch 5 (192 of 192 evaluations), so it could only recommend one of the 8 initial full curves. The GP's α₁ and α₂ stay near 1 at unseen configurations, so a 10× cheaper epoch-5 evaluation always wins. MF-RFF MF-LogEI split its budget (59 at epoch 5, 13 full) on both datasets. Augmented EI is not an HPO criterion in practice (BoTorch pairs the MF GP with MFKG), so `gp_mf` was replaced by `gp_mfkg`.
  - **Pool MFKG** (`replay.discrete_kg`, `_kg_select`): the multi-fidelity knowledge gradient of Wu et al. (2019) with the inner maximum over the finite pool, which is the discrete KG of Frazier, Powell and Dayanik (2009).
    - KG(x, l) = E[max_i μ⁺_T(x_i)] − max_i μ_T(x_i), with μ⁺ linear in the standardized observation Z. It is computed exactly from the upper envelope of the lines a_i + b_i Z, after dropping lines dominated by the current best on |Z| ≤ 10.
    - The choice is argmax over unseen pairs of KG / cost[l]. Only the observation at level l enters (standard MFKG); the free lower levels of a prefix run are ignored, which trace-aware KG (taKG) would use.
    - **GP inputs:** the exact posterior covariance between the pool at the target and the candidates. bo_test Q5 matches BoTorch's `fantasize` Monte Carlo KG.
    - **MF-RFF inputs** (`rff_kg_inputs`): a = −mean_T, and the covariances from the centered coupled draws of `trajectory_moments`. Var y_l = Var_s Z_l + mean σ²_l. This is Gaussian conditioning on the draws, as in ALC, with Monte Carlo error from S.
    - An exact MF-RFF KG is possible. At the target it is closed form, via per-trajectory cross-leverages ψ_s(x_i) K_s⁻¹ ψ_s(x)ᵀ, a mixture of Student-t distributions, and an upper envelope. For a level-0 observation it is a 1-D quadrature with rank-one Schur updates. It needs new model methods, so it is deferred until rff_mfkg proves worth it (approval required).
  - **Smoke test (adult, one replicate): gp_mfkg collapsed too.** It made 192 of 192 evaluations at epoch 5 and no full run, so its regret stayed at 0.0145. That took 1087 s (608 fit, 478 acquisition), the slowest arm. rff_mfkg made 100 epoch-5 evaluations and 9 full runs and reached regret 0, in 420 s.
    - So the collapse is not specific to augmented EI.
    - Likely cause: KG values improving the predicted target anywhere in the pool, as in Wu et al.'s recommendation rule, while we recommend in-sample.
    - Hence the **pool-wide recommendation**, recorded for every model arm as `regret_pool`, `test_pool` and `index_pool`: the best predicted final error over all 2000 configurations, trained to the final epoch or not.
    - It is a diagnostic. In-sample stays the main metric: the pool-wide pick may never have been fully trained, and only model arms have it.
  - **BOHB and DEHB** (both on rungs {2, 6, 17, 51}, no initial design, promotions restart):
    - `bohb` reimplements hpbandster's KDE config generator with its defaults, since hpbandster needs `netifaces` compiled from source and is unmaintained:
      - the best 15% form the "good" set;
      - 64 samples per proposal;
      - bandwidth factor 3, minimum bandwidth 1e-3;
      - one third of proposals random;
      - at least d + 1 points before a model is used;
      - normal-reference bandwidths, and the model of the highest rung that has one.
    - `dehb` uses the `dehb` 0.1.2 package through ask/tell. Setting min_fidelity = 51/27 gives DEHB's fidelity grid {1.9, 5.7, 17, 51}, mapped onto the rungs.
    - Each proposal goes to the nearest (Euclidean, unit cube) configuration not yet seen at that rung or above. DEHB is told that configuration's error, a nearest-neighbour lookup.
  - **Driver** (`bo_experiments/lcbench_bo.py`):
    - Ten arms: `rff_mf_ei`, `rff_mfkg`, `rff_l1`, `gp_mfkg`, `gp_ei`, `random`, `hb2` (rungs {5, 51}), `hb4`, `bohb` and `dehb` (rungs {2, 6, 17, 51}).
    - Budget 1530 epochs. Initial design 8 full + 32 at epoch 5, or 11 full for the target-only arms. Shared per replicate.
    - One JSON per (dataset, replicate, arm) in `Data/lcbench/bo/<out>/`, so runs resume. Options `--pilot` (adult and credit-g, 3 replicates) and `--summary` (in-sample regret at half and full budget, test error, pool-wide regret for model arms, time, low-fidelity share, paired two-sided Wilcoxon tests, and the stage P gate block: one-sided p, Holm p and PASS/fail per primary arm, over all datasets).
    - BO overhead is not charged; replay counts epochs. For scale, LCBench's recorded training time has a median of about 12 s for 5 epochs and 126 s for 51 epochs (dataset medians). On adult the overhead of the MF model arms is about 9–13% (MF-RFF) and 21–33% (MF GP) of the training time of a 1530-epoch budget.
  - **Checks:** `bo_test` A2 (moments without gradients), 3f (pool mode) and phase 8 (replay, pool MFKG, BOHB, DEHB).
  - **Windows:** import torch before the model has run BLAS code, or torch's DLLs fail to load (`shm.dll`, WinError 127). `run_job` imports torch in every job, because a loky worker may run a GP job after an MF-RFF one; `bo_test` imports it at start for phases 6 and 8.
  - **Pilot (4 Dec 2026, `Data/lcbench/bo/pilot/`; adult and credit-g × 3 replicates × 10 arms, 7 workers, about 32 min).** Mean over the 3 replicates of the final regret; "pool" is the pool-wide diagnostic; the epoch-5 share pools the decisions after the initial design over the two datasets and 3 replicates:

    | Arm | adult | adult pool | credit-g | credit-g pool | time per run (s) | epoch-5 share |
    |---|---|---|---|---|---|---|
    | rff_mf_ei | 0.0029 | 0.0009 | 0.0469 | 0.0469 | 460 | 0.87 |
    | rff_mfkg | 0.0008 | 0.0019 | 0.0478 | 0.0617 | 343 | 0.87 |
    | rff_l1 | 0.0031 | 0.0020 | 0.0420 | 0.0420 | 11 | – |
    | gp_mfkg | 0.0054 | 0.0084 | 0.0586 | 0.0517 | 824 | 0.96 |
    | gp_ei | 0.0013 | 0.0075 | 0.0334 | 0.0405 | 16 | – |
    | random | 0.0074 | – | 0.0500 | – | 0 | – |
    | hb2 | 0.0049 | – | 0.0456 | – | 0 | – |
    | hb4 | 0.0037 | – | 0.0555 | – | 0 | – |
    | bohb | 0.0004 | – | 0.0432 | – | 0.1 | – |
    | dehb | 0.0009 | – | 0.0500 | – | 1 | – |

    - adult is in the informative group (epoch 5 predicts epoch 51 well), credit-g in the uninformative one. Two datasets × 3 replicates: nothing is significant; it is a sanity check and a cost estimate.
    - **Same criterion, different surrogate: rff_mfkg beat gp_mfkg on both datasets** (at half and full budget), 2.4× faster.
    - **gp_mfkg still nearly collapses:** 95% (credit-g) to 98% (adult) of its decisions at epoch 5; adult r0 made 192 of 192 at epoch 5 and no full run. Its pool-wide regret is no better (adult 0.0084), so the acquisition, not the in-sample recommendation rule, is the problem. Slowest arm: 9–23 min per run.
    - The pool-wide diagnostic works as intended: adult r2 of rff_mf_ei made only 4 full runs and ended at 0.0076 in-sample, 0.0014 pool-wide.
    - Multi-fidelity does not yet beat single fidelity: gp_ei has the best median, and rff_mf_ei beats rff_l1 on one of the two datasets. On credit-g the MF arms still spend about 80% of their decisions at the uninformative epoch 5. On adult they are competitive (rff_mfkg 0.0008 vs bohb 0.0004, dehb 0.0009).
    - BOHB is the strongest model-free arm, then DEHB; both are much stronger than random search and Hyperband.
    - **Projected full P4** (35 datasets × 10 replicates, 7 workers, from these run times): about 23 h on the laptop with all arms, about half of it gp_mfkg; about 11–12 h without gp_mfkg.
- **P4, replayed BO. Decided after the pilot (4 Dec 2026, approved): all 10 arms, gp_mfkg included, 10 replicates, on the university cluster.**
  - **Arms:** all ten of the driver: MF-RFF MF-LogEI (`rff_mf_ei`, link from P2), MF-RFF MFKG (`rff_mfkg`), GP MFKG (`gp_mfkg`, replaced GP MF-LogEI after the first pilot), GP LogEI (`gp_ei`, single fidelity), MF-RFF with L = 1 and LogEI (`rff_l1`, free in replay), Hyperband (`hb2`, `hb4`), BOHB, DEHB, and random search. gp_mfkg is kept despite its cost (about half the compute) as the standard MF GP + MFKG reference.
  - **Budget:** equal for every arm, in full-training equivalents (30, i.e. 1530 epochs, as in stage D).
  - **Replicates:** 10 paired replicates per dataset (replicates 0–9), sharing the initial design: 35 × 10 × 10 = 3500 jobs. These are the driver's defaults (`--reps 10`, all arms), so `python -m bo_experiments.lcbench_bo --workers K` runs the full P4.
  - **Statistics:** regret per dataset, then paired tests across the 35 datasets. The many datasets give the statistical power that Perdikaris and PD1 lacked.
  - **Compute:** CPU only, one core and about 1–2 GB per job. About 23 h on the laptop with 7 workers (from the pilot's run times), so it runs on the university cluster: code from branch `bo-mf-rff`, `Data/lcbench/` copied separately (not in git), jobs split over a job array. The driver writes one JSON per job and skips finished ones, so array tasks can be resubmitted safely. Set up in `cluster/` (Dec 2026): one array task per (dataset, replicate), 1 core, 4 GB, 2 h, partitions `cpu,cpu-preempt` (preemption only after 2 h of run time; the task-17 test on the cluster took about 20 min (gp_mfkg 748 s, the other nine arms about 7 min) and reproduced the laptop regrets exactly. Full run submitted 4 Dec 2026 as `sbatch --array=0-16,18-349`); Unity allows 512 cores per PI group and 2000 submitted jobs per user, so the 350 tasks can all run at once.
- **Gate:** live training (stages A–D, on the university cluster) goes ahead only if an MF-RFF arm beats GP LogEI (`gp_ei`) at equal cost across datasets. Decided 4 Dec 2026: both MF-RFF arms, `rff_mf_ei` and `rff_mfkg`, are primary.
  - **Rule:** the gate passes if at least one of them beats `gp_ei`: final in-sample regret, mean over replicates per dataset, paired one-sided Wilcoxon over the 35 datasets, with a **Holm correction over the two tests** (smaller p against 0.025, then the larger against 0.05), which keeps the false-pass rate at 5%. The arm(s) that pass go on to live training; both are always reported. `lcbench_bo.py --summary` prints this test as its "stage P gate" block (`gate_tests`, `holm`; arms and alpha in `GATE_ARMS`, `GATE_REF`, `GATE_ALPHA`); its other paired tests are two-sided and uncorrected.
  - If MF-RFF ties the MF GP, the surrogate adds nothing over it; report that. The comparison is `rff_mfkg` vs `gp_mfkg`, the same criterion on both surrogates (GP MF-LogEI, the original reference, was removed after the first pilot).
  - If it loses, fix the criterion or the fidelity on this data first.
- **P4 result (6 Dec 2026, `Data/lcbench/bo/main/`): the gate is not passed.**
  - **Run:** 3500 runs, all 349 array tasks completed, copied to the laptop as `p4_main.zip`. No run made a fallback decision and every run stayed within budget; DEHB stops at 1497 epochs. `--summary` on the laptop reproduces the cluster's output (`Python/p4_summary.txt`) exactly.
  - **Gate:**
    - rff_mf_ei is better than gp_ei on 19/35 datasets (one-sided p 0.22, Holm 0.44); rff_mfkg on 14/35 (p 0.76).
    - It is a tie, not a near miss: the Hodges–Lehmann shift of rff_mf_ei − gp_ei is −0.0004, against median regrets of 0.0033 and 0.0045.
    - It also fails on the recommendation's rank in the pool (p 0.21), on regret divided by the dataset's q10 − best (p 0.60), on a sign test (p 0.37), and when every model arm recommends its best observed configuration (15/35, p 0.45).
  - **All arms.** Regret is the median over datasets of the mean over replicates. Rank is the mean over datasets of the arm's rank among the 10 (1 = best).

    | Arm | regret, half budget | regret, budget | rank, half | rank, budget | informative, budget | uninformative, budget |
    |---|---|---|---|---|---|---|
    | rff_mf_ei | 0.0233 | 0.0033 | 6.3 | 3.4 | 0.0012 | 0.0074 |
    | rff_mfkg | 0.0163 | 0.0047 | 5.3 | 3.9 | 0.0025 | 0.0081 |
    | rff_l1 | 0.0208 | 0.0064 | 6.1 | 4.0 | 0.0065 | 0.0064 |
    | gp_mfkg | 0.0247 | 0.0081 | 7.6 | 5.9 | 0.0032 | 0.0115 |
    | gp_ei | 0.0165 | 0.0045 | 4.1 | 3.3 | 0.0017 | 0.0067 |
    | random | 0.0242 | 0.0162 | 7.8 | 8.6 | 0.0224 | 0.0141 |
    | hb2 | 0.0249 | 0.0172 | 6.5 | 7.8 | 0.0247 | 0.0131 |
    | hb4 | 0.0208 | 0.0107 | 4.7 | 6.2 | 0.0135 | 0.0106 |
    | bohb | 0.0136 | 0.0073 | 2.8 | 4.7 | 0.0057 | 0.0116 |
    | dehb | 0.0158 | 0.0108 | 3.9 | 7.2 | 0.0150 | 0.0107 |

  - **The groups explain the tie.**
    - Informative group: rff_mf_ei beats gp_ei on 14/18 (one-sided p 0.003). The gate's procedure applied to this group alone would pass (Holm 0.007). There rff_mf_ei is the best arm in the study: mean rank 1.8, and it beats each of the other nine arms (14–18/18, p ≤ 0.007). Its recommendation's median rank in the 2000-configuration pool is 0.8 (gp_ei 2.1).
    - Uninformative group: rff_mf_ei loses to gp_ei (5/17). It ties BOHB and Hyperband, and single fidelity is best (rff_l1 and gp_ei, mean rank 3.2).
    - The effect tracks the fidelity continuously. Over the 35 datasets, log(regret of rff_mf_ei / rff_l1) correlates with ρ_top at epoch 5 with Spearman −0.79; against gp_ei it is −0.44 (p 0.008).
    - Over all runs, rff_mf_ei recommends the pool's best configuration in 113/350 runs, gp_ei in 87, BOHB in 43.
    - The groups largely split the datasets by size. Median instances are 66k (informative) and 3k (uninformative), and Spearman of ρ_top(e = 5) with log size is +0.62. gp_ei's regret is 4× higher in the uninformative group, probably partly validation noise that no method can rank.
  - **The epoch-5 spending does not adapt to the dataset.**
    - rff_mf_ei spends 36% of the budget at epoch 5 (551 epochs), so it trains about 19 configurations fully against 30 for the target-only arms. rff_mfkg spends 28%, gp_mfkg 41%.
    - Its epoch-5 share of decisions is 0.71–0.96 per dataset and uncorrelated with ρ_top (Spearman +0.15, p 0.39). The summary's "low-fid share" counts decisions, not epochs.
    - Likely cause (not checked: α₁ is not logged). In pool mode epoch 5 wins whenever its best EI·α₁α₂ exceeds about 5/51 of the target's best EI·α₂ (`loop._select_pool`). α₁ comes from the linear link's single ρ, fitted to the relation over all configurations. That relation is as strong on the uninformative datasets (median Spearman over all configurations at epoch 5: 0.87, against 0.85 on the informative ones); only the top-10% correlation differs (0.10 vs 0.53).
  - **rff_mfkg vs gp_mfkg (same criterion):** MF-RFF wins, 26/35 at the budget (p 0.006) and 31/35 at half budget (p < 0.001), so the "surrogate adds nothing" case does not apply. Two caveats:
    - gp_mfkg is the weakest model arm; it loses to gp_ei (11/35, p 0.011).
    - Most of the gap is the final pick, not the search. The MF GP's in-sample recommendation is worse than its best observed configuration in 33% of runs (gp_ei 16%, MF-RFF arms 1–3%). With best-observed recommendations for both, rff_mfkg wins on 20/35 (one-sided p 0.08); 11/17 (p 0.03) in the uninformative group.
    - Between the MF-RFF criteria, MFKG is ahead at half budget (23/35, not significant) and MF-LogEI at the budget (14/18 informative, p 0.007).
  - **Multi-fidelity vs single fidelity** (better on k datasets; two-sided p):

    | Comparison | All | Informative | Uninformative |
    |---|---|---|---|
    | rff_mf_ei vs rff_l1 (same surrogate) | 21/35, p 0.046 | 17/18, p < 0.001 | 4/17, p 0.13 |
    | rff_mfkg vs rff_l1 | 22/35, p 0.043 | 16/18, p 0.002 | 6/17, p 0.64 |
    | gp_mfkg vs gp_ei | 11/35, p 0.011 | 8/18, p 0.61 | 3/17, p 0.005 |
    | rff_l1 vs gp_ei | 12/35, p 0.019 | 4/18, p 0.012 | 8/17, p 0.55 |

    - It is the project's first significant multi-fidelity gain at equal cost with the surrogate held fixed. It holds on test error too (rff_mf_ei vs rff_l1 26/35, p 0.001).
    - But target-only MF-RFF is weaker than the target-only GP (last row), so part of the gain makes up for a weaker base surrogate. The GP gains from multi-fidelity on no group.
    - The MF arms start slowly: 8 full initial runs instead of 11, and their early budget goes to epoch 5. rff_mf_ei catches gp_ei only at about 1350 epochs over all datasets, but from about 900 epochs on the informative group.
  - **Model-free baselines.**
    - At the budget every MF-RFF arm, rff_l1 included, beats every model-free arm: BOHB on 23–24/35 datasets, the others on 27–33/35, all p ≤ 0.002. So the model accounts for most of that, not the low fidelity.
    - At half budget the order flips. BOHB is the best arm (rank 2.8) and beats rff_mf_ei on 28/35 (p < 0.01). The model-free arms have no initial design and start with 2-epoch runs; the MF arms' initial design costs 568 epochs.
    - BOHB beats DEHB (31/35), hb4 (28/35) and hb2 (30/35) at the budget. DEHB beats hb4 at half budget (24/35) but loses at the budget (10/35). hb4 beats hb2, and hb2 ties random search (24/35, p 0.13): Hyperband gains from the rungs at 2, 6 and 17 epochs, not from epoch 5 alone.
  - **Test error:** between the top arms the paired median differences are ≤ 0.002 and not significant (rff_mf_ei vs gp_ei 20/35, p 0.13). The summary's test@B medians shift with whichever dataset sits at the median; compare test errors paired.
  - **Hypothetical perfect switch:** rff_mf_ei on the informative datasets and rff_l1 on the others would still not pass the gate. It is better than gp_ei on 22/35 (one-sided p 0.063, Holm 0.13), because rff_l1 trails gp_ei. Fixing the level choice alone is probably not enough; the gain where a fidelity is informative has to grow too.
  - **Reading the p-values:** the gate's p-values are one-sided and Holm-corrected. All others are two-sided and uncorrected. The pairwise tables behind the ranks are 45 pairs × 2 budget points × 3 groups = 270 tests, about 13 of which would give p < 0.05 by chance alone, so single results near 0.05 are weak. The informative group was fixed in P1 before any BO run, but the gate was not defined on it: its p-values are leads to confirm, not a second gate.
  - Everything beyond `--summary`'s output (effect sizes, ranks, correlations with ρ_top, budget split, best-observed recommendations, the switch) came from post hoc scripts that are not in the repo.
  - **Next:** live training waits, per the gate. The "fix the criterion or the fidelity" branch applies: P5 below.
- **P5, the stage P rerun: an adaptive level choice (decided 6 Dec 2026). Planned with L = 3; after the dev run (end of this section) P5 is `rff_ad2` alone (L = 2 + α₁²), decided 6 Dec 2026. Run 6–7 Dec 2026; its gate is not passed (see P5 result).**
  - **Phase 0, why the level choice does not adapt** (8 P4 rff_mf_ei jobs rerun on the second computer, adult, MiniBooNE, credit-g and jasmine × replicates 0–1; every decision identical to the cluster's). In pool mode the epoch-5 score minus the epoch-51 score is [log EI_T(best epoch-5 candidate) − log EI_T(best epoch-51 candidate)] + log α₁ + [log α₂(5) − log α₂(51)] + log(51/5). Medians over the decisions where both levels were allowed:

    | Group | decisions | epoch-5 share | α₁ at the chosen epoch-5 candidate | Δ log EI | log α₁ | Δ log α₂ | cost | total |
    |---|---|---|---|---|---|---|---|---|
    | informative (adult, MiniBooNE) | 310 | 0.85 | 0.64 | −0.56 | −0.44 | −0.47 | +2.32 | +0.36 |
    | uninformative (credit-g, jasmine) | 285 | 0.82 | 0.42 | −0.42 | −0.86 | −0.57 | +2.32 | +0.22 |

    - α₁ does adapt: it is lower on the uninformative datasets, and lowest among the best-EI configurations (median 0.24 vs 0.54). The earlier guess that one global ρ keeps α₁ high was wrong.
    - But the cost term log(51/5) = 2.32 outweighs it: in 76% of decisions epoch 5 is chosen although its best EI is lower.
    - An observed top-weighted rank agreement (weightedtau of y₅ vs y₅₁ on the fully trained configurations) is too noisy at 8–23 points to drive the choice; dropped.
  - **Rule: α₁² instead of α₁ in MF-LogEI** (`alpha1_power=2`). α₁² is the share of the target's variance explained by the level, so a weakly correlated level pays twice in the log score. Single-decision counterfactuals: α₁² would switch 45% (informative) and 71% (uninformative) of the epoch-5 decisions to epoch 51; α₁³ 57% / 90% (rejected: no α₁³ arm). Full reruns of the same 8 jobs with α₁²:

    | Group | arm | epoch-5 share | epochs at epoch 5 | full runs | regret, half | regret, budget |
    |---|---|---|---|---|---|---|
    | informative | α₁ (P4) | 0.86 | 521 | 19.8 | 0.0182 | 0.0003 |
    | informative | α₁² | 0.82 | 469 | 20.8 | 0.0064 | 0.0003 |
    | uninformative | α₁ (P4) | 0.82 | 482 | 20.5 | 0.0298 | 0.0266 |
    | uninformative | α₁² | 0.65 | 330 | 23.5 | 0.0298 | 0.0248 |

    The share now differs by group; 4 runs per group cannot judge the regret.
  - **Arms** (in `lcbench_bo.ARM_RFF`: levels and α₁ power; everything else as rff_mf_ei):
    - `rff_ad2`: L = 2 {5, 51} with α₁². **P5's only arm, primary.** Compared with rff_mf_ei it isolates the power.
    - `rff_ad3` (L = 3 {5, 17, 51} with α₁², planned as primary) and `rff_mf3` (L = 3 with α₁, its control): in the code, not in P5. In the dev run they almost never train fully (below); three levels need a different level choice first (e.g. charging a low-fidelity evaluation part of the full run it still needs, or continuing a promotion from its checkpoint at 34 epochs instead of restarting at 51).
    - The P4 arms are not rerun: their code paths are unchanged (bo_test G4; a rerun of P4's christine r2 rff_mf_ei reproduces every decision and record of the stored JSON).
  - **L = 3 initial design:** P2's equal-cost one, the L = 2 design's 8 full curves + 6 at epoch 17 + 12 at epoch 5 (570 epochs, against 568), disjoint; `design(..., L=3)`. Promotions restart at full cost, as in P4 (17 → 51 is charged 51).
  - **Gate (decided 6 Dec 2026, before the run):** rff_ad2 beats gp_ei over the 35 datasets, one-sided paired Wilcoxon on the mean over replicates of the final in-sample regret, α = 0.05, one test, no correction. `--summary` prints it as the "P5 gate" block (`GATE5_ARMS`), and again without the development datasets `DEV_DATASETS` (adult, MiniBooNE, credit-g, jasmine, looked at closely in Phase 0) as a sensitivity check (reported, not part of the rule). The 35 datasets have been looked at in P4, so a confirmation on a held-out benchmark with public curves (e.g. TaskSet) remains open.
  - **Run:** `sbatch cluster/p5.sbatch` (350 tasks, `--arms rff_ad2`, into `Data/lcbench/bo/main/` next to P4's JSONs, so one `--summary` compares the 11 arms).
  - **Dev run (6 Dec 2026, `Data/lcbench/bo/p5_dev/`, adult and credit-g, replicate 0): the L = 3 arms almost never train fully, so they were dropped from P5.**

    | Dataset | Arm | decisions at 5 / 17 / 51 | full runs after the initial 8 | regret, budget | pool-wide | time (s) |
    |---|---|---|---|---|---|---|
    | adult | rff_mf_ei (P4) | 59 / – / 13 | 13 | 0.0000 | – | 213 |
    | adult | rff_ad2 | 80 / – / 11 | 11 | 0.0000 | 0.0000 | 592 |
    | adult | rff_ad3 | 93 / 20 / 3 | 3 | 0.0037 | 0.0114 | 830 |
    | adult | rff_mf3 | 110 / 24 / 0 | 0 | 0.0145 | 0.0029 | 920 |
    | credit-g | rff_mf_ei (P4) | 59 / – / 13 | 13 | 0.0459 | – | 386 |
    | credit-g | rff_ad2 | 19 / – / 17 | 17 | 0.0435 | 0.0435 | 181 |
    | credit-g | rff_ad3 | 18 / 39 / 4 | 4 | 0.0459 | 0.0459 | 516 |
    | credit-g | rff_mf3 | 52 / 35 / 2 | 2 | 0.0402 | 0.0402 | 675 |

    - rff_mf3 on adult ends with the initial design's best configuration, the same collapse as gp_mfkg.
    - Cause: augmented EI scores every level with the same EI_T(x), so for one x epoch 17 beats epoch 51 whenever α₁^p α₂(17) / α₂(51) > 17/51. Epoch 17 is well correlated with epoch 51 (α₁ near 1), so α₁² barely penalizes it, and nothing in the score says that only a full run makes x recommendable.
    - rff_ad2 behaves as intended: fewer epoch-5 decisions on credit-g (19 vs 59), more full runs.
    - Time: the L = 3 arms take about 3–4× rff_mf_ei (P4's slowest rff_mf_ei run took 1401 s on the cluster), so the three arms in one 2-hour task would not fit on the largest datasets.
- **P5 result (7 Dec 2026, `Data/lcbench/bo/main/*_rff_ad2.json`): the gate is not passed.**
  - **Run:** 350 tasks on Unity, all completed, no failures; copied to the laptop as `p5_ad2.zip` and unpacked next to P4's 3500 JSONs. The cluster's `--summary` is in `Python/p5_summary.txt`; a local `--summary` on the laptop reproduces it line for line. On P4's slowest job (bank-marketing r5) rff_ad2 took 355 s against rff_mf_ei's 524 s on the laptop (fewer epoch-5 decisions).
  - **Gate:**
    - rff_ad2 is better than gp_ei on 20/35 datasets, one-sided p 0.068. The Hodges–Lehmann shift of rff_ad2 − gp_ei is −0.0005, against median regrets of 0.0028 and 0.0045.
    - Without the development datasets: 18/31, p 0.063 (sensitivity check, not part of the rule).
    - P4's rff_mf_ei: 19/35, p 0.22. Only 5 datasets changed sign against gp_ei: bank-marketing, jasmine and nomao became wins, airlines and blood-transfusion-service-center losses. The lower p comes from the sizes of the differences, not from more wins.
  - **The level choice adapts, partly** (medians over datasets; full runs and epochs after the initial design):

    | | P4 rff_mf_ei (α₁) | P5 rff_ad2 (α₁²) |
    |---|---|---|
    | epoch-5 share of decisions, informative / uninformative | 0.86 / 0.86 | 0.78 / 0.69 |
    | range over the 35 datasets | 0.71–0.96 | 0.43–0.91 |
    | Spearman of the share with ρ_top(e = 5) | +0.15 (p 0.39) | +0.34 (p 0.04) |
    | epochs spent at epoch 5 | 374 | 246 |
    | full runs | 11.5 | 14.0 |

  - **rff_ad2 against the other arms at the budget** (better on k datasets; two-sided p, except the gate's one-sided p above):

    | Comparison | All | Informative | Uninformative |
    |---|---|---|---|
    | rff_ad2 vs gp_ei | 20/35, p 0.14 | 14/18, p 0.002 | 6/17, p 0.68 |
    | rff_ad2 vs rff_mf_ei | 20/35, p 0.25 | 7/18, p 0.57 | 13/17, p 0.040 |
    | rff_ad2 vs rff_l1 | 25/35, p 0.005 | 17/18, p < 0.001 | 8/17, p 0.64 |
    | rff_ad2 vs rff_mfkg | 23/35, p 0.006 | 12/18, p 0.006 | 11/17, p 0.33 |
    | rff_ad2 vs bohb | 25/35, p < 0.001 | 15/18, p < 0.001 | 10/17, p 0.10 |

    - Informative group: α₁² kept P4's gain. rff_mf_ei and rff_ad2 are the two best arms there (mean rank 2.3 and 2.6 of 11; gp_ei 4.1).
    - Uninformative group: α₁² cut P4's loss (13/17 against rff_mf_ei) but rff_ad2 still trails gp_ei slightly (shift +0.0004). There it ties its own single-fidelity version (rff_l1, 8/17), which ties gp_ei (8/17): with an uninformative fidelity, MF-RFF falls back to a single-fidelity surrogate slightly weaker than the GP.
    - All datasets: rff_ad2 has the best mean rank of the 11 arms at the budget (3.5; gp_ei 3.8, rff_mf_ei 4.1, rff_mfkg 4.5, rff_l1 4.7). It recommends the pool's best configuration in 122/350 runs (rff_mf_ei 113, gp_ei 87, BOHB 43).
    - Earlier progress: at half budget rff_ad2 beats rff_mf_ei on 28/35 (p < 0.001), and its median regret over datasets falls below gp_ei's from about 720 epochs (rff_mf_ei: about 1350). At half budget BOHB is still the best arm (rank 3.1; rff_ad2 5.0 over all datasets, 3.5 and second on the informative ones), and rff_ad2 ties it there (12/35, p 0.39).
    - The gain still tracks the fidelity: over the 35 datasets, log(regret of rff_ad2 / rff_l1) correlates with ρ_top(e = 5) at Spearman −0.78; against gp_ei −0.40 (p 0.016).
    - Hypothetical switch: rff_ad2 on the informative datasets and rff_l1 on the others is better than gp_ei on 22/35 (one-sided p 0.047). It uses the oracle grouping, so it is not a method.
  - **Reading:**
    - Two gates fixed before their runs have failed, so live training still waits. p 0.068 is above the pre-set 0.05; it is not rounded to a pass.
    - The informative-group gain repeated (14/18 against gp_ei in both P4 and P5), but on the same datasets and initial designs, so it is not an independent replication.
    - The informative/uninformative groups come from all 2000 full curves, which a real HPO run never has. "Use MF only where the fidelity is informative" is therefore not a usable rule unless the method detects it during the run. α₁² is the method's own attempt and gets partway: on the uninformative datasets 69% of its decisions still go to epoch 5.
    - Further changes to the level choice tested on these 35 datasets would make a later pass less credible.
  - The numbers beyond `--summary`'s output (shares, effect sizes, ranks, correlations, sign changes, the switch) came from a post hoc script that is not in the repo.
  - **Next (proposed 7 Dec 2026, not decided):**
    1. Confirmation on a held-out benchmark with public learning curves (e.g. TaskSet): arm (rff_ad2) and gate fixed in advance, run once. Recommended.
    2. Accept the current state as the result: MF-RFF helps where the low fidelity is informative, roughly ties elsewhere, has the best mean rank, and has no significant overall win. Live training stays on hold, or the plan changes with that caveat recorded.
    3. Another level-choice change on LCBench, only together with 1.
  - **Decided 7 Dec 2026: option 1, P6 below.**
- **P6, held-out confirmation on TaskSet (protocol decided 7 Dec 2026, before any task screening or BO run; run once, nothing changed after seeing results).**
  - **Data.** TaskSet (Metz et al. 2020): 1,000 Adam8p configurations per task (the same configurations on every task; 8 continuous hyperparameters: learning rate, β₁, β₂, ε, L1, L2, linear and exponential decay), each trained for 10,000 steps with 5 seeds. Losses on 4 splits (train, valid1, valid2, test) every 200 steps: 51 points, steps 0–10,000. Public bucket `gresearch`, one file per task and optimizer family: `task_set_data/<task>/adam8p_wide_grid_1k_10000_replica5.npz` (`ys` (1000, 5, 51, 4), `xs`, `optimizers`); hyperparameters from the google-research repo (`task_set/optimizers/configs/adam8p_wide_grid.json`). A step is one optimizer update, not an epoch; the step count is fixed per run, so a fidelity is a prefix of the same run (its learning-rate decay depends on the step).
  - **Unit cube.** log10 of learning rate, 1 − β₁, 1 − β₂, ε, L1, L2 and the two decays, each scaled to [0, 1] by its min and max over the 1,000 configurations.
  - **Tasks.**
    - Families: `mlp`, `conv_pooling`, `conv_fc`, `char_rnn_language_model`, `word_rnn_language_model`, `rnn_text_classification` (classifiers and language models: closest to the live-training goal, losses always positive). Hand-designed tasks excluded.
    - Order: the family tasks in the bucket, sorted by name, then shuffled with `numpy.random.default_rng(0)`. `conv_fc_family_seed0` is excluded: it was opened to check the data format.
    - Eligibility, on seed 0: (1) every finite valid1 and test loss is positive; (2) at least 5% of the configurations (50 of 1,000) end (step 10,000) with a valid1 loss below 0.9 × the initial loss (the median valid1 loss at step 0; NaN, inf and values above it count as not improving). Below 5%, finding a good configuration is mostly luck (random search with 30 full runs finds one of 10 good configurations in 26% of runs, one of 50 in 79%).
    - The first 100 eligible tasks in that order are the study's tasks (all eligible tasks if fewer). The rule uses only the stored curves, never BO results.
  - **Objective.** Valid1 loss at step 10,000 of seed 0 (one stored run per configuration, as in LCBench); test loss of seed 0 as the test metric. NaN, inf and values above the initial loss are replaced by the initial loss (per split), which is observable since every run starts there. Output transform: log, capped at the initial loss.
  - **Fidelity and budget.** Levels at steps 1,000 and 10,000 (curve indices 5 and 50; cost ratio 1/10, fixed without looking at the data). Budget 30 full runs (300,000 steps). Initial design as in P5: 8 full + 32 at step 1,000, 11 full for the target-only arms, shared per replicate. Promotions restart at full cost. 10 replicates per task.
  - **Arms.** `rff_ad2` (primary; as in P5), `gp_ei` (reference), and, reported but not gated: `rff_l1`, `rff_mf_ei`, `bohb` (rungs at curve indices {2, 6, 17, 50}), `random`.
  - **Regret.** Log regret per task: log(valid1 loss of the in-sample recommendation) − log(the pool's best). It is scale-free, which the Wilcoxon test needs because it compares differences across tasks with different loss scales, and it matches the models' log transform. (The protocol first fixed TaskSet's normalization, (loss − best) / (initial loss − best); changed on 7 Dec 2026 after the screen and before any BO run, see below.)
  - **Gate.** rff_ad2 has lower final log regret than gp_ei across the tasks: mean over replicates per task, paired one-sided Wilcoxon, α = 0.05, one test, no correction.
  - **Reported, not gated** (two-sided, uncorrected, leads only): the secondary arms' comparisons; regret at half budget; the regret evaluated on the mean over the 5 seeds of the recommended configuration (normalized by initial − seed-mean best); normalized and unnormalized regret; a P1-style split by fidelity quality (Spearman of valid1 at step 1,000 with step 10,000 among the best 10% of configurations ≥ 0.3: informative), computed from the curves at screening.
  - **Code:** `harness/taskset.py` (download, conversion, screen), `--bench taskset` in `lcbench_bo.py`, `cluster/p6.sbatch`. Results in `Data/taskset/bo/main/`.
  - **Screen (7 Dec 2026, `python -m harness.taskset`).** 122 tasks screened, 100 selected; the 22 rejected all failed the 5% rule (shares 0.000–0.044), none the positivity rule. Families of the 100: char RNN LM 27, RNN text classification 17, word RNN LM 16, MLP 16, conv_fc 12, conv_pooling 12. Fidelity groups: informative 80, uninformative 20. `Data/taskset/` (100 task files + `tasks.json`) is 158 MB.
  - **Issue found at the screen, before any BO run: the normalization degenerates on some tasks.** TaskSet's random initializations can start at enormous losses: initial / best final valid1 loss has median 3.7, but 23 tasks exceed 10 and about 10 exceed 100 (e.g. `conv_fc_family_seed24` 3,818 vs 1.31; `conv_fc_family_seed54` 3.4e7 vs 1.29). There, (initial − best) is huge and every arm's normalized regret is about 0, so those tasks fall to the smallest ranks in the Wilcoxon test whatever the arms do. The runs do not depend on the normalization (each JSON stores the raw regret, `best`, `scale` and `scale_mean`), so the choice can be made before looking at any BO result. **Decided 7 Dec 2026, before any P6 BO result: the gate uses log regret** (Regret above). `--bench taskset --summary` prints the P6 gate on log regret, then normalized, unnormalized and seed-mean regret as secondary blocks.

- **P6 result (7 Dec 2026, `Data/taskset/bo/main/`, 6000 JSONs; cluster summary `Python/p6_summary.txt`, reproduced line for line on the laptop): the gate is passed.**
  - **Run.** `cluster/p6.sbatch` on Unity: 1000 array tasks (100 tasks × 10 replicates × 6 arms), all COMPLETED, no FAILED, TIMEOUT or PREEMPTED tasks. Time per run on the cluster (median over tasks): rff_ad2 177 s (max 928), rff_mf_ei 232 s (max 995), gp_ei 14 s, rff_l1 8 s, bohb and random under 1 s.
  - **Gate:** rff_ad2 has lower final log regret than gp_ei on **92/100** tasks, one-sided p < 1e-4: **PASS**. The secondary views agree: normalized regret 92/100, raw loss 92/100, regret on the mean over the 5 seeds 85/100 (all p < 1e-4).
  - **Median over tasks of the mean log regret** (log loss − log of the pool's best; 0.016 ≈ 1.6% above the best loss):

    | arm | half budget | budget | pool's best found (of 1000 runs) | full runs after the initial 8 |
    |---|---|---|---|---|
    | rff_ad2 | 0.104 | **0.016** | **384** | 11.9 |
    | rff_mf_ei | 0.173 | 0.015 | 374 | 10.5 |
    | bohb | **0.073** | 0.034 | 208 | – |
    | gp_ei | 0.162 | 0.046 | 157 | – |
    | rff_l1 | 0.164 | 0.049 | 167 | – |
    | random | 0.218 | 0.132 | 29 | – |

  - **Paired at the budget** (log regret, mean over replicates per task; two-sided p, Hodges–Lehmann shift):

    | comparison | all 100 | informative 80 | uninformative 20 |
    |---|---|---|---|
    | rff_ad2 vs gp_ei | 92, p 1e-15, −0.026 | 77, −0.029 | 15, p 0.015, −0.010 |
    | rff_ad2 vs rff_l1 | 88, p 9e-15, −0.032 | 74, −0.036 | 14, p 0.04, −0.012 |
    | rff_mf_ei vs rff_l1 | 82, p 1e-11, −0.030 | 72, −0.037 | 10, p 0.90, −0.001 |
    | rff_ad2 vs rff_mf_ei | 52, p 0.24, −0.001 | 36, p 0.86, +0.000 | 16, p 0.021, −0.007 |
    | rff_ad2 vs bohb | 77, p 2e-7, −0.012 | 67, −0.015 | 10, p 0.96, −0.000 |
    | gp_ei vs random | 91, p 4e-17, −0.081 | 78 | 13, p 0.014 |
    | gp_ei vs rff_l1 | 52, p 0.22, −0.003 | 45, p 0.06 | 7, p 0.41 |

  - **Reading.**
    - **The reference is sound.** gp_ei beats random on 91/100 and ties rff_l1, a different single-fidelity model (52/100). Capped (diverged) runs do not explain the gap: in tasks with more capped configurations than the median (22%), rff_ad2 beats gp_ei 47/50, vs 45/50 below the median.
    - **The gain is the multi-fidelity model.** The same MF-RFF with one level (rff_l1) loses to rff_ad2 on 88/100 and to rff_mf_ei on 82/100. Every family: rff_ad2 vs gp_ei char RNN LM 27/27, word RNN LM 16/16, conv_pooling 12/12, RNN text classification 15/17, conv_fc 10/12, MLP 12/16.
    - **It is not validation overfitting.** Seed-0 test loss of the recommendation: rff_ad2 better than gp_ei on 87/100 (p 5e-13). The 5-seed mean: 85/100.
    - **Over the budget.** The MF arms start behind (their initial design spends 32 runs at step 1,000), pass gp_ei by half the budget and keep widening the gap. Median log regret at 600/900/1200/1500 units: rff_ad2 0.336/0.052/0.022/0.016, gp_ei 0.226/0.122/0.067/0.046. BOHB, which has no initial design, is best until about 1,000 units.
    - **α₁².** At the budget it equals rff_mf_ei on informative tasks and beats it on uninformative ones (16/20, p 0.02), where rff_mf_ei trains only 8.3 configurations fully and rff_ad2 trains 11.1. It also gets there sooner: it beats rff_mf_ei on 82/100 at half the budget. Its step-1,000 share no longer follows the fidelity: 0.84 informative vs 0.85 uninformative, Spearman with ρ_top −0.08. rff_mf_ei: 0.88 vs 0.92, Spearman −0.38.
    - **Why the margin exceeds LCBench's.** 80% of TaskSet's tasks have an informative low fidelity, vs 18/35 LCBench datasets. On LCBench's informative group rff_ad2 was already 14/18 vs gp_ei. The uninformative groups differ more: TaskSet 15/20 vs LCBench 6/17.
    - **Weak spots.** rff_ad2 loses to gp_ei on 8 tasks: 4 MLP, 2 conv_fc and 2 RNN text classification tasks, 5 of them uninformative. On the uninformative tasks it only ties BOHB (10/20).
    - **Limits.** This is replay on stored curves with one seed per configuration (the 5-seed check agrees) and small models. The levels were fixed in advance (steps 1,000 and 10,000), not tuned.
  - **Status.** Stage P's question is answered: MF-RFF with MF-LogEI and α₁² (rff_ad2) beats single-fidelity BO at equal cost on a held-out benchmark, and the multi-fidelity model is what makes the difference. Next step (live training, stage A, or more replay work) is the user's call.
  - Post hoc analysis: `p6_analysis.py` in the session scratchpad (not in the repo).

**Postponed: live training (stages A–D), after stage P's gate**

**Stage A: scope and compute (decisions only)**
- Hardware: the `mfrff_gpu` env (`Python/CLAUDE.md`) runs torch on the laptop's RTX 5070 Ti, and the university cluster is available for the long runs. A closed-loop study of 4 arms × 5 replicates × 30 full trainings is 600 full trainings per task, plus stage B, so pick tasks whose full run takes minutes.
- One task per family, cheapest first: a GNN (node classification), a CNN (ResNet or WRN on CIFAR), an LLM (a small GPT on a fixed token budget, or LoRA fine-tuning of a small pretrained model).
- Search spaces: 4–7 numeric optimizer and regularization hyperparameters, so the cost of a level does not depend on the configuration. `SearchSpace` has no categorical type.
- Candidate fidelities: epoch or token prefixes (free with every full run), short runs with their own compressed schedule, data subsets, model width (a natural test of the non-linear link).

**Stage B: train once with full curves (live training, no BO loop)**
- Per task: 100–200 Sobol configurations to the full budget, the metric logged at every evaluation (about 1000 configurations where runs are cheap enough for B3); about 20 of them with 3 seeds, to measure seed noise; short-schedule runs if that fidelity is a candidate. Needs a training script and a logger per task, none of the BO code.
- **B1, fidelity choice:** rank correlation of each candidate fidelity with the final metric among the best configurations; sets the fidelity and the cost ratio. No model.
- **B2, surrogate test:** MF-RFF (nl and l), BoTorch's `SingleTaskMultiFidelityGP` and a target-only `SingleTaskGP`, fitted on many random subsets; accuracy and calibration of the final metric on held-out configurations, especially the best ones. MF-RFF vs the MF GP isolates the surrogate; the MF GP vs the target-only GP isolates the value of the low fidelity. NARGP and KO are not used.
- **B3, replayed BO** over the collected configurations (needs C1): arms MF-RFF MF-LogEI, GP MF-LogEI, GP LogEI, Hyperband or ASHA, random search; many paired replicates, regret against the best configuration in the pool. The pool must be much larger than the budget: realistic for the GNN and maybe the CNN, not the LLM.
- **Gate:** if MF-RFF MF-LogEI does not beat single-fidelity BO in B3, fix the fidelity or the criterion before going further.

**Stage C1: replay code (before B3). Done in P3; B3 reuses it with stage B's curves.**
- A finite-pool mode in the acquisition optimizer.
- A replay harness: an evaluation at level l looks up levels 0..l from the logged curves at the cost of level l, with costs per level from the GPU time measured in stage B.
- The GP arms (`harness/bo_gp.py`), Hyperband or ASHA, and random search on the same harness.

**Stage C2: live code (after the gate, before stage D)**
- A training runner: configuration + level → learning curve and measured GPU time; failures and resuming. Diverged runs already have the output-transform cap, and `save`/`load` exist.
- Prefix observations in the live loop (`run_bo_loop` already records levels 0..l at the cost of level l in 'prefix' mode).
- Continuation from checkpoints (freeze–thaw), if B3 shows Hyperband or ASHA gaining from continuing runs.
- The same baselines on the live runner.
- No `ask(pending=...)` needed: one sequential BO loop per GPU, parallel across arms and replicates.

**Stage D: closed-loop live BO (the demonstration)**
- GNN → CNN → LLM. Arms: MF-RFF MF-LogEI (link chosen in B2), GP MF-LogEI (same criterion, isolates the surrogate), GP LogEI (single fidelity), Hyperband or ASHA. 3–5 paired replicates (same initial design and seeds).
- Outcome: retrain each final in-sample recommendation with 3–5 fresh seeds; report the test metric against GPU-hours at equal compute.
- Expect demonstrations, not significance: the statistical claims come from B3.

**Dropped:** the synthetic BO studies, further PD1 work, NARGP and KO, MF-RFF with L = 1 as a live arm (it can stay in the B3 replay, where it costs nothing).

## Settled choices

- **Minimization** of a transformed objective (validation loss). The target is level T = L − 1.
- **Fidelity:** single mode first. Each level is an independent run with cost c_l, matching the non-nested, noisy setting of the model. Use L = 2 with a cost ratio ≥ 10 to start.
- **Evaluations:** one at a time. The loop's `ask()` will take a `pending` list from the start, so parallel workers can be added later.
- **Model settings for BO** (`bo_settings.BAYES_BO`):
  - generic bandwidth boxes: `eta_bounds=None, eta_bounds_f=None`;
  - `nugget_bounds=(-8, 0)`;
  - `m_min=300` (100 until P2);
  - `bandwidth_prior='gamma'`: Gamma(3, 6) on the input length-scales, MAP tuning (none until P2);
  - Gaussian kernel;
  - S = `n_samples` of 500–1000.
  - Changed after P2 (Dec 2026, approved). The synthetic and PD1 studies used `m_min=100` and no prior. `lcbench_surrogate.py` keeps the old settings frozen as its base, so P2 stays reproducible.
- **Link for P4:** linear L = 2 is the single primary MF-RFF arm, fixed before P4. The non-linear link is not in the main P4 run.
- **Output transform:** one shared log of the loss for all levels. Diverged runs are capped at the log of the loss of an untrained model and flagged.
- **Dual form only** (p > N), as in the model.

## Files

| File | Contents |
|---|---|
| `bo/acq_math.py` | Plain-array math, no model: `log_h`, `dlog_h`; Gaussian and Student-t EI and their logs; equal-weight mixture EI and log EI |
| `bo/acquisition.py` | Model-facing criteria, each returning (value (n,), gradient (n, d)): `ei_target`, `mf_ei`; helpers `incumbent`, `run_costs`, `observed_levels` |
| `bo/transforms.py` | `OutputTransform(kind, cap)`: 'none', 'log', 'log_shift', 'yeo_johnson'; `fit` on outputs pooled over levels, `transform`, `inverse`, `capped` |
| `bo/space.py` | `Param` (float, log, integer, log-integer, powers of a base) and `SearchSpace`: unit-cube coordinates ↔ values; `snap`, `neighbors`, `configs`, `sobol`, `lhs`; `int_seed` |
| `bo/optimize.py` | `build_pool` (Sobol points plus Gaussian perturbations around given points) and `optimize_acqf` (screen, separated L-BFGS-B starts, discrete snapping and neighbour rescoring, log or linear scale) |
| `bo/loop.py` | `CRITERIA`, `bo_select` (continuous, or pool mode with `candidates`), `candidate_mask`, `recommend`, `BayesOptMF` (ask/tell, save/load, pool mode), `run_bo_loop` |
| `bo_experiments/bo_test.py` | Checks: 1 model API (A2: `trajectory_moments` = the gradient version's values; R1–R3: the `bandwidth_prior` penalty against scipy, `None` reproducing the default fit bit for bit, MAP ≤ ML on J); 2 math, acquisitions, transform; 3 space, optimizer, loop, pool mode (3f); 4 benchmarks and baselines; 5 HPO benchmarks; 6 BoTorch GP baselines; 7 MF-LogEI against an independent recomputation; 8 replay harness on synthetic curves (pool MFKG against BoTorch's fantasies, BOHB, DEHB; Q7 L = 3 prefix replay, the L = 3 design and an α₁² loop). Phase 2's G4 checks `alpha1_power` (p = 1 is the default bit for bit; p = 2 = p = 1 + log α₁ recomputed from the draws; its gradient against finite differences). `python -m bo_experiments.bo_test [1] ... [8]`. Exit code 1 on failure. No GPy needed; uses mpmath if present; phases 5–6 skip without their packages. Phase 3 also saves `plots/bo/perdikaris_acquisitions.png` |
| `harness/bo_baselines.py`, `harness/bo_experiment.py` | Phase 4: random search and Hyperband; the study runner (`run_bo_experiment`, `summarize`, `merge_studies`) |
| `harness/bo_gp.py` | BoTorch GP baselines: GP LogEI (SingleTaskGP + qLogNEI, target data only) and GP MF-LogEI (SingleTaskMultiFidelityGP with the MF-LogEI criterion) |
| `harness/hpo_benchmarks.py`, `bo_experiments/hpo_pd1.py` | Phase 5: PD1 oracles (XGBoost surrogates) and the HPO driver (`--task`, `--kernel`, `--gp`, `--merge`) |
| `harness/lcbench.py` | Stage P: LCBench. `SPACE` (7 numeric parameters), `convert()` (raw JSON in `~/hpo_cache/lcbench/` or `$LCBENCH_RAW` → `Data/lcbench/<name>.npz`), `names()`, `load()`, `balanced_error()`. Curve index 0..51: 0 is untrained, 51 (`FINAL`) is the target |
| `bo_experiments/lcbench_fidelity.py` | Stage P1: rank correlation of the error after e epochs with the final error, per dataset (all configurations and the best 10%), plus saturation checks → `Data/lcbench/fidelity.json` (with the dataset groups), `plots/lcbench/fidelity.png` |
| `bo_experiments/lcbench_surrogate.py` | Stage P2: surrogate test with no BO loop. MF-RFF (nl, l) and `SingleTaskMultiFidelityGP` at L = 2 and 3, plus target-only MF-RFF and `SingleTaskGP` at equal cost, fitted on random BO-shaped subsets and scored on held-out configurations (RMSE, Spearman, exploitation regret, NLL, CRPS, 90% coverage) → `Data/lcbench/surrogate.json`. `--variant NAME` refits the MF-RFF models with other settings (`VARIANTS`) on the same subsets → `surrogate_<NAME>.json`; `--compare NAME...` tests them against the GPs and each other |
| `harness/replay.py` | Stage P3: replay on stored curves. `Curves`, `discrete_kg` (exact pool KG), `run_rff`, `run_rff_mfkg`, `run_gp` ('logei', 'mfkg'), `random_search`, `hyperband`, `bohb`, `dehb` (pool versions of every arm, prefix observations, restart cost for promotions) |
| `bo_experiments/lcbench_bo.py` | Stages P4 and P5: replayed BO on LCBench (13 arms: P4's 10, P5's `rff_ad2`, and the L = 3 arms `rff_ad3`, `rff_mf3` (not in P5); 35 datasets × replicates), resumable per job, `--pilot`, `--summary` (regret at half and full budget, by dataset group, the low-fidelity share per epoch for L = 3 arms, paired Wilcoxon tests, stage P gate with Holm-corrected one-sided p-values, P5 gate once rff_ad2 results exist). `--bench taskset` (P6): the TaskSet tasks via `bench_setup`, budget `BUDGET_TS` = 1500 curve-index units, `TASKSET_ARMS` by default, results in `Data/taskset/bo/<out>/` with the normalization fields; its summary prints the P6 gate on log regret and the secondary views (`taskset_view`) |
| `harness/taskset.py` | Stage P6: TaskSet. `select()` (list the `gresearch` bucket, the protocol's screening order and eligibility, write `Data/taskset/<task>.npz` with `U` (1000, 8), `val`, `test` (1000, 5 seeds, 51) raw float32, and `tasks.json`: order, every screening result, selected tasks, fidelity groups; resumable), `names()`, `groups()`, `load()` (seed 0 capped at the initial loss, `init`, `best`, capped seed means), `unit_coords`, `capped`, `eligible`, `rho_top`. Curve index 0..50 = steps 0..10,000; levels `LOW, FINAL = 5, 50` |
| `cluster/p6.sbatch` | P6 on Unity: `p4_task.py --bench taskset`, 1000 array tasks (100 tasks × 10 replicates), the 6 P6 arms, into `Data/taskset/bo/main/` |
| `cluster/p4_task.py`, `cluster/p4.sbatch`, `cluster/p5.sbatch`, `cluster/setup_env.sh` | P4 and P5 on the Unity cluster (Slurm, account `pi_lulukang_umass_edu`): a 350-task array, task t = dataset t // 10 × replicate t % 10, the arms cheapest first via `lcbench_bo.run_job`, into `Data/lcbench/bo/main/` (resumable; unreadable JSONs rerun). `p4.sbatch` runs P4's 10 arms (the default `--arms`), `p5.sbatch` `--arms rff_ad2`. `setup_env.sh` builds the CPU env `mfrff_cpu` in `/work/pi_lulukang_umass_edu/$USER/envs/` (the mfrff_gpu versions, CPU torch, no GPU stacks) |
| `bo_experiments/bo_settings.py`, `bo_noisy_<fn>.py` | Phase 4: shared models, criteria, optimizer settings and command line; one driver per benchmark (perdikaris, branin, hartmann3, hartmann6) |
| `bo_experiments/m_min_study.py` | Small-N calibration study of `m_min` (coverage, mean z², RMSE). GPy GP reference if available. Saves `plots/bo/m_min_study.npz` |

## Acquisition functions (`bo/acquisition.py`)

Conventions:
- Values are **per evaluation, not divided by the cost**. The level choice divides by the run cost C_l (`run_costs`), or subtracts log C_l on the log scale, as AL does.
- `y_star` is in the model's output units (with ȳ_T). The functions subtract `y_mean` themselves.
- Log values that are not finite become `LOG_FLOOR` (−1e6) with zero gradient.
- The predictive of f_T(x) is an equal-weight mixture over the S trajectories. Given trajectory s, it is Student-t with ν = N_T + 2a degrees of freedom, location μ_s and variance c_s H_s. All moments come from one `model.trajectory_moments_grad(X, level=T)` call.

The criteria:
- **`ei_target(model, X, y_star, log=False, student_t=True)`:** EI = mean_s EI_s.
  - **Student-t components are the default.** At ν = 8, Gaussian components underestimate EI by a median of 55% (max 82%) against the draws (`bo_test` G3).
  - The log Student-t EI is stable (`log_h_t`): its cancellation costs only about log₁₀ ν digits, and nothing underflows.
  - `mo=` passes a precomputed `trajectory_moments_grad` result.
- **`mf_ei(model, X, level, y_star, log=True, alpha1_power=1.0)`:** augmented EI (Huang et al. 2006), EI_T · α₁^p · α₂.
  - α₁ = |Corr(f_T(x), f_l(x))|, from the coupled draws; α₁ = 1 at l = T.
  - p = `alpha1_power`: 1 (default) is Huang's criterion, bit for bit as before; 2 is the P5 rule (α₁², the share of the target's variance the level explains). `bo_select`, `_select_pool` and `_criterion` pass it through, so `BayesOptMF(..., select_kw={'alpha1_power': 2.0})` and `replay.run_rff(..., select_kw=...)` use it.
  - α₂ = 1 − σ̄_l/√(Var_s Z_l(x) + σ̄_l²), with σ̄_l² = mean of `sig2_draws[l]`.
  - Huang's c_T/c_l factor is the cost division in the level choice.
- **`incumbent(model, X_T, kappa=1.0)`:** Huang's effective best. x** = argmin over X_T of μ_T + κ sd_T, and y* = μ_T(x**). The best observed y is never used, since it is optimistic under noise.
- **`run_costs(costs, mode)`:**
  - 'single': c_l;
  - 'nested': cumulative C_l (the AL convention);
  - 'prefix': c_l.

  `observed_levels(level, mode)` gives the levels each mode observes.

## Search space, optimizer and loop (`space.py`, `optimize.py`, `loop.py`)

- **Coordinates.** The model and the optimizer work on [0, 1]^d. `SearchSpace` maps unit coordinates to values, one parameter per coordinate.
  - Integers and powers are handled by relaxation: optimize on the cube, then `snap` and rescore the floor/ceil `neighbors` (every combination up to 64, else one-coordinate flips).
  - Oracles in `run_bo_loop` receive values (`space.from_unit`), not unit coordinates.
- **Criteria** (`loop.CRITERIA`):
  - 'ei' and 'logei' are target-only. Levels below the target are never chosen, so low fidelities only enter through the initial design. This is the ablation.
  - 'mf_ei' and 'mf_logei' (augmented EI) choose the level.
  - 'ei' and 'mf_ei' are optimized on the **linear** scale, the classic practice; the others on the log scale. On the linear scale, `optimize_acqf` divides by the largest |pool value|, which leaves the argmax unchanged. A pool that is all zeros stays zero, which is plain EI's known weakness.
- **`bo_select`** does the following for one decision:
  1. Computes the incumbent (κ = 1) and the in-sample recommendation.
  2. Builds one pool: Sobol points plus 64 perturbations around each of those two points.
  3. Computes `trajectory_moments_grad` on the pool once, shared by every level.
  4. Optimizes each allowed level.
  5. Picks argmax of `crit` = log value − log C_l (log scale), or value / C_l (linear). Ties go to the lowest level.
- **`recommend`:** 'in_sample' is argmin of μ_T over the evaluated target points; 'global' is argmin over the cube, and keeps the in-sample point if that is better.
- **`BayesOptMF`:**
  - `tell(x, level, y, cost=None)` keeps raw y, NaN or inf allowed. `ask()` refits from scratch on transformed outputs, records fit and acquisition times and fit warnings, and returns `{'x', 'config', 'level', 'record'}`, or None when nothing is affordable.
  - A failed fit or selection falls back to a random point at the cheapest affordable level, and records `'fallback'`.
  - `ask(pending=...)` raises `NotImplementedError` (phase 6).
  - `save`/`load` use JSON. The model is refitted on load; `make_model` and `space` are passed again.
- **`run_bo_loop`** counts the initial design's cost by default. Its history has one record per decision plus a final record (a fit on all data, no decision). `evaluate(bo, model)` adds entries to each record.

## Synthetic study (phase 4)

**Benchmarks** (`harness/test_functions.py`, minimization; `F_STAR` holds each target's minimum, checked in `bo_test` P1):

| Problem | d | Levels (low → target) | Costs | N_init (cost) | Budget, all in |
|---|---|---|---|---|---|
| Perdikaris | 1 | `perdikaris_f1`, `perdikaris_f2` (quadratic, non-monotone link) | [1, 10] | [10, 4] (50) | 150 |
| Branin | 2 | `branin_l0/l1/l2`, mirroring `../R/branin rnamf-cokr.R`; the target is the standard Branin | [1, 3, 10] | [12, 6, 3] (60) | 160 |
| Hartmann-3 | 3 | `hartmann3_l0`, `hartmann3_l1` | [1, 10] | [15, 5] (65) | 215 |
| Hartmann-6 | 6 | `hartmann6_l0`, `hartmann6_l1` | [1, 10] | [30, 8] (110) | 310 |

- **The Hartmann low fidelities are ours, not from the literature:** f₀ = H(x; α ⊙ [1, 1, 1, 0.7]) + Σ(x_j − 0.5)².
  - Hartmann-3: correlation 0.97 overall, but Spearman 0.62 on the target's best 10%, and its argmin is in another basin. A proxy that misleads near the optimum.
  - Hartmann-6: correlation 0.89, argmin 0.04 from the target's. A helpful but imperfect proxy.
- **Park is not used for BO.** Its minimum is 0 at a corner (x₁ → 0, x₄ = 0), which makes it uninformative as an optimization test.

**Methods** (`harness/bo_experiment.py`). Every method is charged against the same total budget, initial design included.
- 'nl' and 'l' (non-linear and linear models, settings in `bo_experiments/bo_settings.py`), each with EI, LogEI and MF-LogEI.
- 'L=1 LogEI': the reference. The same surrogate with one level, target data only; it spends the low-fidelity design's cost on extra target evaluations.
- 'random': random search at the target.
- 'hyperband' (`harness/bo_baselines.py`): the levels as rungs, η = 3. In single mode a promotion is a new run.

Noise is 5% of sd(f_l), with one noise stream per replicate, recreated for every method.

**Metrics vs cost** (step functions, NaN before a method has spent its initial design):
- the regret f_T(x_rec) − f* of the in-sample and of the global recommendation (baselines: the best observed target y);
- the target RMSE on the test set.

**Paired comparison** against L=1 LogEI at half the budget and at the budget (`alm_experiment._paired_summary`).

**Execution:**
- Replicates run in parallel processes (`--workers`, default CPU count − 2, capped at 16). Each worker uses one BLAS thread and `n_jobs=1`.
- Each finished replicate is saved to `plots/<fn>_noisy/<out>/reps/rep<r>.pkl` and skipped when rerun with the same settings, so a stopped run resumes.
- Commands: `python -m bo_experiments.bo_noisy_<fn> [--reps N] [--workers K] [--out NAME] [--pilot]`. `--pilot` runs 2 replicates into `bo_pilot` (or into `--out` if given).
- `--models`, `--criteria`, `--baselines` override the defaults of `bo_settings.py`; they enter the settings signature, so use a new `--out`.
- Outputs: `bo_comparison.png`, `bo_paired.png`, `bo_levels.png`, `bo_results.npz`.

## Numerical notes (`bo/acq_math.py`)

- **`log_h`** follows Ament et al. (2023): direct for z > −1, and the erfcx form below it. But h/φ switches to its exact asymptotic series at z = −100, not at −1/√eps. The erfcx form loses about eps·z² relative accuracy, which spoiled the gradient far out (25% error near z = −6.7e7).
- **The gradient piece** Φ/h (`dlog_h`) is computed as a ratio, never as a difference of huge logs. Measured against mpmath at 80 digits from z = 3 to −1e9: `log_h` to 5e-16 relative, the ratio to 2.4e-12.

## Measurements (from `bo_test` and `m_min_study`; S = `n_samples`)

- **`m_min`** (10 designs, 5% noise):
  - at N_T ≤ 8, `m_min` ≥ 25 raises 95% coverage of the latent target (e.g. 0.47 → 0.85–0.91 at N_T = 3 in 2-D) and cuts mean z² by orders of magnitude;
  - 25–200 perform alike, and 100 is solid everywhere;
  - calibration is still not nominal (coverage 0.7–0.9, z² 2–10), but far better than a GPy GP on the same target data at N_T ≤ 5 (coverage 0.21–0.57);
  - "η at search bound" warnings are frequent (30–100% of fits) whatever `m_min` is.
- **η at search bound** (`bo_test` 3d, Park, 10 designs): every hit is at the **lower** bound, never the upper one. At level 0 they are mostly x₂ (8–9 of 10 fits), an input Park depends on only weakly. So it is ARD switching off nearly irrelevant inputs, which is harmless. The upper bound, which would signal a scaling problem, is never hit.
- **Optimizer vs a 4001-point grid** (1-D Perdikaris, every criterion and level): exact. The check (`bo_test` O2) still accepts a missed optimum at a level that would lose to the chosen level anyway, since that cannot change the decision.
- **Augmented EI and a non-monotone link.** On Perdikaris (f₁ ∝ f₀²), augmented EI does choose level 0 (5 of 10 evaluations in a short loop), because its α₁ is a local correlation.

## Gotchas

- **Agreement with `predict`.** `trajectory_moments_grad` and `mean_var_grad` reproduce `predict`'s formulas. If the model's variance formulas change, rerun `bo_test.py 1 2` and `al_experiments/active_test.py`.
- **Finite differences on log criteria.** Use a small step (1e-6) and stay within ~25 nats of the best value (`bo_test` G1). Analytic log EI has no numerical floor: it is accurate far into the tail.
- **Never pass a numpy Generator to `scipy.stats.qmc` engines; pass `space.int_seed(rng)`.** Given a Generator, SciPy 1.15's `Sobol` and `LatinHypercube` do not draw from its state: they spawn a child from its SeedSequence. Two generators with identical `.state` then give different points, and a restored state would not reproduce a decision; this broke save/load until fixed. `al/active_learning.py` passes generators directly, which is deterministic within one run, but would not survive a save and restore.
