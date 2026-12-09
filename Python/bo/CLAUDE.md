# CLAUDE.md: Bayesian optimization (`bo/`, `bo_experiments/`)

This file covers the multi-fidelity Bayesian optimization (BO) project built on `MF_RFF_bayes`. The model itself, the environment and the active-learning (AL) project are described in `Python/CLAUDE.md`. BO and AL are separate projects that share `model/`; `bo/` reuses one helper from `al/active_learning.py` (`candidate_set`, in `space.py`) and nothing else.

**Goal:** MF-RFF as the surrogate in multi-fidelity BO for hyperparameter optimization (HPO) of real models (LLMs, CNNs, GNNs), demonstrated on live training.

**Status (7 Dec 2026).** Stage P, replay on public learning curves, is done. On LCBench two gates fixed in advance failed (P4, P5): MF-RFF tied GP LogEI overall, won where the low fidelity is informative and tied or lost elsewhere. The held-out confirmation on TaskSet (P6) passed: `rff_ad2` (MF-RFF, MF-LogEI with α₁²) beat `gp_ei` on 92/100 tasks (one-sided p < 1e-4) and the same model with one level on 88/100. Next: live training, stages A–D. Roadmap stages are letters, so they do not clash with `bo_test.py`'s numbered phases.

**MF-LogEI** is the `mf_logei` criterion: log augmented EI, EI_T · α₁^p · α₂ (see **Method**).

## Stage P: replay on public learning curves (done, Dec 2026)

**Protocol shared by P3–P6** (`harness/replay.py`; driver `bo_experiments/lcbench_bo.py`, `--bench lcbench` or `taskset`):
- An evaluation at level l looks up levels 0..l of the stored curve and is charged c_l once (prefix mode). A promotion restarts the run and is charged c_l in full, the same for every arm; no continuation from checkpoints. No (configuration, level) pair is evaluated twice. BO overhead is not charged.
- Objective: the final validation loss or error, through one shared log transform. Model arms recommend in-sample (argmin of μ_T over the evaluated target points), the others the best observed target value. Regret is the recommendation's final validation value minus the pool's best; its test value is kept. Model arms also record a pool-wide recommendation (the best predicted final value over the whole pool, trained or not: `regret_pool`, `test_pool`, `index_pool`), as a diagnostic only.
- Two levels with a cost ratio of about 1/10; budget 30 full runs; initial design 8 full + 32 low-level runs (11 full for the target-only arms), shared per replicate; 10 paired replicates per dataset.
- Statistics: per dataset the mean over replicates, then paired Wilcoxon tests across datasets. Each gate is one test fixed before its run; every other test is two-sided and uncorrected, a lead rather than a result. Since Dec 2026 a gate is computed only on its registered design (`lcbench_bo.gate_input_problems`): every dataset of the benchmark, all its primary arms and the reference, replicates 0–9 in every cell, no duplicates, a finite regret in every run; otherwise `--summary` prints "NOT EVALUATED" with the problems. The Holm family is the registered primary arms, never only those present. The saved P4–P6 results pass these checks, and their summaries are unchanged.
- Hyperband-family arms recommend, before their first target evaluation, the best configuration at the highest rung reached. Its final value was recorded as regret although it was never trained fully (42,000 LCBench and 39,000 TaskSet records, all before 210 epochs, so nothing at half budget or at the budget). Records now carry `paid` (False there), and `lcbench_bo.at_cost` skips unpaid records; results saved without `paid` count every record as paid.
- One JSON per (dataset, replicate, arm), so runs resume; `--summary` prints the gates and the paired tests. Since Dec 2026 each JSON is written atomically and holds `settings` (`lcbench_bo.job_settings`: bench, arm, budget, levels, transform, design sizes, seed rule, MF-RFF settings) and `commit`; resuming with other settings stops with `SettingsMismatch` (files without `settings`, i.e. P4–P6, are accepted). Model arms' `info.final_fallback` holds the error of a failed final fit (None otherwise). Numbers beyond `--summary`'s output came from post hoc scripts that are not in the repo.

**Arms** (`lcbench_bo.ARMS`, `ARM_RFF`; every MF-RFF arm is `BayesOptMF` in pool mode with `BAYES_BO`):

| Arm | Surrogate and criterion |
|---|---|
| `rff_mf_ei` | MF-RFF, linear link, L = 2, MF-LogEI with α₁ |
| `rff_ad2` | as `rff_mf_ei`, with α₁² (`alpha1_power=2`) |
| `rff_mfkg` | MF-RFF with the pool MFKG |
| `rff_l1` | MF-RFF with one level (target data only), LogEI |
| `gp_ei` | BoTorch `SingleTaskGP` + qLogNEI, target only: the single-fidelity reference |
| `gp_mfkg` | BoTorch `SingleTaskMultiFidelityGP` with the pool MFKG |
| `bohb`, `dehb`, `hb4`, `hb2`, `random` | model-free, no initial design; `bohb`, `dehb`, `hb4` on rungs {2, 6, 17, final}, `hb2` on {low, final} |
| `rff_ad3`, `rff_mf3` | L = 3 versions of `rff_ad2` and `rff_mf_ei` (in the code; dropped in P5) |

**P1, LCBench and its fidelity (no model).**
- LCBench (Zimmer, Lindauer and Hutter, 2021): 35 OpenML tabular datasets, each with 2000 random MLP configurations (Auto-PyTorch) trained once for 50 epochs, with validation and test metrics and run time per epoch. One seed per configuration, so seed noise cannot be measured. 7 numeric hyperparameters: learning rate, momentum, weight decay and dropout (floats); batch size, number of layers and maximum units (integers). The raw JSON (`data_2k_lw`, figshare) stays outside the repo; `Data/lcbench/` holds one array per dataset.
- Objective: validation error at epoch 50 (curve index 51; index 0 is untrained). Median over the 35 datasets of the Spearman correlation of epoch e with epoch 50:

  | Epoch e | Cost vs full run | All configurations | Best 10% | Overlap of the best 10% |
  |---|---|---|---|---|
  | 5 | 0.10 | 0.87 | 0.35 | 57% |
  | 17 | 0.33 | 0.96 | 0.72 | 81% |

  Datasets vary widely: at e = 5 the best-10% Spearman is ≤ 0.15 on 13 datasets and ≥ 0.5 on 16.
- Decided: L = 2 with epochs {5, 51}, cost counted in epochs (budget 1530). All 35 datasets, split in advance by the best-10% Spearman at e = 5 (ρ_top) into *informative* (≥ 0.3, 18 datasets) and *uninformative* (17); the groups are in `Data/lcbench/fidelity.json`.

**P2, surrogate test (no BO loop; `lcbench_surrogate.py`).** MF-RFF (linear and non-linear links), `SingleTaskMultiFidelityGP` and target-only `SingleTaskGP`, fitted on 700 BO-shaped, equal-cost subsets (35 datasets × 2 sizes × 10; small: 8 full curves + 32 at e = 5, large: 16 + 64) and scored on held-out configurations (RMSE, Spearman, regret, NLL, CRPS, 90% coverage), especially the best ones.
- With maximum-likelihood tuning and `m_min=100`, MF-RFF was overconfident (coverage 0.72–0.78, MF GP 0.86): at small N, ML switches inputs off.
- Settings only (`--variant`): a nugget floor, Matérn 5/2, more restarts or a narrow upper bandwidth bound did not fix calibration. `gp_box` (log10 η restricted to the 90% range of BoTorch's Gamma(3, 6) length-scale prior) did, which led to the length-scale hyperprior `bandwidth_prior` (`docs/hyperprior_design.pdf`).
- Gamma(3, 6) alone fixed coverage (0.85–0.88) but worsened the mean (CRPS, rmse_top): at these N the likelihood is nearly flat, so the prior's mode decides. BoTorch's LogNormal prior gave the best mean and poor coverage. **Gamma(3, 6) with `m_min=300` (`prior_gamma_m300`) passed the design doc's criteria for the linear L = 2 model:** CRPS 0.107/0.099 (small/large), coverage 0.88/0.88, no input at a bound, regret tied with the MF GP (18/35, 15/35). The MF GP still wins on CRPS (linear better on 5/35 and 4/35 datasets). The gap is in the global mean (rmse_all worse on 33–34/35), not in the spread or the best 10%, so a prior on λ or leave-one-out tuning of λ would not close it (deferred). Matérn 5/2 with the same prior is worse: the Gaussian kernel stays.
- The non-linear link keeps a poor mean under the Gamma prior, and no dataset group favors it. Its best setting is `prior_lognormal_matern52_m300` (CRPS 0.119/0.097, coverage 0.84/0.82, about 18 s per fit).
- **Decided for P4–P6 (approved):** the linear L = 2 link; `bandwidth_prior='gamma'` and `m_min=300` in `BAYES_BO`. `lcbench_surrogate.py` keeps the earlier settings frozen as its base, so P2 stays reproducible.

**P3, replay code and pilots.**
- Pool mode in `bo/loop.py` (see **Method**) with gradient-free moments (`model.trajectory_moments`, an approved model change; `grad=False` in the criteria gives identical values): 2000 candidates take 0.24 s instead of 80 s.
- **Pool MFKG** (`replay.discrete_kg`, `_kg_select`): the multi-fidelity knowledge gradient of Wu et al. (2019) with the inner maximum over the finite pool, i.e. the discrete KG of Frazier, Powell and Dayanik (2009). KG(x, l) = E[max_i μ⁺_T(x_i)] − max_i μ_T(x_i), with μ⁺ linear in the standardized observation Z, computed exactly from the upper envelope of the lines a_i + b_i Z (lines dominated by the current best on |Z| ≤ 10 are dropped). The choice is argmax over unseen pairs of KG / cost[l]; only the observation at level l enters, not the free lower levels of a prefix run (which trace-aware KG would use).
  - GP inputs: the exact posterior covariances; bo_test Q5 matches BoTorch's `fantasize` Monte Carlo KG.
  - MF-RFF inputs (`rff_kg_inputs`): a = −mean_T and covariances from the centred coupled draws of `trajectory_moments`, with Var y_l = Var_s Z_l + mean σ²_l: Gaussian conditioning on the draws, as in ALC, with Monte Carlo error from S. An exact MF-RFF KG (closed form at the target through per-trajectory cross-leverages and a Student-t mixture; a 1-D quadrature with rank-one updates for a level-0 observation) needs new model methods: deferred until `rff_mfkg` proves worth it (approval required).
- **BOHB** reimplements hpbandster's KDE config generator with its defaults (the best 15% as the good set, 64 samples per proposal, bandwidth factor 3, minimum bandwidth 1e-3, a third of proposals random, at least d + 1 points per model, normal-reference bandwidths, the highest rung with a model); hpbandster itself needs `netifaces` compiled from source. **DEHB** uses the `dehb` 0.1.2 package through ask/tell (min_fidelity 51/27 maps its grid {1.9, 5.7, 17, 51} onto the rungs). Each proposal goes to the nearest configuration (Euclidean, unit cube) not yet seen at that rung or above; DEHB binds each of its configuration IDs to one pool row, so a promotion evaluates the row DEHB ranked (since Dec 2026, see P4).
- **GP MF-LogEI collapsed in the first pilot:** BoTorch's MF GP with augmented EI spent every decision after the initial design at epoch 5 (192 of 192), because its α₁ and α₂ stay near 1 at unseen configurations, so a 10× cheaper evaluation always wins. It was replaced by `gp_mfkg`, which nearly collapses too (95–98% of decisions at epoch 5) with no better pool-wide regret: the acquisition is the problem, not the recommendation rule. `gp_mfkg` is also the slowest arm (9–23 min per run on LCBench).
- For scale: LCBench's recorded training time has a median of about 12 s for 5 epochs and 126 s for 51. On adult the overhead of the MF arms is about 9–13% (MF-RFF) and 21–33% (MF GP) of the training time of a full budget.

**P4, replayed BO on LCBench (6 Dec 2026; `Data/lcbench/bo/main/`, summary `Python/p4_summary.txt`): gate not passed.**
- 10 arms (all but `rff_ad2` and the L = 3 arms) × 35 datasets × 10 replicates = 3500 runs on Unity (`cluster/p4.sbatch`).
- **Gate** (fixed before the run): `rff_mf_ei` or `rff_mfkg` beats `gp_ei` on final in-sample regret, one-sided paired Wilcoxon over the 35 datasets, Holm-corrected over the two tests. rff_mf_ei is better on 19/35 (p 0.22, Holm 0.44), rff_mfkg on 14/35 (p 0.76). A tie, not a near miss: the Hodges–Lehmann shift of rff_mf_ei − gp_ei is −0.0004 against median regrets of 0.0033 and 0.0045.
- **All arms** (median over datasets of the mean regret; mean rank among the 10, 1 = best):

  | Arm | regret, half budget | regret, budget | rank, half | rank, budget | informative, budget | uninformative, budget |
  |---|---|---|---|---|---|---|
  | rff_mf_ei | 0.0233 | 0.0033 | 6.3 | 3.5 | 0.0012 | 0.0074 |
  | rff_mfkg | 0.0163 | 0.0047 | 5.4 | 3.9 | 0.0025 | 0.0081 |
  | rff_l1 | 0.0208 | 0.0064 | 6.1 | 4.0 | 0.0065 | 0.0064 |
  | gp_mfkg | 0.0247 | 0.0081 | 7.6 | 6.0 | 0.0032 | 0.0115 |
  | gp_ei | 0.0165 | 0.0045 | 4.1 | 3.3 | 0.0017 | 0.0067 |
  | random | 0.0242 | 0.0162 | 7.9 | 8.6 | 0.0224 | 0.0141 |
  | hb2 | 0.0249 | 0.0172 | 6.6 | 7.8 | 0.0247 | 0.0131 |
  | hb4 | 0.0208 | 0.0107 | 4.7 | 6.4 | 0.0135 | 0.0106 |
  | bohb | 0.0136 | 0.0073 | 2.8 | 4.7 | 0.0057 | 0.0116 |
  | dehb | 0.0156 | 0.0112 | 3.4 | 6.9 | 0.0118 | 0.0112 |

  DEHB was rerun on 8 Dec 2026 (350 runs, locally): its adapter remapped every ask to the nearest unseen row, so a promoted DEHB configuration could land on a different row than the one DEHB had ranked (347 of 350 runs changed). The old runs are in `Data/lcbench/bo/archive_dehb_nearest_remap_p4/` (dehb row 0.0158 / 0.0108, ranks 3.9 / 7.2, informative 0.0150, uninformative 0.0107). The rerun moved other arms' ranks by at most 0.2, changed no gate, and left the conclusions below as they were; `Python/p4_summary.txt` still shows the old DEHB numbers.

- **The groups explain the tie.** Informative: rff_mf_ei beats gp_ei on 14/18 (one-sided p 0.003) and is the best arm (mean rank 1.8). Uninformative: it loses to gp_ei (5/17), and single fidelity is best. Over the 35 datasets, log(regret of rff_mf_ei / rff_l1) correlates with ρ_top at Spearman −0.79. The groups also split the datasets by size (median 66k instances vs 3k).
- **Multi-fidelity vs single fidelity, same surrogate:** rff_mf_ei beats rff_l1 on 21/35 (p 0.046; informative 17/18, p < 0.001; test error 26/35, p 0.001), the project's first significant multi-fidelity gain at equal cost. But rff_l1 is weaker than gp_ei (12/35, p 0.019), and the GP gains from multi-fidelity in no group (gp_mfkg vs gp_ei 11/35, p 0.011).
- **The level choice did not adapt:** rff_mf_ei's epoch-5 share of decisions was 0.71–0.96 per dataset, uncorrelated with ρ_top (Spearman +0.15); it trains about 19 configurations fully, against 30 for the target-only arms.
- **rff_mfkg vs gp_mfkg** (same criterion): MF-RFF wins 26/35 (p 0.006), mostly through the final pick: the MF GP's in-sample recommendation is worse than its best observed configuration in 33% of runs, MF-RFF's in 1–3%.
- **Model-free arms:** at the budget every MF-RFF arm, rff_l1 included, beats every model-free arm (BOHB on 23–24/35, the others on 27–33/35). At half budget BOHB is the best arm (rank 2.8): it has no initial design, while the MF arms' design costs 568 epochs. BOHB beats DEHB and Hyperband at the budget.
- Test error: between the top arms the paired differences are ≤ 0.002 and not significant.

**P5, an adaptive level choice with α₁² (7 Dec 2026; `Data/lcbench/bo/main/*_rff_ad2.json`, summary `Python/p5_summary.txt`): gate not passed.**
- **Why P4's choice did not adapt** (8 P4 jobs rerun with identical decisions): in pool mode epoch 5 beats epoch 51 when [Δ log EI_T of the two best candidates] + log α₁ + [Δ log α₂] + log(51/5) > 0. α₁ does adapt (lower on the uninformative datasets, lowest among the best-EI configurations), but the cost term log(51/5) = 2.32 outweighs it: in 76% of decisions epoch 5 won although its best EI was lower.
- **Rule:** α₁² instead of α₁ (`alpha1_power=2`, arm `rff_ad2`). α₁² is the share of the target's variance explained by the level, so a weakly correlated level pays twice in the log score.
- **L = 3 dropped** after a dev run (`Data/lcbench/bo/p5_dev/`): `rff_ad3` and `rff_mf3` almost never train fully (0–4 full runs; rff_mf3 on adult ends with the initial design's best, like gp_mfkg). Augmented EI scores every level with the same EI_T(x), so a well-correlated middle level wins whenever α₁^p α₂(17) / α₂(51) > 17/51, and nothing in the score says that only a full run makes x recommendable. Three levels need a different level choice first (e.g. charging a low-fidelity evaluation part of the full run it still needs, or continuing promotions from checkpoints).
- **Gate** (fixed before the run): rff_ad2 beats gp_ei, one-sided paired Wilcoxon over the 35 datasets, α = 0.05. **20/35, p 0.068** (Hodges–Lehmann −0.0005 against median regrets of 0.0028 and 0.0045); without the 4 development datasets 18/31, p 0.063 (sensitivity check only).
- **The level choice adapts, partly** (medians over datasets, after the initial design):

  | | P4 rff_mf_ei (α₁) | P5 rff_ad2 (α₁²) |
  |---|---|---|
  | epoch-5 share of decisions, informative / uninformative | 0.86 / 0.86 | 0.78 / 0.69 |
  | Spearman of the share with ρ_top | +0.15 (p 0.39) | +0.34 (p 0.04) |
  | epochs spent at epoch 5 | 374 | 246 |
  | full runs | 11.5 | 14.0 |

- **rff_ad2 at the budget** (better on k datasets; two-sided p):

  | Comparison | All | Informative | Uninformative |
  |---|---|---|---|
  | rff_ad2 vs gp_ei | 20/35, p 0.14 | 14/18, p 0.002 | 6/17, p 0.68 |
  | rff_ad2 vs rff_mf_ei | 20/35, p 0.25 | 7/18, p 0.57 | 13/17, p 0.040 |
  | rff_ad2 vs rff_l1 | 25/35, p 0.005 | 17/18, p < 0.001 | 8/17, p 0.64 |
  | rff_ad2 vs rff_mfkg | 23/35, p 0.006 | 12/18, p 0.006 | 11/17, p 0.33 |
  | rff_ad2 vs bohb | 25/35, p < 0.001 | 15/18, p < 0.001 | 10/17, p 0.10 |

  rff_ad2 has the best mean rank of the 11 arms at the budget (3.5; gp_ei 3.8, rff_mf_ei 4.1). Its median regret falls below gp_ei's from about 720 epochs (rff_mf_ei: about 1350). With an uninformative fidelity it ties its own single-fidelity version, which ties gp_ei.
- **Reading:** the informative-group gain repeated (14/18 in P4 and P5), but on the same datasets and initial designs, so it is not an independent replication. The groups come from all 2000 full curves, which a real HPO run never has: "use MF only where the fidelity is informative" is a rule only if the method detects it during the run, and α₁² gets partway. More level-choice changes tested on these 35 datasets would make a later pass less credible, hence a held-out benchmark (P6).

**P6, held-out confirmation on TaskSet (7 Dec 2026; `Data/taskset/bo/main/`, summary `Python/p6_summary.txt`): gate passed.** The protocol was fixed before any task screening or BO run; the study ran once, and nothing was changed after seeing results.
- **Data.** TaskSet (Metz et al. 2020): 1,000 Adam8p configurations per task (the same on every task; 8 continuous hyperparameters: learning rate, β₁, β₂, ε, L1, L2, linear and exponential decay), each trained for 10,000 steps with 5 seeds; losses on 4 splits (train, valid1, valid2, test) every 200 steps (51 points). Public bucket `gresearch`: `task_set_data/<task>/adam8p_wide_grid_1k_10000_replica5.npz`; hyperparameters from google-research's `task_set/optimizers/configs/adam8p_wide_grid.json`. The step count is fixed per run (its learning-rate decay depends on the step), so a fidelity is a prefix of the same run. Unit cube: log10 of learning rate, 1 − β₁, 1 − β₂, ε, L1, L2 and the two decays, each scaled to [0, 1] by its range over the 1,000 configurations.
- **Tasks.** Families `mlp`, `conv_pooling`, `conv_fc`, `char_rnn_language_model`, `word_rnn_language_model`, `rnn_text_classification` (hand-designed tasks excluded), in a fixed order (sorted by name, shuffled with `numpy.random.default_rng(0)`; `conv_fc_family_seed0` excluded: it was opened to check the format). Eligible on seed 0: every finite valid1 and test loss positive, and at least 5% of the configurations ending below 0.9 × the initial loss. The first 100 eligible tasks were taken (122 screened, 22 rejected, all by the 5% rule): char RNN LM 27, RNN text classification 17, word RNN LM 16, MLP 16, conv_fc 12, conv_pooling 12; by P1's split at step 1,000, 80 informative and 20 uninformative. `Data/taskset/` (100 task files + `tasks.json`) is 158 MB.
- **Objective.** Valid1 loss at step 10,000 of seed 0; test loss of seed 0 as the test metric. NaN, inf and values above the initial loss are replaced by the initial loss, which also caps the log transform. The **initial loss** (`taskset.initial_loss`) is the median step-0 loss of seed 0 over all 1,000 configurations, a constant of the pool computed before any run, including configurations an arm never evaluates; it is not each run's own starting loss. Step-0 losses differ between configurations (over the 100 tasks, (max − min) / median has median 0.41 and (q90 − q10) / median 0.14), so a run that starts above the median is capped even where it has not diverged: at steps 1,000 / 10,000 a median of 28% / 22% of a task's configurations are capped (NaN, inf or above the cap; up to 47% / 44%). The effect of this choice on the rankings was not measured: a rerun with a cap per run, taken from information an arm has paid for, was considered and not run. Levels at steps 1,000 and 10,000 (curve indices 5 and 50, cost ratio 1/10, fixed without looking at the data); budget 30 full runs (`BUDGET_TS` = 1500 curve-index units).
- **Arms.** `rff_ad2` (primary) and `gp_ei` (reference); reported, not gated: `rff_l1`, `rff_mf_ei`, `bohb`, `random` (`TASKSET_ARMS`).
- **Gate:** rff_ad2 has lower final **log regret** (log of the recommendation's valid1 loss − log of the pool's best) than gp_ei: mean over replicates per task, paired one-sided Wilcoxon, α = 0.05. Log regret replaced the planned normalization (loss − best) / (initial − best) after the screen and before any BO run: some tasks start at enormous losses (initial / best up to 3.4e7), where every arm's normalized regret is about 0. Each JSON keeps the raw regret, `best`, `scale` and `scale_mean`.
- **Result:** 1000 array tasks on Unity (`cluster/p6.sbatch`), all completed. rff_ad2 beats gp_ei on **92/100** tasks, p < 1e-4: **PASS**. Normalized regret and raw loss agree (92/100), as does regret on the 5-seed mean (85/100). Median time per run on the cluster: rff_ad2 177 s (max 928), rff_mf_ei 232 s, gp_ei 14 s, rff_l1 8 s.
  - **Median over tasks of the mean log regret** (0.016 ≈ 1.6% above the best loss):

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
  - The reference is sound: gp_ei beats random on 91/100 and ties rff_l1, a different single-fidelity model (52/100). Capped (diverged) runs do not explain the gap: above the median share of capped configurations rff_ad2 beats gp_ei 47/50, below it 45/50.
  - The gain is the multi-fidelity model: the same MF-RFF with one level loses to rff_ad2 on 88/100 and to rff_mf_ei on 82/100. rff_ad2 vs gp_ei by family: char RNN LM 27/27, word RNN LM 16/16, conv_pooling 12/12, RNN text classification 15/17, conv_fc 10/12, MLP 12/16.
  - It is not validation overfitting: on the seed-0 test loss of the recommendation rff_ad2 beats gp_ei on 87/100 (p 5e-13), on the 5-seed mean on 85/100.
  - Over the budget: the MF arms start behind (their initial design spends 32 runs at step 1,000), pass gp_ei by half the budget and keep widening the gap. Median log regret at 600/900/1200/1500 units: rff_ad2 0.336/0.052/0.022/0.016, gp_ei 0.226/0.122/0.067/0.046. BOHB, which has no initial design, is best until about 1,000 units.
  - α₁²: at the budget it equals rff_mf_ei on the informative tasks and beats it on the uninformative ones (16/20, p 0.02), where rff_mf_ei trains 8.3 configurations fully and rff_ad2 11.1; it also gets there sooner (82/100 at half budget). Its step-1,000 share no longer follows the fidelity (0.84 informative vs 0.85 uninformative; rff_mf_ei 0.88 vs 0.92).
  - The margin exceeds LCBench's because 80% of the tasks have an informative low fidelity (LCBench 18/35); the uninformative groups differ more (rff_ad2 vs gp_ei 15/20 vs 6/17).
  - Weak spots: rff_ad2 loses to gp_ei on 8 tasks (4 MLP, 2 conv_fc, 2 RNN text classification; 5 of them uninformative), and on the uninformative tasks it only ties BOHB (10/20).
  - Limits: replay on stored curves with one seed per configuration (the 5-seed check agrees) and small models; the levels were fixed in advance, not tuned.

**Lessons for live training.**
- The multi-fidelity gain needs an informative low fidelity, and it tracks how well the low level ranks the best configurations (ρ_top; Spearman −0.78 to −0.79 with the gain over rff_l1 on LCBench). Measure that before committing to a fidelity (B1).
- With an uninformative fidelity, MF-RFF falls back to roughly its single-fidelity version; α₁² (rff_ad2) trains more configurations fully there than α₁ (rff_mf_ei).
- The model drives the gain: MF-RFF with one level loses to the two-level model, and on LCBench target-only MF-RFF was weaker than the target-only GP.
- BOHB leads early because it has no initial design: until about two thirds of the TaskSet budget and at half the LCBench budget. Report regret over the whole budget, not only at its end.
- Recommend in-sample: the pool-wide pick may never have been trained fully, and only model arms have it.
- GP MF-LogEI collapses, and gp_mfkg nearly does: neither is a useful multi-fidelity GP reference.
- Two levels only: three levels need a different level choice (P5).

## Live training (stages A–D, next)

The live arms are those of stage P. The two MF-RFF arms are primary and always run together: `rff_ad2` (MF-LogEI with α₁², the P6 winner and the most important arm) and `rff_mf_ei` (MF-LogEI with α₁). The references are `gp_ei` (single fidelity), `gp_mfkg` (multi-fidelity GP), BOHB, `hb2` and `hb4`, plus random search and `rff_l1` in the replay of B3. `rff_mfkg` and DEHB are left out (decided 2026-12-09).

**Stage A: scope and compute (decisions only)**
- Hardware (decided): the live training runs on Unity GPUs; the laptop's RTX 5070 Ti is for development and timing only. The `mfrff_gpu` env (`Python/CLAUDE.md`) needs a build on Unity under `/work`. Unity (checked 2026-12-09), all partitions open to our account, 5-day walltime, 1-hour default (always set `-t`):
  - `gpu` (64 GPUs per group) and `gpu-preempt` (64 per group; jobs can be killed after 2 h): mostly old cards. Usable: 2080 Ti (11 GB, about 100 + 320 more on preempt), V100, L4, A16, A4000. TITAN X, M40 and 1080 Ti are probably too old for current PyTorch CUDA 12.8 builds (to confirm in A0). Turing and Volta have no bf16.
  - `gpu-highvram` and `gpu-preempt-highvram` (16 GPUs per group, 8 per user, per the docs): A100 (about 40 + 140 on preempt), L40S (36 + 68), A40, H100, RTX 8000.
  - Plan: one GPU type per task, pinned with `--constraint` for every arm and replicate, so GPU times are comparable (e.g. 2080 Ti for the GNN and CNN, L40S or A100 for the GPT). Short collection jobs go on the preempt partitions; long stage D loops on the non-preempt ones or with checkpoint and resume. Stage D with 7 arms × 5 replicates × 30 full trainings is about 1050 full trainings per task, plus stage B's, so pick tasks whose full run takes minutes.
- One task per family, cheapest first: a GNN (node classification), a CNN (ResNet or WRN on CIFAR), an LLM (decided: a small GPT trained from scratch on TinyStories, on a fixed token budget; not LoRA).
- Search spaces: 4–7 numeric optimizer and regularization hyperparameters, so the cost of a level does not depend on the configuration. `SearchSpace` has no categorical type; categorical hyperparameters are deferred.
- Candidate fidelities: epoch or token prefixes (free with every full run, as in stage P), short runs with their own compressed schedule, data subsets, model width (a natural test of the non-linear link).

**Stage B: train once with full curves (no BO loop)**
- Per task: 100–200 Sobol configurations to the full budget, the metric logged at every evaluation (about 1000 configurations where runs are cheap enough for B3); about 20 of them with 3 seeds, to measure seed noise; short-schedule runs if that fidelity is a candidate. Needs a training script and a logger per task, none of the BO code.
- **B1, fidelity choice:** P1's statistic, the rank correlation of each candidate fidelity with the final metric among the best configurations; it sets the fidelity and the cost ratio. No model.
- **B2, surrogate test:** as P2 (`lcbench_surrogate.py`): MF-RFF (linear and non-linear), `SingleTaskMultiFidelityGP` and a target-only `SingleTaskGP`, fitted on many random subsets; accuracy and calibration of the final metric on held-out configurations, especially the best ones. Picks the MF-RFF link.
- **B3, replayed BO** over the collected configurations with the replay harness (P3), costs per level from the GPU time measured in stage B: arms `rff_ad2`, `rff_mf_ei`, `gp_ei`, `gp_mfkg`, BOHB, `hb2`, `hb4`, random search and `rff_l1` (free in replay); many paired replicates; regret against the best configuration in the pool. The pool must be much larger than the budget: realistic for the GNN and maybe the CNN, not the LLM.
- **Gate** (fixed before the run, as in P4): `rff_ad2` or `rff_mf_ei` beats `gp_ei` on final regret, one-sided paired Wilcoxon over the replicates, Holm-corrected over the two tests. If neither passes, fix the fidelity or the criterion before going further.

**Stage C: live code (after B3's gate, before stage D)**
- A training runner: configuration + level → learning curve and measured GPU time; failures and resuming. Diverged runs already have the output-transform cap, and `save`/`load` exist.
- Prefix observations in the live loop: `run_bo_loop` already records levels 0..l at the cost of level l in 'prefix' mode, over the continuous search space.
- The baselines on the live runner: `gp_ei` over the continuous space (a BoTorch GP LogEI loop, `run_gp_loop` in `harness/bo_gp.py`, is at commit 3ccf1ee and can be restored as a starting point); `gp_mfkg` over the continuous space (BoTorch's multi-fidelity knowledge gradient on `SingleTaskMultiFidelityGP`; the existing MFKG is pool-only); BOHB, `hb2` and `hb4` proposing configurations directly instead of picking from a pool.
- Continuation from checkpoints (freeze–thaw), if B3 shows BOHB gaining from continuing runs.
- No `ask(pending=...)` needed: one sequential BO loop per GPU, parallel across arms and replicates.

**Stage D: closed-loop live BO (the demonstration)**
- GNN → CNN → LLM. Arms: `rff_ad2` and `rff_mf_ei` (link chosen in B2), `gp_ei`, `gp_mfkg`, BOHB, `hb2`, `hb4`. If the LLM's compute must be cut, cut its replicates or reference arms first, never the two primary arms. 3–5 paired replicates (same initial design and seeds).
- Outcome: retrain each final in-sample recommendation with 3–5 fresh seeds; report the test metric against GPU-hours at equal compute.
- Expect demonstrations, not significance: the statistical claims come from stage P and B3.

**Not used:** NARGP and KO as surrogates; MF-RFF with L = 1 as a live arm (it stays in the B3 replay, where it costs nothing); GP MF-LogEI and gp_mfkg (P3); three levels (P5).

## Method

**Settled choices**
- **Minimization** of a transformed objective (validation loss). The target is level T = L − 1.
- **Fidelity:** prefix mode, as in stage P: an evaluation at level l records levels 0..l at the cost of level l. L = 2 with a cost ratio of about 10. `run_costs` also has 'single' (each level an independent run) and 'nested' (cumulative cost, the AL convention).
- **Evaluations:** one at a time.
- **Model settings** (`bo_experiments/bo_settings.BAYES_BO`, set after P2, approved): `n_restarts=5`, S = `n_samples=500`, `tune_nugget=True`, `nugget_bounds=(-8, 0)`, generic bandwidth boxes (`eta_bounds=None, eta_bounds_f=None`), `m_min=300`, `bandwidth_prior='gamma'` (Gamma(3, 6) on the input length-scales, MAP tuning), Gaussian kernel, linear link.
- **Output transform:** one shared log of the loss for all levels. Outputs above a cap (and NaN, inf) are set to the cap and flagged: in stage P the cap is 1 (an error rate) on LCBench and the initial loss on TaskSet (the median step-0 loss over the pool, see P6), so on TaskSet it also catches runs that start above the median, not only diverged ones.
- **Dual form only** (p > N), as in the model.

**Acquisition (`bo/acquisition.py`)**
- Values are **per evaluation, not divided by the cost**. The level choice divides by the run cost C_l (`run_costs`), or subtracts log C_l on the log scale, as AL does.
- `y_star` is in the model's output units (with ȳ_T); the functions subtract `y_mean` themselves. Log values that are not finite become `LOG_FLOOR` (−1e6) with zero gradient.
- The predictive of f_T(x) is an equal-weight mixture over the S trajectories. Given trajectory s it is Student-t with ν = N_T + 2a degrees of freedom, location μ_s and variance c_s H_s. All moments come from one `model.trajectory_moments_grad(X, level=T)` call, or `trajectory_moments` (same values, no gradients) in pool mode; `mo=` passes a precomputed result.
- **`ei_target(model, X, y_star, log=False, mo=None, grad=True)`:** EI = mean_s EI_s with exact Student-t components (`acq_math.mixture_ei`, `mixture_log_ei`). The log Student-t EI is stable (`log_h_t`): its cancellation costs only about log₁₀ ν digits, and nothing underflows.
- **`mf_ei(model, X, level, y_star, log=True, mo=None, grad=True, alpha1_power=1.0)`:** augmented EI (Huang et al. 2006), EI_T · α₁^p · α₂.
  - α₁ = |Corr(f_T(x), f_l(x))|, from the coupled draws; α₁ = 1 at l = T. It is a local correlation.
  - p = `alpha1_power`: 1 (default, `rff_mf_ei`) is Huang's criterion; 2 is the P5 rule (`rff_ad2`). `bo_select`, `_select_pool` and `_criterion` pass it through, so `BayesOptMF(..., select_kw={'alpha1_power': 2.0})` and `replay.run_rff(..., select_kw=...)` use it.
  - α₂ = 1 − σ̄_l/√(Var_s Z_l(x) + σ̄_l²), with σ̄_l² the mean of `sig2_draws[l]`.
  - Huang's c_T/c_l factor is the cost division in the level choice.
- **`incumbent(model, X_T, kappa=1.0)`:** Huang's effective best. x** = argmin over X_T of μ_T + κ sd_T, and y* = μ_T(x**). The best observed y is never used, since it is optimistic under noise.
- **`run_costs(costs, mode)`:** 'single' c_l, 'nested' cumulative C_l, 'prefix' c_l; `observed_levels(level, mode)` gives the levels each mode observes.

**Search space, optimizer and loop (`space.py`, `optimize.py`, `loop.py`)**
- **Coordinates.** The model and the optimizer work on [0, 1]^d. `SearchSpace` maps unit coordinates to values, one parameter per coordinate. Integers and powers are handled by relaxation: optimize on the cube, then `snap` and rescore the floor/ceil `neighbors` (every combination up to 64, else one-coordinate flips). Oracles in `run_bo_loop` receive values (`space.from_unit`), not unit coordinates.
- **Criteria** (`loop.CRITERIA`): 'ei' and 'logei' are target-only (low fidelities enter only through the initial design); 'mf_ei' and 'mf_logei' (augmented EI) choose the level. 'ei' and 'mf_ei' are optimized on the **linear** scale, the others on the log scale. On the linear scale `optimize_acqf` divides by the largest |pool value|, which leaves the argmax unchanged; a pool that is all zeros stays zero, plain EI's known weakness.
- **`bo_select`, continuous mode**, for one decision:
  1. Computes the incumbent (κ = 1) and the in-sample recommendation.
  2. Builds one pool: Sobol points plus 64 perturbations around each of those two points.
  3. Computes `trajectory_moments` on the pool once (values only, no gradients), shared by every level; the L-BFGS-B runs compute their own gradients.
  4. Optimizes each allowed level.
  5. Picks argmax of `crit` = log value − log C_l (log scale), or value / C_l (linear). Ties go to the lowest level.
- **Pool mode** (stage P): `bo_select(..., candidates, cand_mask)` scores every allowed (candidate, level) pair exactly and returns the candidate's `index`; the level whose best candidate has the largest log value − log C_l wins (`_select_pool`). `candidate_mask(seen, mode)` gives the pairs worth evaluating: in prefix mode, levels above every observed one. `BayesOptMF(..., candidates=)` tracks `cand_seen`, and `tell(..., index=i)` records candidate i.
- **`recommend`:** 'in_sample' is argmin of μ_T over the evaluated target points; 'global' is argmin over the cube, and keeps the in-sample point if that is better.
- **`BayesOptMF`:**
  - `tell(x, level, y, cost=None)` keeps raw y, NaN or inf allowed. `ask()` refits from scratch on transformed outputs, records fit and acquisition times and fit warnings, and returns `{'x', 'config', 'level', 'record'}`, or None when nothing is affordable.
  - A failed fit or selection falls back to a random point at the cheapest affordable level, and records `'fallback'`.
  - `ask(pending=...)` raises `NotImplementedError`.
  - `save`/`load` use JSON. The model is refitted on load; `make_model` and `space` are passed again.
- **`run_bo_loop`** counts the initial design's cost by default. In 'prefix' mode a point listed at level l is one run: levels 0..l are recorded (missing lower values from the oracles) and charged c_l once, as in the loop. Its history has one record per decision plus a final record (a fit on all data, no decision). `evaluate(bo, model)` adds entries to each record; it is skipped when that record's fit failed (`BayesOptMF.fit` sets `model` to None first, so a stale model is never used).
- **`SearchSpace.configs`** returns ints for `Param.int_valued` parameters (integers, and powers of an integer base from base⁰ up); a power grid below 1 such as 1e-4..1e-1 stays float.

## Files

| File | Contents |
|---|---|
| `bo/acq_math.py` | Plain-array math, no model: Student-t EI and its stable log (`ei_student_t`, `log_h_t`, `log_ei_student_t`); equal-weight mixture EI and log EI (`mixture_ei`, `mixture_log_ei`) |
| `bo/acquisition.py` | Model-facing criteria, each returning (value (n,), gradient (n, d)): `ei_target`, `mf_ei`; helpers `incumbent`, `run_costs`, `observed_levels` |
| `bo/transforms.py` | `OutputTransform(kind, cap)`: 'none', 'log', 'log_shift', 'yeo_johnson'; `fit` on outputs pooled over levels, `transform`, `inverse`, `capped` |
| `bo/space.py` | `Param` (float, log, integer, log-integer, powers of a base) and `SearchSpace`: unit-cube coordinates ↔ values; `snap`, `neighbors`, `configs`, `sobol`, `lhs`; `int_seed` |
| `bo/optimize.py` | `build_pool` (Sobol points plus Gaussian perturbations around given points) and `optimize_acqf` (screen, separated L-BFGS-B starts, discrete snapping and neighbour rescoring, log or linear scale) |
| `bo/loop.py` | `CRITERIA`, `bo_select` (continuous, or pool mode with `candidates`), `candidate_mask`, `recommend`, `BayesOptMF` (ask/tell, save/load, pool mode), `run_bo_loop` |
| `bo_experiments/bo_settings.py` | `BAYES_BO`, the MF-RFF settings of the replay arms |
| `bo_experiments/bo_test.py` | Checks: 1 model API (A2: `trajectory_moments` = the gradient version's values; R1–R3: the `bandwidth_prior` penalty against scipy, `None` reproducing the default fit bit for bit, MAP ≤ ML on J); 2 math, acquisitions, transform (G4: `alpha1_power`, p = 1 the default bit for bit, p = 2 = p = 1 + log α₁ recomputed from the draws, its gradient against finite differences); 3 space, optimizer, loop, pool mode (3f); 7 MF-LogEI against an independent recomputation; 8 replay harness on generated curves (pool MFKG against BoTorch's fantasies, BOHB, DEHB; Q7 L = 3 prefix replay, the L = 3 design and an α₁² loop; Q9 a failed final fit flagged, `saved_result` settings checks and atomic writes). Phase numbers 4–6 are unused. `python -m bo_experiments.bo_test [1] [2] [3] [7] [8]`; exit code 1 on failure; no GPy needed. Phases 1–3 use small Perdikaris and Park designs as test problems; phase 3 saves `plots/bo/perdikaris_acquisitions.png` |
| `harness/bo_gp.py` | BoTorch helpers for the GP arms of `harness/replay.py`: `_torch` (import torch with one thread) and `_fit` (maximize the exact marginal likelihood) |
| `harness/lcbench.py` | Stage P: LCBench. `SPACE` (7 numeric parameters), `convert()` (raw JSON in `~/hpo_cache/lcbench/` or `$LCBENCH_RAW` → `Data/lcbench/<name>.npz`), `names()`, `load()`, `balanced_error()`. Curve index 0..51: 0 is untrained, 51 (`FINAL`) is the target |
| `bo_experiments/lcbench_fidelity.py` | Stage P1: rank correlation of the error after e epochs with the final error, per dataset (all configurations and the best 10%), plus saturation checks → `Data/lcbench/fidelity.json` (with the dataset groups), `plots/lcbench/fidelity.png` |
| `bo_experiments/lcbench_surrogate.py` | Stage P2: surrogate test with no BO loop. MF-RFF (nl, l) and `SingleTaskMultiFidelityGP` at L = 2 and 3, plus target-only MF-RFF and `SingleTaskGP` at equal cost, fitted on random BO-shaped subsets and scored on held-out configurations (RMSE, Spearman, exploitation regret, NLL, CRPS, 90% coverage) → `Data/lcbench/surrogate.json`. `--variant NAME` refits the MF-RFF models with other settings (`VARIANTS`) on the same subsets → `surrogate_<NAME>.json`; `--compare NAME...` tests them against the GPs and each other |
| `harness/replay.py` | Stage P3: replay on stored curves. `Curves`, `discrete_kg` (exact pool KG), `run_rff`, `run_rff_mfkg`, `run_gp` ('logei', 'mfkg'), `random_search`, `hyperband`, `bohb`, `dehb` (pool versions of every arm, prefix observations, restart cost for promotions) |
| `bo_experiments/lcbench_bo.py` | Stages P4–P6: replayed BO (13 arms: P4's 10, `rff_ad2`, and the L = 3 arms `rff_ad3`, `rff_mf3`), resumable per job, `--pilot`, `--summary` (regret at half and full budget, by dataset group, the low-fidelity share, paired Wilcoxon tests, the P4 gate with Holm-corrected one-sided p-values, the P5 gate). `--bench taskset` (P6): the TaskSet tasks via `bench_setup`, `TASKSET_ARMS` by default, results in `Data/taskset/bo/<out>/` with the normalization fields; its summary prints the P6 gate on log regret and the secondary views (`taskset_view`). An absolute `--out` writes elsewhere |
| `harness/taskset.py` | Stage P6: TaskSet. `select()` (list the `gresearch` bucket, the protocol's screening order and eligibility, write `Data/taskset/<task>.npz` with `U` (1000, 8), `val`, `test` (1000, 5 seeds, 51) raw float32, and `tasks.json`: order, every screening result, selected tasks, fidelity groups; resumable), `names()`, `groups()`, `load()` (seed 0 capped at the initial loss, `init`, `best`, capped seed means), `unit_coords`, `capped`, `eligible`, `rho_top`. Curve index 0..50 = steps 0..10,000; levels `LOW, FINAL = 5, 50` |
| `cluster/` | Unity (Slurm, account `pi_lulukang_umass_edu`). `p4_task.py`: one array task = dataset t // 10 × replicate t % 10, the arms cheapest first via `lcbench_bo.run_job` (resumable; unreadable JSONs rerun; a result saved with other settings is left alone and its arm reported as failed). `p4.sbatch` (P4's 10 arms), `p5.sbatch` (`--arms rff_ad2`): 350 tasks into `Data/lcbench/bo/main/`; `p6.sbatch`: `--bench taskset`, 1000 tasks, the 6 P6 arms, into `Data/taskset/bo/main/`. `setup_env.sh` builds the CPU env `mfrff_cpu` in `/work/pi_lulukang_umass_edu/$USER/envs/` (the mfrff_gpu versions, CPU torch). Unity allows 512 cores per PI group and 2000 submitted jobs per user. `Data/` is copied separately (not in git) |

## Measurements (from `bo_test`; S = `n_samples`)

- **η at search bound** (`bo_test` 3d, Park, 10 designs): every hit is at the **lower** bound, never the upper one. At level 0 they are mostly x₂ (8–9 of 10 fits), an input Park depends on only weakly. So it is ARD switching off nearly irrelevant inputs, which is harmless. The upper bound, which would signal a scaling problem, is never hit.
- **Optimizer vs a 4001-point grid** (1-D Perdikaris, every criterion and level): exact. The check (`bo_test` O2) still accepts a missed optimum at a level that would lose to the chosen level anyway, since that cannot change the decision.
- **Augmented EI and a non-monotone link.** On Perdikaris (f₁ ∝ f₀²) augmented EI does choose level 0 (5 of 10 evaluations in a short loop), because α₁ is a local correlation.

## Gotchas

- **Agreement with `predict`.** `trajectory_moments_grad` and `mean_var_grad` reproduce `predict`'s formulas. If the model's variance formulas change, rerun `bo_test.py 1 2` and `al_experiments/active_test.py`.
- **Finite differences on log criteria.** Use a small step (1e-6) and stay within ~25 nats of the best value (`bo_test` G1). Analytic log EI has no numerical floor: it is accurate far into the tail.
- **Never pass a numpy Generator to `scipy.stats.qmc` engines; pass `space.int_seed(rng)`.** Given a Generator, SciPy 1.15's `Sobol` and `LatinHypercube` do not draw from its state: they spawn a child from its SeedSequence. Two generators with identical `.state` then give different points, and a restored state would not reproduce a decision; this broke save/load until fixed. `al/active_learning.py` passes generators directly, which is deterministic within one run, but would not survive a save and restore.
- **Windows: import torch before the model has run BLAS code**, or torch's DLLs fail to load (`shm.dll`, WinError 127). `lcbench_bo.run_job` imports torch in every job, because a loky worker may run a GP job after an MF-RFF one; `bo_test` imports it at start for phase 8.
