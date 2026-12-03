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
- No setting has shown a significant multi-fidelity gain over single-fidelity BO at equal cost. Perdikaris is promising (nl MF-LogEI median regret 0.0021 vs 0.0185 for L=1 LogEI, but p = 0.26 over 20 replicates); on Branin every MF method is slightly worse than L=1; Hartmann-6 has one replicate. So a single-fidelity arm stays in every comparison: it is the control for the project's central claim.
- PD1 could not separate any method, random search included: f* is an isolated spike of the XGBoost surrogates (none of 65,536 Sobol points within 0.01 of it), and random search's simulated best-of-30 regret matches every method's.
- At 10% of the epochs, PD1's low fidelity ranks the good configurations poorly (Spearman 0.10–0.31 on the target's best 10%, all four tasks); at ~33% it reaches 0.60–0.67 on lm1b and wmt, while imagenet stays near 0 up to 50%. The surrogates are fit to real learning curves, so fidelities for live training are chosen by measurement (B1).
- cifar100's surrogate returns identical values for every epoch from 1 to 66.
- For every MF-RFF variant on PD1, the global recommendation (argmin of μ_T over the cube) was worse than the in-sample one: report in-sample recommendations.
- Live training is expensive. Stage A's estimate is about 900 full trainings per task, so about 190–230 GPU-hours for the three tasks. Replaying real learning curves that are already public answers the first question, whether MF-RFF beats single-fidelity BO on real HPO curves, at CPU cost.

**MF-LogEI** here means the current `mf_logei` criterion (log augmented EI with α₁ and α₂).

**Order:** stage P (P1, P2 and P3 → P4 → gate) → postponed live training: stage A → stage B data collection and B1 → B2 and B3, then the gate → C2 → stage D. C1 is done in P3. (Roadmap stages are letters, so they do not clash with `bo_test.py`'s numbered phases.)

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
- **P3, replay code (former C1):**
  - a finite-pool mode in the acquisition optimizer, so only the 2000 configurations can be chosen;
  - a replay harness that looks up levels 0..l from the stored curves and charges the cost of level l;
  - the GP arms (`harness/bo_gp.py`), Hyperband or ASHA, and random search on the same harness.
- **P4, replayed BO.**
  - **Arms:** MF-RFF MF-LogEI (link from P2), GP MF-LogEI, GP LogEI (single fidelity), MF-RFF with L = 1 and LogEI (free in replay), Hyperband or ASHA, and random search.
  - **Budget:** equal for every arm, in full-training equivalents (30, as in stage D).
  - **Replicates:** 10–20 paired replicates per dataset, sharing the initial design.
  - **Statistics:** regret per dataset, then paired tests across the 35 datasets. The many datasets give the statistical power that Perdikaris and PD1 lacked.
  - **Compute:** runs on the CPU, with independent replicates spread over the university cluster if a laptop run is too slow.
- **Gate:** live training (stages A–D, on the university cluster) goes ahead only if MF-RFF MF-LogEI beats GP LogEI at equal cost across datasets.
  - If it ties GP MF-LogEI, the surrogate adds nothing over the MF GP; report that.
  - If it loses, fix the criterion or the fidelity on this data first.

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
- **Model settings for BO:**
  - generic bandwidth boxes: `eta_bounds=None, eta_bounds_f=None`;
  - `nugget_bounds=(-8, 0)`;
  - `m_min=100`;
  - S = `n_samples` of 500–1000.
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
| `bo/loop.py` | `CRITERIA`, `bo_select`, `recommend`, `BayesOptMF` (ask/tell, save/load), `run_bo_loop` |
| `bo_experiments/bo_test.py` | Checks: 1 model API; 2 math, acquisitions, transform; 3 space, optimizer, loop; 4 benchmarks and baselines; 5 HPO benchmarks; 6 BoTorch GP baselines; 7 MF-LogEI against an independent recomputation. `python -m bo_experiments.bo_test [1] ... [7]`. Exit code 1 on failure. No GPy needed; uses mpmath if present; phases 5–6 skip without their packages. Phase 3 also saves `plots/bo/perdikaris_acquisitions.png` |
| `harness/bo_baselines.py`, `harness/bo_experiment.py` | Phase 4: random search and Hyperband; the study runner (`run_bo_experiment`, `summarize`, `merge_studies`) |
| `harness/bo_gp.py` | BoTorch GP baselines: GP LogEI (SingleTaskGP + qLogNEI, target data only) and GP MF-LogEI (SingleTaskMultiFidelityGP with the MF-LogEI criterion) |
| `harness/hpo_benchmarks.py`, `bo_experiments/hpo_pd1.py` | Phase 5: PD1 oracles (XGBoost surrogates) and the HPO driver (`--task`, `--kernel`, `--gp`, `--merge`) |
| `harness/lcbench.py` | Stage P: LCBench. `SPACE` (7 numeric parameters), `convert()` (raw JSON in `~/hpo_cache/lcbench/` or `$LCBENCH_RAW` → `Data/lcbench/<name>.npz`), `names()`, `load()`, `balanced_error()`. Curve index 0..51: 0 is untrained, 51 (`FINAL`) is the target |
| `bo_experiments/lcbench_fidelity.py` | Stage P1: rank correlation of the error after e epochs with the final error, per dataset (all configurations and the best 10%), plus saturation checks → `Data/lcbench/fidelity.json` (with the dataset groups), `plots/lcbench/fidelity.png` |
| `bo_experiments/lcbench_surrogate.py` | Stage P2: surrogate test with no BO loop. MF-RFF (nl, l) and `SingleTaskMultiFidelityGP` at L = 2 and 3, plus target-only MF-RFF and `SingleTaskGP` at equal cost, fitted on random BO-shaped subsets and scored on held-out configurations (RMSE, Spearman, exploitation regret, NLL, CRPS, 90% coverage) → `Data/lcbench/surrogate.json` |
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
- **`mf_ei(model, X, level, y_star, log=True)`:** augmented EI (Huang et al. 2006), EI_T · α₁ · α₂.
  - α₁ = |Corr(f_T(x), f_l(x))|, from the coupled draws; α₁ = 1 at l = T.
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
