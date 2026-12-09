# lcbench_bo.py
"""
Stage P4 of the testing roadmap (bo/CLAUDE.md): replayed multi-fidelity BO on LCBench, with the
replay harness of stage P3 (harness/replay.py). Every arm chooses among the 2000 stored
configurations of a dataset; an evaluation looks up the stored validation balanced error.

Setup (decided in P1-P3):
  levels     L = 2, epochs {5, 51}; costs in epochs (5, 51); prefix observations, promotions restart
  objective  validation balanced error at epoch 51, output transform log capped at 1 (model arms)
  budget     30 full trainings = 1530 epochs per run, the initial design included
  initial    MF arms: 8 full curves + 32 at epoch 5 (568 epochs); target-only arms: 11 full curves
             (561 epochs), the same first 8 configurations. Shared by every arm of a replicate.
  regret     final validation error of the recommendation minus the pool's best; test error also kept

Arms (ARMS):
  rff_mf_ei MF-RFF, linear L = 2 link, bo_settings.BAYES_BO (Gamma prior, m_min=300), MF-LogEI
  rff_mfkg  the same MF-RFF with the pool MFKG (harness/replay.py; KG inputs from the coupled draws)
  rff_l1    MF-RFF with one level (target only), LogEI
  gp_mfkg   BoTorch SingleTaskMultiFidelityGP with the pool MFKG (exact discrete KG / cost)
  gp_ei     BoTorch SingleTaskGP, qLogNEI, target only
  random    random search at the target, starting with the 11 initial target configurations
  hb2       Hyperband with rungs {5, 51}, eta = 3 (no initial design; the whole budget is its own)
  hb4       Hyperband with rungs {2, 6, 17, 51}
  bohb      BOHB (reimplementation of hpbandster's KDE config generator), rungs {2, 6, 17, 51}
  dehb      DEHB (the `dehb` package), rungs {2, 6, 17, 51}
Stage P rerun after P4 (P5, bo/CLAUDE.md): MF-RFF arms as rff_mf_ei with the levels and the power of
alpha_1 in MF-LogEI per arm (ARM_RFF):
  rff_ad2   L = 2, epochs {5, 51}, alpha_1^2 (the adaptive level choice; P5's only arm, primary)
  rff_ad3   L = 3, epochs {5, 17, 51}, alpha_1^2 } not in P5: in the dev run they almost never train
  rff_mf3   L = 3, epochs {5, 17, 51}, alpha_1   } fully (epoch 17 wins on cost); kept for later work
  The L = 3 initial design is P2's equal-cost one: the same 8 full curves, 6 at epoch 17, 12 at
  epoch 5 (570 epochs).
The first pilot (Data/lcbench/bo/pilot_v1) names rff_mf_ei 'rff_mf' in its files. It also had gp_mf,
the MF GP with augmented EI (MF-LogEI): it spent the whole budget after the initial design at epoch 5, so it was replaced by gp_mfkg.

Each (dataset, replicate, arm) job is saved (atomically) to Data/lcbench/bo/<out>/<dataset>_r<rep>_<arm>.json
with its settings (job_settings) and the git commit, and skipped when it exists, so a stopped run resumes.
A saved result whose settings differ from the current ones stops the run (SettingsMismatch); results
saved before settings were recorded are accepted. Model arms also record the pool-wide
recommendation (best predicted final error over all configurations, as MFKG assumes) as
'regret_pool', a diagnostic. The summary prints the regret at half the budget and at the budget (median over datasets of the mean over replicates), per dataset group, and paired
two-sided Wilcoxon tests across datasets. For all datasets together it also prints the stage P gate:
rff_mf_ei and rff_mfkg vs gp_ei at the budget, one-sided Wilcoxon (lower regret), Holm-corrected over
the two tests, alpha 0.05; the gate passes if either arm passes. Once rff_ad2 results exist it also
prints the P5 gate (GATE5_ARMS vs gp_ei, one test), over all datasets and, as a sensitivity check,
without the development datasets (DEV_DATASETS). A gate is computed only when the results match its
registered design (gate_input_problems: every dataset, every primary arm and the reference, replicates
0..GATE_REPS-1, no duplicates, finite regrets); otherwise it is reported as not evaluated. Regret at a
cost (at_cost) skips unpaid records (Hyperband-family arms before their first target evaluation).

    python -m bo_experiments.lcbench_bo [--reps 10] [--workers 8] [--arms ...] [--datasets ...]
                                       [--out NAME] [--pilot] [--summary]
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
import argparse
import json
import os
import time
import warnings

import numpy as np
from scipy.stats import wilcoxon

from harness import lcbench as lc
from paths import DATA

EPOCHS = [5, 51]
EPOCHS3 = [5, 17, 51]
BUDGET = 30 * lc.FINAL                         # 1530 epochs
N_FULL, N_LOW, N_SF = 8, 32, 11
N_MID3, N_LOW3 = 6, 12                         # L = 3 design: 8 full + 6 at epoch 17 + 12 at epoch 5
TRANSFORM = dict(kind='log', cap=1.0)
ARMS = ('rff_mf_ei', 'rff_mfkg', 'rff_l1', 'gp_mfkg', 'gp_ei', 'random', 'hb2', 'hb4', 'bohb', 'dehb',
        'rff_ad3', 'rff_mf3', 'rff_ad2')
ARM_RFF = {'rff_mf_ei': (EPOCHS, 1.0), 'rff_ad3': (EPOCHS3, 2.0), 'rff_mf3': (EPOCHS3, 1.0),
           'rff_ad2': (EPOCHS, 2.0)}                         # MF-RFF MF-LogEI arms: (levels, alpha_1 power)
MF_ARMS = ('rff_mf_ei', 'rff_mfkg', 'gp_mfkg', 'rff_ad3', 'rff_mf3', 'rff_ad2')   # arms that choose the level
DEV_DATASETS = ('adult', 'MiniBooNE', 'credit-g', 'jasmine')  # looked at closely before P5 (Phase 0, alpha_1^2 check)
HB_RUNGS = {'hb2': [5, 51], 'hb4': [2, 6, 17, 51], 'bohb': [2, 6, 17, 51], 'dehb': [2, 6, 17, 51]}
BUDGET_TS = 30 * 50                            # TaskSet (P6): 30 full runs in curve-index units (200 steps each)
HB_RUNGS_TS = {'hb2': [5, 50], 'hb4': [2, 6, 17, 50], 'bohb': [2, 6, 17, 50], 'dehb': [2, 6, 17, 50]}
TASKSET_ARMS = ('rff_ad2', 'rff_mf_ei', 'gp_ei', 'rff_l1', 'bohb', 'random')   # P6 protocol
GATE6_ARMS = ('rff_ad2',)                      # P6 gate (bo/CLAUDE.md): rff_ad2 vs gp_ei, log regret
PAIRS = [('rff_mf_ei', 'gp_ei'), ('rff_mfkg', 'gp_ei'), ('rff_mfkg', 'gp_mfkg'), ('rff_mfkg', 'rff_mf_ei'),
         ('gp_mfkg', 'gp_ei'), ('rff_mf_ei', 'rff_l1'), ('rff_l1', 'gp_ei'), ('rff_mf_ei', 'random'),
         ('rff_mf_ei', 'hb4'), ('rff_mf_ei', 'bohb'), ('rff_mf_ei', 'dehb'), ('rff_mfkg', 'bohb'), ('rff_mfkg', 'dehb'),
         ('gp_ei', 'bohb'), ('gp_ei', 'dehb'),
         ('rff_ad3', 'gp_ei'), ('rff_ad3', 'rff_mf_ei'), ('rff_ad3', 'rff_mf3'), ('rff_ad3', 'rff_ad2'),
         ('rff_ad3', 'rff_l1'), ('rff_mf3', 'rff_mf_ei'), ('rff_ad2', 'rff_mf_ei'), ('rff_ad3', 'bohb'),
         ('rff_ad2', 'gp_ei'), ('rff_ad2', 'rff_l1'), ('rff_ad2', 'rff_mfkg'), ('rff_ad2', 'bohb'),
         ('rff_ad2', 'random')]
GATE_ARMS, GATE_REF, GATE_ALPHA = ('rff_mf_ei', 'rff_mfkg'), 'gp_ei', 0.05   # stage P gate (bo/CLAUDE.md)
GATE5_ARMS = ('rff_ad2',)                      # P5 gate (bo/CLAUDE.md): one primary arm vs gp_ei, no correction
GATE_REPS = 10                                 # replicates 0..9 per (dataset, arm), registered for every gate


def design(ds_idx, rep, n, L=2):
    """
    The shared initial design of a replicate: (MF init {level: indices}, target-only indices). L = 2:
    8 full + 32 at epoch 5; L = 3: the same 8 full + 6 at epoch 17 + 12 at epoch 5 (P2's equal-cost
    design). The L = 2 design is unchanged from P4.
    """
    perm = np.random.default_rng([ds_idx, rep]).permutation(n)
    if L == 3:
        return ({2: perm[:N_FULL], 1: perm[N_FULL:N_FULL + N_MID3],
                 0: perm[N_FULL + N_MID3:N_FULL + N_MID3 + N_LOW3]}, perm[:N_SF])
    return {1: perm[:N_FULL], 0: perm[N_FULL:N_FULL + N_LOW]}, perm[:N_SF]


def bench_setup(bench, name):
    """
    (Curves, budget, output transform, HB rungs, extra result fields) of one dataset or task. 'lcbench':
    balanced error, epochs {5, 51}, cap 1. 'taskset' (P6, bo/CLAUDE.md): seed-0 valid1 / test losses
    capped at the initial loss (the median step-0 valid1 loss over the 1000 configurations, seed 0:
    taskset.initial_loss), curve indices {5, 50} (steps 1,000 and 10,000), cap = the initial loss;
    the extra fields hold the normalization scale and the seed-mean curves for the secondary analysis.
    """
    from harness.replay import Curves
    if bench == 'taskset':
        from harness import taskset as ts
        ds = ts.load(name)
        C = Curves(ds['U'], ds['val'], ds['test'], [ts.LOW, ts.FINAL])
        fm = ds['val_mean'][:, ts.FINAL]
        extra = dict(init=ds['init'], best=ds['best'], scale=ds['init'] - ds['best'],
                     _final_mean=fm, scale_mean=float(ds['init'] - fm.min()))
        return C, BUDGET_TS, dict(kind='log', cap=ds['init']), HB_RUNGS_TS, extra
    if bench != 'lcbench':
        raise ValueError(f"unknown bench {bench!r}")
    ds = lc.load(name)
    return (Curves(ds['U'], lc.balanced_error(ds, 'val'), lc.balanced_error(ds, 'test'), EPOCHS),
            BUDGET, TRANSFORM, HB_RUNGS, {})


class SettingsMismatch(RuntimeError):
    """A saved result was produced with other settings than the current job's."""


def job_settings(bench, ds_idx, arm, n_samples=None):
    """
    The settings that determine one job's result (besides the dataset and replicate in its file name):
    saved with it as 'settings' and compared when a run resumes (saved_result). JSON-normalized.
    """
    from bo_experiments.bo_settings import BAYES_BO
    ts = bench == 'taskset'
    final = 50 if ts else lc.FINAL
    rungs = (HB_RUNGS_TS if ts else HB_RUNGS).get(arm)
    if arm in ARM_RFF:
        levels = [5, 50] if ts else ARM_RFF[arm][0]
    elif arm in ('rff_mfkg', 'gp_mfkg'):
        levels = [5, 50] if ts else EPOCHS
    elif arm in ('rff_l1', 'gp_ei', 'random'):
        levels = [final]
    else:
        levels = rungs
    s = dict(bench=bench, arm=arm, ds_idx=ds_idx, budget=BUDGET_TS if ts else BUDGET, levels=levels,
             transform=dict(kind='log', cap='initial loss') if ts else TRANSFORM,
             design=dict(full=N_FULL, low=N_LOW, sf=N_SF, mid3=N_MID3, low3=N_LOW3), seed='1000 * rep + ds_idx')
    if arm == 'dehb':
        s['mapping'] = 'one pool row per DEHB config ID'   # since Dec 2026 (harness/replay.dehb)
    if arm.startswith('rff_'):
        s['model'] = dict(BAYES_BO, **({'n_samples': n_samples} if n_samples else {}))
        s['alpha1_power'] = ARM_RFF[arm][1] if arm in ARM_RFF else None
    return json.loads(json.dumps(s))


def saved_result(path, settings):
    """
    The result saved at `path`, or None if there is none. A result saved with a 'settings' entry must
    match `settings` (else SettingsMismatch); one saved before settings were recorded is accepted as is.
    A truncated file raises ValueError (json).
    """
    path = pathlib.Path(path)
    if not path.exists():
        return None
    res = json.loads(path.read_text())
    saved = res.get('settings')
    if saved is not None and saved != settings:
        keys = sorted(k for k in set(saved) | set(settings) if saved.get(k) != settings.get(k))
        raise SettingsMismatch(f"{path} was saved with other settings ({', '.join(keys)}); "
                               "delete it or write to another --out folder")
    return res


def _write_json(path, obj):
    """Writes atomically: a temporary file in the same folder, then a rename (no half-written JSON)."""
    path = pathlib.Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


_COMMIT = []                                   # cache of _commit (a plain list: run_job is pickled by joblib)


def _commit():
    """The code's git commit (provenance only, not compared on resume), or None."""
    if not _COMMIT:
        import subprocess
        try:
            out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=pathlib.Path(__file__).resolve().parent,
                                 capture_output=True, text=True, timeout=10)
            _COMMIT.append((out.stdout.strip() or None) if out.returncode == 0 else None)
        except (OSError, subprocess.SubprocessError):
            _COMMIT.append(None)
    return _COMMIT[0]


def run_job(name, ds_idx, rep, arm, out_dir, n_samples=None, bench='lcbench'):
    """One arm on one replicate of one dataset (or TaskSet task); writes and returns its result dict.
    A result already saved with the same settings is returned as is (saved_result)."""
    import torch       # in every job, before the model's BLAS runs: torch's DLLs fail to load otherwise (Windows),
                       # and a loky worker may run a torch arm after an MF-RFF one
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    from harness.replay import Curves, run_rff, run_rff_mfkg, run_gp, random_search, hyperband, bohb, dehb
    from model.MF_RFF_Bayes import MF_RFF_bayes
    from bo_experiments.bo_settings import BAYES_BO

    path = pathlib.Path(out_dir) / f"{name}_r{rep}_{arm}.json"
    sig = job_settings(bench, ds_idx, arm, n_samples)
    res = saved_result(path, sig)
    if res is not None:
        return res
    C, budget, transform, rungs, extra = bench_setup(bench, name)
    init_mf, init_sf = design(ds_idx, rep, C.n)
    seed = 1000 * rep + ds_idx
    settings = dict(BAYES_BO, **({'n_samples': n_samples} if n_samples else {}))
    t0 = time.perf_counter()
    with threadpool_limits(limits=1, user_api='blas'):
        if arm in ARM_RFF:
            epochs, power = ARM_RFF[arm]
            if bench != 'lcbench' and epochs != EPOCHS:
                raise ValueError(f"{arm} (L = {len(epochs)}) runs on LCBench only")
            Ca = C if epochs == EPOCHS or bench != 'lcbench' else Curves(C.U, C.val, C.test, epochs)
            init = init_mf if epochs == EPOCHS or bench != 'lcbench' else design(ds_idx, rep, C.n, L=len(epochs))[0]
            mk = lambda: MF_RFF_bayes(C.d, linear=True, seed=seed, verbose=False, n_jobs=1, **settings)
            recs, info = run_rff(Ca, init, budget, mk, transform, seed=seed,
                                 select_kw=None if power == 1.0 else {'alpha1_power': power})
        elif arm == 'rff_mfkg':
            mk = lambda: MF_RFF_bayes(C.d, linear=True, seed=seed, verbose=False, n_jobs=1, **settings)
            recs, info = run_rff_mfkg(C, init_mf, budget, mk, transform, seed=seed)
        elif arm == 'rff_l1':
            mk = lambda: MF_RFF_bayes(C.d, seed=seed, verbose=False, n_jobs=1, **settings)
            recs, info = run_rff(C.target_only(), {0: init_sf}, budget, mk, transform, seed=seed)
        elif arm == 'gp_mfkg':
            recs, info = run_gp('mfkg', C, init_mf, budget, transform, seed=seed)
        elif arm == 'gp_ei':
            recs, info = run_gp('logei', C.target_only(), {0: init_sf}, budget, transform, seed=seed)
        elif arm == 'random':
            recs, info = random_search(C, init_sf, budget, np.random.default_rng([seed, 3]))
        elif arm == 'bohb':
            recs, info = bohb(C, budget, np.random.default_rng([seed, 7]), rungs[arm])
        elif arm == 'dehb':
            recs, info = dehb(C, budget, rungs[arm], seed=seed)
        elif arm in rungs:
            recs, info = hyperband(C, budget, np.random.default_rng([seed, 4]), rungs[arm])
        else:
            raise ValueError(f"unknown arm {arm!r}")
    res = dict(dataset=name, rep=rep, arm=arm, time=time.perf_counter() - t0,
               spent=[r['spent'] for r in recs], regret=[r['regret'] for r in recs],
               test=[r['test'] for r in recs], index=[r['index'] for r in recs],
               paid=[bool(r['paid']) for r in recs],
               **({k: [r[k] for r in recs] for k in ('regret_pool', 'test_pool', 'index_pool')}
                  if recs and 'regret_pool' in recs[0] else {}),
               info={k: v for k, v in info.items() if k not in ('levels', 'chosen')},
               chosen=[[int(i), int(l)] for i, l in info.get('chosen', [])],
               levels=[int(l) for l in info.get('levels', [])])
    res['info'] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in res['info'].items()}
    if bench != 'lcbench':                  # TaskSet: normalization scales, seed-mean regret (secondary)
        fm = extra.pop('_final_mean')
        res.update(bench=bench, **extra,
                   regret_mean=[float(fm[i] - fm.min()) if i >= 0 else float('nan') for i in res['index']])
    res.update(settings=sig, commit=_commit())
    _write_json(path, res)
    return res


def at_cost(res, c):
    """
    (regret, test, pool-wide regret) of the last paid recommendation made with data costing at most c
    (NaN before any; the pool-wide regret is NaN for arms without a model). Unpaid records (res['paid']
    False: a Hyperband-family arm before its first target evaluation, harness/replay.py) are skipped;
    results saved before 'paid' was recorded count every record as paid (in stage P the last unpaid
    record is at 159 epochs, so the half-budget and budget values do not change).
    """
    sp = np.asarray(res['spent'], float)
    paid = np.asarray(res.get('paid', [True] * len(sp)), bool)
    j = np.flatnonzero((sp <= c + 1e-9) & paid)
    if not len(j):
        return np.nan, np.nan, np.nan
    k = j[-1]
    return res['regret'][k], res['test'][k], (res['regret_pool'][k] if 'regret_pool' in res else np.nan)


def taskset_view(results, view):
    """
    TaskSet (P6) results with the regrets rescaled: 'log' (the gate's) is log(loss of the recommendation)
    - log(pool's best final valid1 loss, seed 0), which does not depend on the initial loss; 'norm' (the
    protocol's first choice, replaced on 7 Dec 2026 before any BO result: some tasks start at 1e3-1e7,
    which makes it about 0 for every arm there) divides the regret and the pool-wide regret by the task's
    scale (initial valid1 loss minus the pool's best); 'raw' leaves them in loss units; 'mean' replaces the regret by the seed-mean regret over TaskSet's 5 seeds, divided
    by scale_mean (pool-wide regret dropped).
    """
    out = []
    for r in results:
        r = dict(r)
        if view == 'norm':
            r['regret'] = [v / r['scale'] for v in r['regret']]
            if 'regret_pool' in r:
                r['regret_pool'] = [v / r['scale'] for v in r['regret_pool']]
        elif view == 'log':
            lr = lambda v: float(np.log1p(v / r['best'])) if np.isfinite(v) else float('nan')
            r['regret'] = [lr(v) for v in r['regret']]
            if 'regret_pool' in r:
                r['regret_pool'] = [lr(v) for v in r['regret_pool']]
        elif view == 'mean':
            r['regret'] = [v / r['scale_mean'] for v in r['regret_mean']]
            r.pop('regret_pool', None)
        out.append(r)
    return out


def summarize(results, groups, bench='lcbench', *, registered):
    """
    Prints the summary tables, the paired tests (two-sided leads) and the gates. `registered`: every
    dataset (task) of the benchmark, the gates' registered design (gate_input_problems); a gate on
    results that do not cover it is reported as not evaluated.
    """
    if bench == 'taskset':
        print("TaskSet (P6): regret = log(final valid1 loss of the recommendation) - log(pool's best), seed 0")
        summarize(taskset_view(results, 'log'), groups, bench='taskset_log', registered=registered)
        for view, text in (('norm', 'normalized regret, (loss - best) / (initial - best)'),
                           ('raw', 'unnormalized regret (loss units)'),
                           ('mean', 'seed-mean regret over the 5 seeds, normalized by scale_mean')):
            M, tab, members = regret_table(taskset_view(results, view), BUDGET_TS)
            print_gate(M, tab, members, primary=GATE6_ARMS, title=f'P6 secondary, {text}',
                       budget=BUDGET_TS, registered=registered)
        return
    arms = [a for a in ARMS if any(r['arm'] == a for r in results)]
    budget = BUDGET_TS if bench.startswith('taskset') else BUDGET
    cuts = {'half': budget / 2, 'budget': budget}
    M, tab, names = regret_table(results, budget)
    print(f"\n{len(names)} datasets, replicates per arm: "
          + ", ".join(f"{a} {int(np.median([len(tab[(a, n)]) for n in names if (a, n) in tab]))}" for a in arms))
    for gname, members in [('all', names)] + [(g, [n for n in names if n in groups.get(g, [])])
                                              for g in ('informative', 'uninformative')]:
        if not members:
            continue
        print(f"\n{gname} datasets ({len(members)}): median over datasets of the mean over replicates")
        print(f"  {'arm':10s} {'regret@half':>12s} {'regret@B':>10s} {'test@B':>8s} {'pool-wide@B':>12s} "
              f"{'time s':>8s} {'low-fid share':>14s}")
        for a in arms:
            rows = [n for n in members if (a, n) in tab]
            if not rows:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                rp = np.nanmedian([M[('budget', a, n)][2] for n in rows])
            rp = f"{rp:12.4f}" if np.isfinite(rp) else f"{'-':>12s}"
            rh = np.nanmedian([M[('half', a, n)][0] for n in rows])
            rb = np.nanmedian([M[('budget', a, n)][0] for n in rows])
            tb = np.nanmedian([M[('budget', a, n)][1] for n in rows])
            tm = np.median([np.mean([r['time'] for r in tab[(a, n)]]) for n in rows])
            lv = np.array([l for n in rows for r in tab[(a, n)] for l in r['levels']])
            share = f"{np.mean(lv < n_levels(a) - 1):.2f}" if len(lv) and a in MF_ARMS else '-'
            print(f"  {a:10s} {rh:12.4f} {rb:10.4f} {tb:8.4f} {rp} {tm:8.1f} {share:>14s}")
        for a in arms:                                   # L = 3 arms: the share of decisions at each lower level
            lv = np.array([l for n in members if (a, n) in tab for r in tab[(a, n)] for l in r['levels']])
            if a in MF_ARMS and n_levels(a) > 2 and len(lv):
                ep = ARM_RFF[a][0]
                print(f"  {a}: decisions at epoch " + ", ".join(f"{ep[l]} {np.mean(lv == l):.2f}" for l in range(len(ep))))
        print("  (pool-wide@B: regret of the model's best predicted configuration over the whole pool, trained to the")
        print("   final epoch or not: a diagnostic for model arms; the main metric is the in-sample regret)")
        print(f"  paired over datasets (in-sample regret, mean over replicates): 'wins' = datasets where A < B; Wilcoxon p")
        for a, b in PAIRS:
            if a not in arms or b not in arms:
                continue
            cells = []
            for cut in cuts:
                va = np.array([M[(cut, a, n)][0] for n in members if (a, n) in tab and (b, n) in tab])
                vb = np.array([M[(cut, b, n)][0] for n in members if (a, n) in tab and (b, n) in tab])
                ok = np.isfinite(va) & np.isfinite(vb)
                diff = vb[ok] - va[ok]
                p = wilcoxon(diff).pvalue if ok.sum() >= 6 and np.any(diff != 0) else np.nan
                cells.append(f"{cut}: {int(np.sum(diff > 0)):2d}/{ok.sum():2d} (ties {int(np.sum(diff == 0))}) p={p:5.3f}")
            print(f"    {a + ' vs ' + b:18s} " + "   ".join(cells))
        if gname == 'all' and bench.startswith('taskset'):
            print_gate(M, tab, members, primary=GATE6_ARMS, title='P6 gate (log regret, primary)',
                       budget=budget, registered=registered)
        elif gname == 'all':
            print_gate(M, tab, members, budget=budget, registered=registered)
            if any(a in arms for a in GATE5_ARMS):
                print_gate(M, tab, members, primary=GATE5_ARMS, title='P5 gate', budget=budget,
                           registered=registered)
                dev_out = [n for n in members if n not in DEV_DATASETS]
                reg_out = [n for n in registered if n not in DEV_DATASETS]
                print_gate(M, tab, dev_out, primary=GATE5_ARMS,
                           title=f'P5 gate without the {len(registered) - len(reg_out)} development datasets (sensitivity)',
                           budget=budget, registered=reg_out)


def regret_table(results, budget):
    """
    M[(cut, arm, dataset)] = mean over replicates of (regret, test, pool-wide regret) at half the budget
    and at the budget; tab[(arm, dataset)] = the runs; and the datasets, sorted.
    """
    tab = {}
    for r in results:
        tab.setdefault((r['arm'], r['dataset']), []).append(r)
    M = {}
    for (a, n), rs in tab.items():
        for cut, c in (('half', budget / 2), ('budget', budget)):
            v = np.array([at_cost(r, c) for r in rs], float)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)       # all-NaN columns (pool-wide of baselines)
                M[(cut, a, n)] = np.nanmean(v, axis=0)
    return M, tab, sorted({r['dataset'] for r in results}, key=str.lower)


def holm(p):
    """Holm-adjusted p-values (step-down, monotone); NaN p-values count as 1 in the ordering and stay NaN."""
    p = np.asarray(p, float)
    q = np.where(np.isfinite(p), p, 1.0)
    order = np.argsort(q, kind='stable')
    adj, run = np.empty_like(q), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(q) - k) * q[i]))
        adj[i] = run
    return np.where(np.isfinite(p), adj, np.nan)


class GateInputError(ValueError):
    """The results given to a gate do not match its registered design (gate_input_problems)."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__(f"{len(self.problems)} problem(s): " + "; ".join(self.problems[:5]))


def gate_input_problems(tab, members, arms, budget, registered, reps=GATE_REPS, cut='budget'):
    """
    Why the results cannot be used for a gate, as a list of messages (empty: they can). The gate's
    design is registered in advance: `registered` datasets, the arms `arms` (primary arms and the
    reference), replicates 0..reps-1 in every (arm, dataset) cell. Each problem below would otherwise
    change the test silently: datasets missing or not registered, an arm missing from a dataset,
    replicate sets that differ between arms (pairing) or contain duplicates, a run whose regret at
    `cut` is not finite (it would drop out of the mean over replicates, or the dataset out of the test).
    """
    probs = []
    missing, extra = sorted(set(registered) - set(members)), sorted(set(members) - set(registered))
    if missing:
        probs.append(f"{len(missing)} registered dataset(s) not in the results, e.g. {missing[:3]}")
    if extra:
        probs.append(f"{len(extra)} dataset(s) not registered for this gate, e.g. {extra[:3]}")
    c = budget if cut == 'budget' else budget / 2
    want = list(range(reps))
    for a in arms:
        absent = [n for n in members if not tab.get((a, n))]
        if absent:
            probs.append(f"{a}: no results on {len(absent)} of {len(members)} datasets, e.g. {absent[:3]}")
        for n in members:
            rs = tab.get((a, n), [])
            if not rs:
                continue
            ids = sorted(r['rep'] for r in rs)
            if len(ids) != len(set(ids)):
                probs.append(f"{a} on {n}: duplicate replicates {sorted({i for i in ids if ids.count(i) > 1})}")
            if sorted(set(ids)) != want:
                probs.append(f"{a} on {n}: replicates {sorted(set(ids))}, registered 0..{reps - 1}")
            bad = sorted(r['rep'] for r in rs if not np.isfinite(at_cost(r, c)[0]))
            if bad:
                probs.append(f"{a} on {n}: regret at the {cut} not finite in replicate(s) {bad}")
    return probs


def gate_tests(M, tab, members, primary=GATE_ARMS, ref=GATE_REF, cut='budget', *, budget, registered,
               reps=GATE_REPS):
    """
    The stage P gate (bo/CLAUDE.md): for each primary arm, a paired one-sided Wilcoxon test over datasets
    that its mean-over-replicates regret at `cut` is lower than the reference arm's, Holm-corrected over
    the primary arms. The family is `primary` as registered: an arm without results is an error, never a
    smaller family. Raises GateInputError unless the results match the registered design
    (gate_input_problems). Returns {arm: (wins, n, p_one_sided, p_holm)}; p is NaN if every difference
    is zero (it then counts as 1 in Holm's ordering).
    """
    probs = gate_input_problems(tab, members, tuple(primary) + (ref,), budget, registered, reps, cut)
    if probs:
        raise GateInputError(probs)
    out = {}
    for a in primary:
        va = np.array([M[(cut, a, n)][0] for n in members])
        vr = np.array([M[(cut, ref, n)][0] for n in members])
        d = va - vr                                           # negative: the primary arm is better
        p = wilcoxon(d, alternative='less').pvalue if len(d) >= 6 and np.any(d != 0) else np.nan
        out[a] = [int(np.sum(d < 0)), len(d), p]
    for a, q in zip(out, holm([v[2] for v in out.values()])):
        out[a].append(q)
    return {a: tuple(v) for a, v in out.items()}


def n_levels(arm):
    """Number of fidelity levels of an arm (2 for the MF arms of P4, 3 for the L = 3 arms of P5)."""
    return len(ARM_RFF[arm][0]) if arm in ARM_RFF else 2


def print_gate(M, tab, members, alpha=GATE_ALPHA, primary=GATE_ARMS, ref=GATE_REF, title='stage P gate', *,
               budget, registered):
    holm_txt = f"Holm over {len(primary)} tests" if len(primary) > 1 else "one test, no correction"
    print(f"  {title}: {' / '.join(primary)} vs {ref}, regret at the budget; one-sided Wilcoxon "
          f"(H1: lower regret), {holm_txt}, alpha {alpha}")
    try:
        res = gate_tests(M, tab, members, primary=primary, ref=ref, budget=budget, registered=registered)
    except GateInputError as e:
        print(f"    gate: NOT EVALUATED, the results do not match the registered design "
              f"({len(registered)} datasets x {GATE_REPS} replicates x {len(primary) + 1} arms):")
        for msg in e.problems[:8]:
            print(f"      - {msg}")
        if len(e.problems) > 8:
            print(f"      ... and {len(e.problems) - 8} more")
        return
    for a, (w, n, p, q) in res.items():
        verdict = 'PASS' if np.isfinite(q) and q < alpha else ('n/a' if not np.isfinite(q) else 'fail')
        print(f"    {a:10s} better on {w:2d}/{n:2d}   p one-sided={p:6.4f}   p Holm={q:6.4f}   {verdict}")
    passed = [a for a, v in res.items() if np.isfinite(v[3]) and v[3] < alpha]
    if not any(np.isfinite(v[3]) for v in res.values()):
        print("    gate: not testable (needs at least 6 datasets with a non-zero difference)")
    else:
        print(f"    gate: {'PASSED by ' + ', '.join(passed) if passed else 'not passed'}")


def load_results(out_dir):
    return [json.loads(p.read_text()) for p in sorted(pathlib.Path(out_dir).glob("*.json"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--n-samples', type=int, default=None, help="override BAYES_BO's n_samples (checks only)")
    ap.add_argument('--pilot', action='store_true', help="2 datasets (adult, credit-g) x 3 replicates")
    ap.add_argument('--summary', action='store_true', help="summarize the saved jobs and exit")
    ap.add_argument('--bench', default='lcbench', choices=('lcbench', 'taskset'),
                    help="taskset: P6 on the tasks of Data/taskset/tasks.json (python -m harness.taskset)")
    a = ap.parse_args()
    if a.bench == 'taskset':
        from harness import taskset as ts
        names, groups = ts.names(), ts.groups()
        if not names:
            raise SystemExit("No Data/taskset/tasks.json: run `python -m harness.taskset` first.")
        if '--arms' not in sys.argv:
            a.arms = list(TASKSET_ARMS)
    else:
        names = lc.names()
        if not names:
            raise SystemExit("No Data/lcbench/*.npz: run `python -m bo_experiments.lcbench_fidelity --convert` first.")
        groups = json.loads((DATA / "lcbench" / "fidelity.json").read_text()).get('groups', {})
    idx = {n: i for i, n in enumerate(names)}
    registered = list(names)                   # every dataset / task: the gates' registered design
    out_dir = DATA / a.bench / "bo" / (a.out or ('pilot' if a.pilot else 'main'))
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summarize(load_results(out_dir), groups, a.bench, registered=registered)
        return
    if a.pilot:
        names, a.reps = (['adult', 'credit-g'] if a.bench == 'lcbench' else names[:2]), 3
    if a.datasets:
        names = a.datasets
    # slow arms first, so the pool stays busy at the end
    order = {arm: i for i, arm in enumerate(('rff_ad3', 'rff_mf3', 'rff_ad2', 'rff_mf_ei', 'rff_mfkg', 'gp_mfkg',
                                               'gp_ei', 'rff_l1', 'dehb', 'bohb', 'random', 'hb2', 'hb4'))}
    assert sorted(order) == sorted(ARMS)
    jobs = sorted([(n, idx[n], rep, arm, str(out_dir), a.n_samples, a.bench)
                   for n in names for rep in range(a.reps) for arm in a.arms], key=lambda j: order[j[3]])
    todo, mismatched = [], []
    for j in jobs:                          # saved results must match this run's settings (saved_result)
        try:
            if saved_result(out_dir / f"{j[0]}_r{j[2]}_{j[3]}.json", job_settings(j[6], j[1], j[3], j[5])) is None:
                todo.append(j)
        except SettingsMismatch as e:
            mismatched.append(str(e))
    if mismatched:
        sys.exit(f"{len(mismatched)} saved results do not match this run's settings, e.g.\n  "
                 + "\n  ".join(mismatched[:5]))
    print(f"{'P6' if a.bench == 'taskset' else 'P4'} replayed BO ({a.bench}): {len(names)} datasets x {a.reps} replicates x {len(a.arms)} arms = {len(jobs)} jobs "
          f"({len(jobs) - len(todo)} saved), {a.workers} workers, budget {BUDGET_TS if a.bench == 'taskset' else BUDGET} -> {out_dir}", flush=True)
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    for i, res in enumerate(Parallel(n_jobs=a.workers, backend='loky', return_as='generator_unordered')(
            delayed(run_job)(*j) for j in todo)):
        print(f"  {i + 1}/{len(todo)} {res['dataset']} r{res['rep']} {res['arm']}: regret {res['regret'][-1]:.4f}, "
              f"{res['time']:.0f}s (elapsed {time.perf_counter() - t0:.0f}s)", flush=True)
    summarize(load_results(out_dir), groups, a.bench, registered=registered)
    print(f"\nsaved under {out_dir}")


if __name__ == "__main__":
    main()
