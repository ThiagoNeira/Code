# bo_experiment.py
"""
Multi-fidelity BO study on synthetic functions: MF_RFF_bayes with every (model, criterion) pair
against baselines, over replicates, with regret against the cost spent.

Data: Data/<name>_noisy/bo_<N1>_..._<NL>/, written by noisy_data.make_noisy_data on the first run
(independent LHS per level, so non-nested, and outputs with noise sd = noise_frac * sd(f_l)); the
test set is used for the target RMSE. bo_settings [c_1, ..., c_L, budget] are stored as
alm_settings.npy (make_noisy_data's name) so a folder cannot be reused with other settings.

Methods (every one charged against the same total budget, initial design included):
  "<model> <criterion>"  run_bo_loop from the replicate's initial design, for every model config
                         (e.g. 'nl' non-linear, 'l' linear) and criterion (bo.loop.CRITERIA).
  "L=1 LogEI"            the first model's settings with L = 1: target data only (the replicate's
                         initial target points), log EI. The reference method: the same surrogate
                         without the low fidelities.
  "random"               random search at the target level (bo_baselines.random_search).
  "hyperband"            Hyperband with the levels as rungs (bo_baselines.hyperband).
  "GP LogEI", "GP MF-LogEI"  BoTorch GP baselines (harness/bo_gp.py): a GP with qLogNEI on the
                         target data (mirrors L=1 LogEI) and a multi-fidelity GP with the MF-LogEI
                         criterion (mirrors the MF methods). Baseline names 'gp_logei', 'gp_mf_logei';
                         they need BoTorch.
Noisy oracles: f_l(x) + sigma_l eps, one noise stream per replicate (default_rng([rep, 1])),
recreated for every method.

Metrics, recorded after every fit (BO) or evaluation (baselines), as step functions of the cost:
  regret_in : f_T(x_rec) - f*, with x_rec the in-sample recommendation (argmin of mu_T over the
              evaluated target points; for the baselines, the best observed target y).
  regret_gl : the same with the global recommendation (argmin of mu_T over the cube); equal to
              regret_in for the baselines.
  rmse      : target-level RMSE of the model mean on the test set (BO methods only).
Before a method has spent its initial design it has no recommendation (NaN on the cost grid).

Paired comparison (every method sees the same initial design and noise stream per replicate)
against the reference: harness.alm_experiment._paired_summary at half the budget and at the budget.

Execution: replicates run in parallel processes (n_workers), each with one BLAS thread and
single-threaded models; every replicate is seeded, so results do not depend on n_workers. Each
finished replicate is saved to <out_dir>/reps/rep<r>.pkl and skipped on a rerun with the same
settings (a run can be stopped and resumed).

Outputs in <plot_dir>/<out_name>/: bo_comparison.png (median regret and RMSE vs cost; values at the
budget), bo_paired.png (paired log10 ratio to the reference vs cost), bo_levels.png (share of the
acquisition cost per level), bo_results.npz.
"""
import os
import pickle
import time
import numpy as np

from harness.noisy_data import make_noisy_data
from harness.experiment import _load_level
from harness.alm_experiment import _paired_summary, _noisy_oracle
from harness.bo_baselines import random_search, hyperband
from paths import under_root

CRIT_LABEL = {'ei': 'EI', 'logei': 'LogEI', 'mf_ei': 'MF-EI', 'mf_logei': 'MF-LogEI'}
REF_METHOD = 'L=1 LogEI'
GP_BASELINES = {'gp_logei': 'GP LogEI', 'gp_mf_logei': 'GP MF-LogEI'}           # baseline name -> method label
METRICS = ('regret_in', 'regret_gl', 'rmse')
METRIC_LABELS = {'regret_in': 'regret, in-sample recommendation',
                 'regret_gl': 'regret, global recommendation', 'rmse': 'target RMSE'}
_TINY = 1e-300

# Reference palette of the dataviz skill: one hue per criterion / baseline in fixed slot order,
# linestyle per link; levels on an ordinal one-hue ramp.
HUE = {'EI': '#257de0', 'LogEI': '#f47230', 'MF-EI': '#00b894', 'MF-LogEI': '#f2a600',
       REF_METHOD: '#008a17', 'random': '#6a4ce2', 'hyperband': '#ec4647',
       'GP LogEI': '#8a5a2b', 'GP MF-LogEI': '#c2185b'}
LEVEL_RAMP = ['#84b9f3', '#257de0', '#0f4a96', '#0e3d7e']
INK, INK2, GRID = '#222222', '#666666', '#e7e7e7'


def method_names(models, criteria, baselines):
    names = [f"{m} {CRIT_LABEL[c]}" for m in models for c in criteria]
    names += [REF_METHOD] if 'l1_logei' in baselines else []
    names += [b for b in ('random', 'hyperband') if b in baselines]
    names += [lab for b, lab in GP_BASELINES.items() if b in baselines]
    return names


def _settings_signature(name, d, costs, N_init, budget, models, criteria, baselines, noise_frac,
                        data_seed, select_kw, record_global, transform=None):
    sig = (name, d, list(map(float, costs)), list(N_init), float(budget),
           sorted((k, sorted(v.items())) for k, v in models.items()), list(criteria),
           list(baselines), float(noise_frac), int(data_seed),
           sorted((select_kw or {}).items()), bool(record_global))
    if transform is not None:            # appended only when set, so earlier studies still resume
        sig += (sorted(transform.items()),)
    return repr(sig)


# =====================================================================
# One replicate (runs in a worker process)
# =====================================================================
def _bo_records(hist, f_true, f_star):
    """Per-fit arrays from a run_bo_loop history (evaluate already stored the metrics)."""
    return {
        'spent': np.array([h['spent'] for h in hist]),
        'regret_in': np.array([h.get('regret_in', np.nan) for h in hist]),
        'regret_gl': np.array([h.get('regret_gl', np.nan) for h in hist]),
        'rmse': np.array([h.get('rmse', np.nan) for h in hist]),
        'levels': np.array([h['level'] for h in hist[:-1]], dtype=int),
        'n_fallback': int(sum('fallback' in h for h in hist)),
    }


def _baseline_records(recs):
    reg = np.array([r['regret'] for r in recs])
    return {'spent': np.array([r['spent'] for r in recs]), 'regret_in': reg, 'regret_gl': reg.copy(),
            'rmse': np.full(len(recs), np.nan), 'levels': np.array([r['level'] for r in recs], dtype=int),
            'n_fallback': 0}


def _run_replicate(rep, cfg):
    """All methods for replicate `rep`; returns {method: records}. cfg: plain picklable settings."""
    from threadpoolctl import threadpool_limits
    from model.MF_RFF_Bayes import MF_RFF_bayes
    from bo.space import SearchSpace
    from bo.transforms import OutputTransform
    from bo import loop as bl

    d, L, costs, budget = cfg['d'], len(cfg['costs']), np.asarray(cfg['costs'], float), cfg['budget']
    T, f_true, f_star = L - 1, cfg['oracles'][-1], cfg['f_star']
    data_dir = cfg['data_dir']
    X_list = [_load_level(data_dir, 'X', l, None, rep) for l in range(1, L + 1)]
    y_list = [_load_level(data_dir, 'y', l, None, rep).ravel() for l in range(1, L + 1)]
    noise_sd = np.load(os.path.join(data_dir, "noise_sd.npy"))
    X_test = np.load(os.path.join(data_dir, "x_test.npy")).reshape(-1, d)
    y_test = np.ravel(np.load(os.path.join(data_dir, "yhigh_test.npy")))
    space = SearchSpace.unit_cube(d)
    tf_kw = cfg.get('transform')
    make_tf = lambda: None if tf_kw is None else OutputTransform(**tf_kw)    # a fresh one per run

    def noisy(levels):
        rng = np.random.default_rng([rep, 1])
        return [_noisy_oracle(cfg['oracles'][l], noise_sd[l], rng) for l in levels]

    def evaluate(bo, model):
        T_m = model.L - 1
        x_in, _ = bl.recommend(model, bo.X[T_m])
        out = {'regret_in': float(f_true(x_in[None])[0] - f_star)}
        if cfg['record_global']:
            x_gl, _ = bl.recommend(model, bo.X[T_m], 'global', space=space, rng=np.random.default_rng([rep, 2]),
                                   n_screen=128, n_starts=2, maxiter=50)
            out['regret_gl'] = float(f_true(x_gl[None])[0] - f_star)
        # in the model's (transformed) units; identical to raw units without a transform
        y_ref = y_test if tf_kw is None else bo.transform.transform(y_test)
        out['rmse'] = float(np.sqrt(np.mean((model.predict(X_test, level=-1)[0].ravel() - y_ref) ** 2)))
        return out

    results = {}
    with threadpool_limits(limits=1, user_api='blas'):
        for mname, params in cfg['models'].items():
            kw = {**params, 'n_jobs': 1, 'verbose': False}
            make = lambda kw=kw: MF_RFF_bayes(d, seed=rep, **kw)
            for crit in cfg['criteria']:
                t0 = time.perf_counter()
                _, hist = bl.run_bo_loop(make, space, noisy(range(L)), costs, budget, X_list, y_init=y_list,
                                         criterion=crit, seed=rep, transform=make_tf(), evaluate=evaluate,
                                         select_kw=cfg['select_kw'])
                r = _bo_records(hist, f_true, f_star)
                r['time'] = time.perf_counter() - t0
                results[f"{mname} {CRIT_LABEL[crit]}"] = r

        if 'l1_logei' in cfg['baselines']:
            first = next(iter(cfg['models'].values()))
            kw = {k: v for k, v in first.items() if k not in ('linear', 'eta_bounds_f')}
            kw.update(n_jobs=1, verbose=False)
            for k in ('m_min', 'feature_mults', 'nuggets'):          # per-level lists: the target's entry
                if isinstance(kw.get(k), (list, tuple)):
                    kw[k] = kw[k][-1]
            make = lambda: MF_RFF_bayes(d, seed=rep, **kw)
            t0 = time.perf_counter()
            _, hist = bl.run_bo_loop(make, space, noisy([T]), [costs[T]], budget, [X_list[T]], y_init=[y_list[T]],
                                     criterion='logei', seed=rep, transform=make_tf(), evaluate=evaluate,
                                     select_kw=cfg['select_kw'])
            r = _bo_records(hist, f_true, f_star)
            r['levels'] = np.full(len(r['levels']), T)
            r['time'] = time.perf_counter() - t0
            results[REF_METHOD] = r

        if 'random' in cfg['baselines']:
            t0 = time.perf_counter()
            recs = random_search(noisy([T])[0], f_true, f_star, costs[T], budget, X_list[T],
                                 np.random.default_rng([rep, 3]), d, T)
            results['random'] = {**_baseline_records(recs), 'time': time.perf_counter() - t0}

        if 'hyperband' in cfg['baselines']:
            t0 = time.perf_counter()
            recs = hyperband(noisy(range(L)), f_true, f_star, costs, budget, np.random.default_rng([rep, 4]), d)
            results['hyperband'] = {**_baseline_records(recs), 'time': time.perf_counter() - t0}

        for b, label in GP_BASELINES.items():
            if b not in cfg['baselines']:
                continue
            from harness.bo_gp import run_gp_loop
            if b == 'gp_logei':          # target data only, as L=1 LogEI
                args = (noisy([T]), [costs[T]], budget, [X_list[T]], [y_list[T]])
            else:                        # the full multi-fidelity design, as the MF methods
                args = (noisy(range(L)), costs, budget, X_list, y_list)
            r = run_gp_loop(b[3:], d, *args, f_true, f_star, transform=tf_kw, X_test=X_test, y_test=y_test,
                            seed=rep, record_global=cfg['record_global'])
            if b == 'gp_logei':
                r['levels'] = np.full(len(r['levels']), T)
            results[label] = r
    return results


def _replicate_job(rep, cfg, path):
    """Runs one replicate and saves it (worker entry point)."""
    t0 = time.perf_counter()
    res = _run_replicate(rep, cfg)
    with open(path, 'wb') as fh:
        pickle.dump({'signature': cfg['signature'], 'results': res}, fh)
    return rep, time.perf_counter() - t0


# =====================================================================
# Study
# =====================================================================
def _on_grid_nan(spent, values, grid):
    """Step function on the grid; NaN before the first record (no recommendation yet)."""
    idx = np.searchsorted(spent, grid, side='right') - 1
    out = np.asarray(values, dtype=float)[np.clip(idx, 0, None)]
    out[idx < 0] = np.nan
    return out


def run_bo_experiment(name, d, oracles, f_star, costs, N_init, budget, models, criteria,
                      baselines=('l1_logei', 'random', 'hyperband'), n_replicates=20, noise_frac=0.05,
                      data_seed=0, n_rep_data=100, plot_dir=None, out_name="bo", select_kw=None,
                      record_global=True, n_workers=1, transform=None, data_name=None):
    """
    name      : problem name (data folder Data/<name>_noisy/bo_<N...>; default plot_dir plots/<name>_noisy).
    d         : input dimension; oracles: L noise-free functions on [0, 1]^d, low -> high fidelity.
    f_star    : minimum of the target.
    costs     : (L,) cost per evaluation; budget: total cost, initial design included.
    N_init    : initial design sizes per level (non-nested LHS per replicate).
    models    : {label: MF_RFF_bayes kwargs} (d, seed, n_jobs and verbose are set here).
    criteria  : criteria of bo.loop.CRITERIA, run with every model.
    baselines : any of 'l1_logei', 'random', 'hyperband', 'gp_logei', 'gp_mf_logei'.
    n_replicates, n_rep_data : replicates run (1..n_replicates) and replicates of initial designs
                written to the data folder (so a later, larger study reuses the folder).
    select_kw : options of bo.loop.bo_select. record_global: also track the global recommendation.
    n_workers : parallel processes over replicates.
    transform : None, or bo.transforms.OutputTransform kwargs (e.g. dict(kind='log', cap=1.0)) for
                the BO methods' models; regret stays in raw units, the RMSE is in model units.
    data_name : data and plot folder stem (default f"{name}_noisy").
    Returns {method: list of per-replicate records}.
    """
    from joblib import Parallel, delayed

    L = len(costs)
    stem = data_name or f"{name}_noisy"
    data_dir = under_root(os.path.join("Data", stem, "bo_" + "_".join(map(str, N_init))))
    plot_dir = plot_dir or os.path.join("plots", stem)
    out_dir = os.path.join(under_root(plot_dir), out_name)
    rep_dir = os.path.join(out_dir, "reps")
    os.makedirs(rep_dir, exist_ok=True)
    make_noisy_data(data_dir, oracles, d, list(N_init), max(n_rep_data, n_replicates), noise_frac=noise_frac,
                    seed=data_seed, al_settings=[*costs, budget])
    init_cost = float(np.dot(costs, N_init))
    sig = _settings_signature(name, d, costs, N_init, budget, models, criteria, baselines, noise_frac,
                              data_seed, select_kw, record_global, transform)
    cfg = dict(d=d, costs=list(map(float, costs)), budget=float(budget), oracles=list(oracles), f_star=float(f_star),
               models=models, criteria=list(criteria), baselines=list(baselines), data_dir=data_dir,
               select_kw=dict(select_kw or {}), record_global=record_global, signature=sig,
               transform=None if transform is None else dict(transform))
    methods = method_names(models, criteria, baselines)
    print(f"BO study '{name}': d={d}, L={L}, costs {list(costs)}, N_init {list(N_init)} (cost {init_cost:g}), "
          f"budget {budget:g}, {n_replicates} replicates, {len(methods)} methods, {n_workers} worker(s)\n"
          f"  methods: {methods}\n  data: {data_dir}\n  output: {out_dir}")

    paths = {r: os.path.join(rep_dir, f"rep{r:03d}.pkl") for r in range(1, n_replicates + 1)}
    todo = []
    for r, p in paths.items():
        if os.path.exists(p):
            with open(p, 'rb') as fh:
                if pickle.load(fh)['signature'] != sig:
                    raise FileExistsError(f"{p} was produced with other settings; delete {rep_dir} to rerun.")
        else:
            todo.append(r)
    print(f"  {n_replicates - len(todo)} replicate(s) already done, {len(todo)} to run")
    t_start = time.perf_counter()
    if todo:
        jobs = (delayed(_replicate_job)(r, cfg, paths[r]) for r in todo)
        for rep, sec in Parallel(n_jobs=n_workers, backend='loky', return_as='generator_unordered')(jobs):
            print(f"  replicate {rep} done in {sec / 60:.1f} min ({(time.perf_counter() - t_start) / 60:.1f} min elapsed)")

    results = {m: [] for m in methods}
    for r in sorted(paths):
        with open(paths[r], 'rb') as fh:
            res = pickle.load(fh)['results']
        for m in methods:
            results[m].append(res[m])
    summarize(results, methods, costs, budget, out_dir, name, init_cost)
    return results


def merge_studies(plot_dir, out_names, out_name, costs, budget, name, init_cost):
    """
    Joins finished studies of one problem (same data folder, so the same designs and noise streams per
    replicate) into one summary in <plot_dir>/<out_name>/: the replicates present in every study, the
    methods in study order. A method run in several studies (e.g. the reference) is checked to agree
    and taken from the first. Returns {method: list of per-replicate records}.
    """
    import glob
    base = under_root(plot_dir)
    per_study = []
    for o in out_names:
        reps = {}
        for p in sorted(glob.glob(os.path.join(base, o, "reps", "rep*.pkl"))):
            with open(p, 'rb') as fh:
                reps[int(os.path.basename(p)[3:-4])] = pickle.load(fh)['results']
        if not reps:
            raise FileNotFoundError(f"No finished replicates in {os.path.join(base, o)}.")
        per_study.append(reps)
    common = sorted(set.intersection(*(set(r) for r in per_study)))
    methods, results = [], {}
    for o, reps in zip(out_names, per_study):
        for m in reps[common[0]]:
            recs = [reps[r][m] for r in common]
            if m in results:
                diff = max(float(np.nanmax(np.abs(a['regret_in'] - b['regret_in']))) if len(a['regret_in']) == len(b['regret_in'])
                           else np.inf for a, b in zip(results[m], recs))
                print(f"  {m}: also in '{o}', max |regret_in difference| over replicates {diff:.3g} (kept the first)")
                continue
            methods.append(m)
            results[m] = recs
    out_dir = os.path.join(base, out_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Merged {out_names} -> {out_dir}: {len(common)} common replicates, methods {methods}")
    summarize(results, methods, costs, budget, out_dir, name, init_cost)
    return results


def summarize(results, methods, costs, budget, out_dir, name, init_cost):
    """Console summary, paired comparison, plots and npz for a finished study."""
    import warnings
    with warnings.catch_warnings():
        # nan-statistics over cost-grid points before a method's first record (all NaN by design)
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        _summarize(results, methods, costs, budget, out_dir, name, init_cost)


def _summarize(results, methods, costs, budget, out_dir, name, init_cost):
    L = len(costs)
    n_rep = len(results[methods[0]])
    grid = np.linspace(0.0, budget, 401)
    curves = {m: {k: np.array([_on_grid_nan(r['spent'], r[k], grid) for r in results[m]]) for k in METRICS}
              for m in methods}
    final = {m: {k: np.array([r[k][-1] for r in results[m]]) for k in METRICS} for m in methods}
    half = {m: {k: curves[m][k][:, np.searchsorted(grid, budget / 2)] for k in METRICS} for m in methods}
    run = np.asarray(costs, float)
    share = {}
    for m in methods:
        s = np.array([np.bincount(r['levels'], weights=run[r['levels']], minlength=L) for r in results[m]])
        share[m] = s / np.maximum(s.sum(axis=1, keepdims=True), _TINY)
    times = {m: np.array([r['time'] for r in results[m]]) for m in methods}
    fallbacks = {m: int(sum(r['n_fallback'] for r in results[m])) for m in methods}

    print(f"\nAt the budget ({budget:g}), median [IQR] over {n_rep} replicates:")
    for m in methods:
        line = f"  {m:14s}"
        for k in METRICS:
            v = final[m][k]
            if np.all(np.isnan(v)):
                continue
            q = np.nanpercentile(v, [25, 50, 75])
            line += f" | {k} {q[1]:.3g} [{q[0]:.3g}, {q[2]:.3g}]"
        line += (f" | cost share per level {np.round(share[m].mean(axis=0), 2).tolist()} | "
                 f"{times[m].mean() / 60:.1f} min/rep" + (f" | {fallbacks[m]} fallback(s)" if fallbacks[m] else ""))
        print(line)

    ref = REF_METHOD if REF_METHOD in methods else methods[0]
    others = [m for m in methods if m != ref]
    print(f"\nPaired comparison against {ref} (ratio = method / {ref}; < 1: method better)")
    paired = {}
    for m in others:
        for k in ('regret_in', 'regret_gl'):
            for when, vals in (("half budget", half), ("budget", final)):
                a, b = vals[ref][k], vals[m][k]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 2:
                    continue
                s = _paired_summary(a[ok], b[ok])
                paired[(m, k, when)] = s
                print(f"  {m:14s} {k:9s} at the {when:11s}: better in {s['wins']}/{s['n']} | median ratio "
                      f"{s['median_ratio']:.3g} | geometric-mean ratio {s['gm_ratio']:.3g} "
                      f"[95% CI {s['gm_ci'][0]:.3g}, {s['gm_ci'][1]:.3g}] | Wilcoxon p {s['p_wilcoxon']:.3g}")

    _plots(curves, final, share, methods, ref, others, grid, budget, out_dir, name, n_rep, L, init_cost)

    npz = {'grid': grid, 'costs': np.asarray(costs, float), 'budget': budget, 'methods': np.array(methods)}
    for m in methods:
        for k in METRICS:
            npz[f"{m}_{k}_on_grid"] = curves[m][k]
            npz[f"{m}_{k}_final"] = final[m][k]
        npz[f"{m}_cost_share"] = share[m]
        npz[f"{m}_time"] = times[m]
        for rep, r in enumerate(results[m], start=1):
            for k in ('spent', *METRICS, 'levels'):
                npz[f"{m}_rep{rep}_{k}"] = r[k]
    path = os.path.join(out_dir, "bo_results.npz")
    np.savez(path, **npz)
    print(f"Saved {path}")


def _style(m):
    """(colour, linestyle) of a method: hue by criterion / baseline, solid non-linear, dashed linear."""
    if m in HUE:                                     # baselines first: 'L=1 LogEI' must not match ' LogEI'
        return HUE[m], '-'
    for crit in ('MF-LogEI', 'MF-EI', 'LogEI', 'EI'):
        if m.endswith(' ' + crit):
            return HUE[crit], ('--' if m.split(' ')[0] == 'l' else '-')
    return HUE[m], '-'


def _axes_style(ax, title, ylabel, xlabel=None):
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def _plots(curves, final, share, methods, ref, others, grid, budget, out_dir, name, n_rep, L, init_cost):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=_style(m)[0], linestyle=_style(m)[1], linewidth=1.8) for m in methods]

    # ---- comparison: median vs cost (top), at the budget (bottom)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    for j, k in enumerate(METRICS):
        ax = axes[0, j]
        for m in methods:
            if np.all(np.isnan(curves[m][k])):
                continue
            c, ls = _style(m)
            with np.errstate(all='ignore'):
                med = np.nanmedian(np.maximum(curves[m][k], _TINY), axis=0)
            ax.step(grid, med, where='post', color=c, linestyle=ls, linewidth=1.6)
        ax.axvline(init_cost, color=INK2, linewidth=0.8, linestyle=':')
        ax.set_yscale('log')
        _axes_style(ax, f"{METRIC_LABELS[k]}: median over {n_rep} replicates", METRIC_LABELS[k], 'cost spent')
        ax = axes[1, j]
        ms = [m for m in methods if not np.all(np.isnan(final[m][k]))]
        data = [np.maximum(final[m][k][np.isfinite(final[m][k])], _TINY) for m in ms]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={'color': INK, 'linewidth': 1.2},
                        whiskerprops={'color': INK2}, capprops={'color': INK2},
                        flierprops={'marker': 'o', 'markersize': 3, 'markerfacecolor': INK2, 'markeredgecolor': 'none'})
        for patch, m in zip(bp['boxes'], ms):
            c, ls = _style(m)
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
            patch.set_edgecolor(c)
            patch.set_linestyle(ls)
        ax.set_xticks(range(1, len(ms) + 1), ms, rotation=45, ha='right', fontsize=8)
        ax.set_yscale('log')
        _axes_style(ax, f"{METRIC_LABELS[k]} at the budget ({budget:g})", METRIC_LABELS[k])
    fig.legend(handles, methods, loc='upper center', ncol=min(6, len(methods)), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.925, f"{name}: hue = criterion or baseline, dashed = linear link, solid = non-linear; "
             f"dotted line = cost of the initial design ({init_cost:g})", ha='center', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(os.path.join(out_dir, "bo_comparison.png"), dpi=130, facecolor='white')
    plt.close(fig)

    # ---- paired log10 ratio to the reference vs cost (needs a second method)
    if others:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
        for ax, k in zip(axes, ('regret_in', 'regret_gl')):
            for m in others:
                c, ls = _style(m)
                with np.errstate(all='ignore'):
                    lr = np.log10(np.maximum(curves[m][k], _TINY) / np.maximum(curves[ref][k], _TINY))
                    med = np.nanmedian(lr, axis=0)
                ax.step(grid, med, where='post', color=c, linestyle=ls, linewidth=1.6)
            ax.axhline(0.0, color=INK, linewidth=0.8)
            _axes_style(ax, f"{METRIC_LABELS[k]}: paired log10 ratio to {ref}, median (below 0 = better)",
                        f"log10(regret / regret of {ref})", 'cost spent')
        fig.legend([h for h, m in zip(handles, methods) if m != ref], others, loc='upper center',
                   ncol=min(5, len(others)), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.savefig(os.path.join(out_dir, "bo_paired.png"), dpi=130, facecolor='white')
        plt.close(fig)

    # ---- share of the acquisition cost per level
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(methods) + 1.6))
    left = np.zeros(len(methods))
    mean_share = np.array([share[m].mean(axis=0) for m in methods])
    for l in range(L):
        ax.barh(range(len(methods)), mean_share[:, l], left=left, color=LEVEL_RAMP[l], height=0.62,
                edgecolor='white', linewidth=2, label=f"level {l}" + (" (target)" if l == L - 1 else ""))
        left += mean_share[:, l]
    ax.set_yticks(range(len(methods)), methods, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    _axes_style(ax, f"{name}: share of the acquisition cost per level (mean over {n_rep} replicates)",
                '', 'share of cost')
    ax.legend(frameon=False, fontsize=8, ncol=L, loc='upper center', bbox_to_anchor=(0.5, -0.06 - 0.6 / len(methods)))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bo_levels.png"), dpi=130, facecolor='white')
    plt.close(fig)
    saved = ("bo_comparison.png",) + (("bo_paired.png",) if others else ()) + ("bo_levels.png",)
    print("Saved " + ", ".join(os.path.join(out_dir, f) for f in saved))
