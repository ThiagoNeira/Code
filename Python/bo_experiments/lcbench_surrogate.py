# lcbench_surrogate.py
"""
Stage P2 of the testing roadmap (bo/CLAUDE.md): surrogate test on LCBench (harness/lcbench.py).
There is no BO loop. The models are fitted on random subsets shaped like BO data and predict the
final validation balanced error of the held-out configurations.

Levels are epoch prefixes, as in the replay. A configuration observed at level l also has every
lower level, from the same curve:
  L = 2 : epochs {5, 51},      costs {5/51, 1}
  L = 3 : epochs {5, 17, 51},  costs {5/51, 17/51, 1}

Training sets. Each repeat draws one permutation of the 2000 configurations. Every design starts
with the same `full` configurations (all levels observed). The two sizes, small and large, have the
same total cost (in full trainings) in every design:
    size   L = 2: full + low-only    L = 3: full + mid-only + low-only    target only    cost
    small        8 + 32                    8 + 6 + 12                         11          ~11.1
    large       16 + 64                   16 + 12 + 24                        22          ~22.3
The target-only designs (11 or 22 full curves) start with the same `full` configurations. Every
model is scored on the configurations that none of the designs use (1920 or 1840 of them).

Models (the settings of the BO arms):
  rff_nl, rff_l : MF_RFF_bayes with the non-linear / linear link (bo_settings.MODELS), L = 2 and L = 3
  gp_mf         : BoTorch SingleTaskMultiFidelityGP, fidelity input s = epochs / 51 (as harness/bo_gp.py)
  rff_l1        : MF_RFF_bayes with one level (the 'L=1 LogEI' surrogate), target-only design
  gp_sf         : BoTorch SingleTaskGP (the 'GP LogEI' surrogate), target-only design
The outputs go through the BO output transform, log of the error capped at 1, refitted on each
training set. Scores are computed in those units, on the target, with each model's predictive mean
and total predictive variance (observation noise included), treated as Gaussian:
  rmse_all, rmse_top : RMSE over the test set / its true best 10%
  rho_all, rho_top   : Spearman correlation of the predicted mean with the truth, likewise
  regret             : raw error of the test configuration with the best predicted mean, minus the
                       best test error (what a pure exploitation step would lose)
  nll, crps, cov90   : Gaussian NLL, CRPS, and coverage of the central 90% interval (target 0.90)

Run from Python/:
    python -m bo_experiments.lcbench_surrogate [--reps N] [--workers K] [--pilot] [--out NAME]
--pilot uses 2 datasets x 2 repeats (output 'surrogate_pilot'). Output: per-fit rows in
Data/lcbench/<out>.json, and summary tables on stdout (median over datasets of the mean over
repeats, overall and by dataset group from fidelity.json; paired comparisons with the Wilcoxon
signed-rank test over datasets).

Settings study (option 1 after P2: why MF-RFF trails the GP on small data):
    python -m bo_experiments.lcbench_surrogate --variant NAME [--workers K]
    python -m bo_experiments.lcbench_surrogate --compare NAME [NAME ...]
--variant refits only the MF-RFF models that matter (rff_l1, rff_nl_L2, rff_l_L2) with the BO
settings changed as in VARIANTS, on the same subsets and seeds as the P2 run. It writes
Data/lcbench/surrogate_<NAME>.json and logs the tuned hyperparameters of every fit: log10 eta per
level (for a non-linear link the last entry is the f input), log10 lambda per level, m per level,
and the share of bandwidths / nuggets at their box bounds. --compare prints the variants side by
side against the GP rows of the P2 run (Data/lcbench/surrogate.json), which need no refit because
the subsets are identical.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
import argparse
import json
import os
import time
import warnings

import numpy as np
from scipy.stats import norm, spearmanr, wilcoxon

from harness import lcbench as lc
from paths import DATA

# The BO settings P2 ran with (bo_settings.BAYES_BO before the P2 decision), frozen here so the P2
# results and every variant stay reproducible after BAYES_BO changed to m_min=300 and the Gamma prior.
_P2_BASE = dict(n_restarts=5, n_samples=500, tune_nugget=True, nugget_bounds=(-8, 0),
                eta_bounds=None, eta_bounds_f=None, m_min=100)
MODELS = {'nl': dict(linear=False, **_P2_BASE), 'l': dict(linear=True, **_P2_BASE)}

LEVELS = {2: [5, 51], 3: [5, 17, 51]}
SIZES = {'small': dict(full=8, low2=32, mid3=6, low3=12, sf=11),
         'large': dict(full=16, low2=64, mid3=12, low3=24, sf=22)}
TRANSFORM = dict(kind='log', cap=1.0)
TOP = 0.10
METRICS = ('rmse_all', 'rmse_top', 'rho_all', 'rho_top', 'regret', 'nll', 'crps', 'cov90')
LOWER_BETTER = {'rmse_all', 'rmse_top', 'regret', 'nll', 'crps'}
Z90 = norm.ppf(0.95)

# Settings study: each variant changes the BO settings (bo_settings.MODELS) of the MF-RFF models
VARIANTS = {
    'baseline': {},
    'nugget_floor': dict(nugget_bounds=(-4.0, 0.0)),
    'matern52': dict(kernel='matern52'),
    'm300': dict(m_min=300),
    'restarts10': dict(n_restarts=10),
    # set from the baseline's tuned values: few-point fits reach log10 eta ~ 2 (90% quantile), level 0
    # with more data stays below ~1; the median nugget is log10 lam ~ -3.1, so a floor of -4 rarely binds
    'narrow_eta': dict(eta_bounds=(-2.0 - np.log10(7), 1.0)),     # wiggly side capped; inputs can still switch off
    'nugget_floor2': dict(nugget_bounds=(-2.0, 0.0)),
    # the 90% range of the MF GP's length-scale prior, Gamma(3, 6): l in [0.136, 1.049], i.e.
    # log10 eta in [-0.34, 1.43] (kernel exp(-eta r^2), l = 1/sqrt(2 eta)); no input can switch off
    'gp_box': dict(eta_bounds=(-0.34, 1.43)),
    # combination (step 3): the two variants that helped calibration, gp_box and Matern 5/2
    'gp_box_matern52': dict(eta_bounds=(-0.34, 1.43), kernel='matern52'),
    # the soft version of gp_box: MAP tuning with the MF GP's Gamma(3, 6) length-scale prior, generic
    # box (docs/hyperprior_design.pdf)
    'prior_gamma': dict(bandwidth_prior=(3.0, 6.0)),
    'prior_gamma_matern52': dict(bandwidth_prior=(3.0, 6.0), kernel='matern52'),
    # BoTorch's SingleTaskGP default, LogNormal(sqrt(2) + log(d)/2, sqrt(3)); mode l = 0.54 at d = 7
    'prior_lognormal': dict(bandwidth_prior='lognormal'),
    # tests whether more random features recover the coverage the LogNormal prior loses
    'prior_lognormal_m300': dict(bandwidth_prior='lognormal', m_min=300),
    'prior_lognormal_matern52_m300': dict(bandwidth_prior='lognormal', kernel='matern52', m_min=300),
    # tests whether more features let the short Gamma length-scales keep a good mean
    'prior_gamma_m300': dict(bandwidth_prior=(3.0, 6.0), m_min=300),
    # like-for-like with BoTorch's MF GP: Gamma(3, 6) length-scales and Matern 5/2
    'prior_gamma_matern52_m300': dict(bandwidth_prior=(3.0, 6.0), kernel='matern52', m_min=300),
    'prior_lognormal_matern52': dict(bandwidth_prior='lognormal', kernel='matern52'),
}
VARIANT_MODELS = ('rff_l1', 'rff_nl_L2', 'rff_l_L2')
AT_BOUND_TOL = 0.01                # log10 units


def rff_hyper(m, settings, d):
    """Tuned hyperparameters of a fitted MF_RFF_bayes and the share of them at their box bounds."""
    xb = settings.get('eta_bounds') or (-2.0 - np.log10(d), np.log10(5000.0) - np.log10(d))
    fb = settings.get('eta_bounds_f') or (-2.0, np.log10(500.0))
    nb = settings.get('nugget_bounds') or (-8.0, 0.0)
    le = [np.log10(np.asarray(e, float)) for e in m.eta]
    x = np.concatenate([v[:d] for v in le])
    f = np.array([v[d] for v in le if len(v) > d])
    ll = np.log10(np.asarray(m.lam, float))
    t = AT_BOUND_TOL
    return dict(log10_eta=[v.tolist() for v in le], log10_lam=ll.tolist(), m=[int(v) for v in m.m],
                eta_lo=float(np.mean(x <= xb[0] + t)), eta_hi=float(np.mean(x >= xb[1] - t)),
                f_at_bound=float(np.mean((f <= fb[0] + t) | (f >= fb[1] - t))) if len(f) else np.nan,
                lam_lo=float(np.mean(ll <= nb[0] + t)), lam_hi=float(np.mean(ll >= nb[1] - t)))


def designs(size, perm):
    """Configuration indices per design: {'L2': [lev0, lev1], 'L3': [lev0, lev1, lev2], 'L1': [target]}, test."""
    s = SIZES[size]
    f = perm[:s['full']]
    L2_low = perm[s['full']:s['full'] + s['low2']]
    L3_mid = perm[s['full']:s['full'] + s['mid3']]
    L3_low = perm[s['full'] + s['mid3']:s['full'] + s['mid3'] + s['low3']]
    used = max(s['full'] + s['low2'], s['full'] + s['mid3'] + s['low3'], s['sf'])
    return ({'L2': [np.r_[f, L2_low], f],
             'L3': [np.r_[f, L3_mid, L3_low], np.r_[f, L3_mid], f],
             'L1': [perm[:s['sf']]]},
            perm[used:])


def scores(mu, var, t, err):
    """Scores of a Gaussian predictive (mu, var) of the transformed target t; err: raw target errors."""
    mu, sd, t = np.ravel(mu), np.sqrt(np.maximum(np.ravel(var), 1e-300)), np.ravel(t)
    k = max(2, int(round(TOP * len(t))))
    top = np.argsort(t, kind='stable')[:k]
    z = (t - mu) / sd
    return dict(rmse_all=float(np.sqrt(np.mean((mu - t) ** 2))),
                rmse_top=float(np.sqrt(np.mean((mu[top] - t[top]) ** 2))),
                rho_all=float(spearmanr(mu, t).statistic),
                rho_top=float(spearmanr(mu[top], t[top]).statistic),
                regret=float(err[int(np.argmin(mu))] - err.min()),
                nll=float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2)),
                crps=float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)))),
                cov90=float(np.mean(np.abs(z) <= Z90)))


def fit_rff(settings, X_list, y_list, X_test, seed):
    from model.MF_RFF_Bayes import MF_RFF_bayes
    m = MF_RFF_bayes(X_list[0].shape[1], seed=seed, **{**settings, 'n_jobs': 1, 'verbose': False})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m.fit(X_list, y_list)
    mu, var = m.predict(X_test, level=-1)[:2]
    return mu, var, m


def fit_gp(X_list, y_list, s_lev, X_test):
    """BoTorch GP as in harness/bo_gp.py: maximizes -y; SingleTaskGP for one level, else the MF GP."""
    import torch
    from botorch.models import SingleTaskGP, SingleTaskMultiFidelityGP
    from botorch.models.transforms import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    dt, d, L = torch.double, X_list[0].shape[1], len(X_list)
    if L == 1:
        tX = torch.as_tensor(X_list[0], dtype=dt)
        tY = torch.as_tensor(-y_list[0], dtype=dt)[:, None]
        model = SingleTaskGP(tX, tY, outcome_transform=Standardize(m=1))
        Xq = torch.as_tensor(X_test, dtype=dt)
    else:
        tX = torch.cat([torch.as_tensor(np.column_stack([X_list[l], np.full(len(X_list[l]), s_lev[l])]), dtype=dt)
                        for l in range(L)])
        tY = torch.as_tensor(-np.concatenate(y_list), dtype=dt)[:, None]
        model = SingleTaskMultiFidelityGP(tX, tY, iteration_fidelity=d, outcome_transform=Standardize(m=1))
        Xq = torch.as_tensor(np.column_stack([X_test, np.ones(len(X_test))]), dtype=dt)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    model.eval()
    with torch.no_grad():
        post = model.posterior(Xq, observation_noise=True)
        mu, var = -post.mean.ravel().numpy(), post.variance.ravel().numpy()
    return mu, var


def run_subset(name, ds_idx, size, rep, variant=None):
    """
    All models on one random subset of one dataset; returns a list of rows. With a variant (see
    VARIANTS), only VARIANT_MODELS, with the changed settings and their tuned hyperparameters.
    """
    import torch
    from threadpoolctl import threadpool_limits
    from bo.transforms import OutputTransform
    torch.set_num_threads(1)
    ds = lc.load(name)
    U, err = ds['U'], lc.balanced_error(ds, 'val')
    rng = np.random.default_rng([ds_idx, list(SIZES).index(size), rep])
    perm = rng.permutation(len(U))
    des, test = designs(size, perm)
    X_test, e_test = U[test], err[test, lc.FINAL]
    rows = []

    def record(model, L, mu, var, tf, t0, error=None, hyper=None):
        row = dict(dataset=name, size=size, rep=rep, model=model, L=L, fit_s=time.perf_counter() - t0)
        if variant is not None:
            row['variant'] = variant
        if error is None:
            row.update(scores(mu, var, tf.transform(e_test), e_test))
            if hyper:
                row.update(hyper)
        else:
            row.update({m: np.nan for m in METRICS}, error=error)
        rows.append(row)

    override = {} if variant is None else VARIANTS[variant]
    level_sets = (('L2', 2), ('L3', 3), ('L1', 1)) if variant is None else (('L2', 2), ('L1', 1))
    with threadpool_limits(limits=1, user_api='blas'):
        for key, L in level_sets:
            epochs = LEVELS[L] if L > 1 else [lc.FINAL]
            X_list = [U[ix] for ix in des[key]]
            y_raw = [err[ix, e] for ix, e in zip(des[key], epochs)]
            tf = OutputTransform(**TRANSFORM).fit(y_raw)
            y_list = [tf.transform(y) for y in y_raw]
            s_lev = np.array(epochs, float) / lc.FINAL
            models = ([('rff_nl', MODELS['nl']), ('rff_l', MODELS['l']), ('gp_mf', None)] if L > 1
                      else [('rff_l1', MODELS['nl']), ('gp_sf', None)])
            if variant is not None:                          # MF-RFF only, with the variant's settings
                models = [(mn, {**s, **override}) for mn, s in models if s is not None]
            for mname, settings in models:
                t0 = time.perf_counter()
                try:
                    if settings is None:
                        mu, var = fit_gp(X_list, y_list, s_lev, X_test)
                        record(mname, L, mu, var, tf, t0)
                    else:
                        mu, var, m = fit_rff(settings, X_list, y_list, X_test, seed=1000 * rep + ds_idx)
                        record(mname, L, mu, var, tf, t0, hyper=rff_hyper(m, settings, U.shape[1]))
                except Exception as e:                       # noqa: BLE001 (any fit failure is recorded)
                    record(mname, L, None, None, tf, t0, error=f"{type(e).__name__}: {e}")
    return rows


def _label(r):
    return r['model'] if r['L'] == 1 else f"{r['model']}_L{r['L']}"


def summarize(rows, groups):
    labels = ['rff_nl_L2', 'rff_l_L2', 'gp_mf_L2', 'rff_nl_L3', 'rff_l_L3', 'gp_mf_L3', 'rff_l1', 'gp_sf']
    names = sorted({r['dataset'] for r in rows}, key=str.lower)
    fails = [r for r in rows if 'error' in r]
    if fails:
        print(f"\n{len(fails)} failed fits, e.g. {fails[0]['dataset']} {_label(fails[0])}: {fails[0]['error']}")
    # per (size, label, dataset): mean over repeats
    tab = {}
    for r in rows:
        tab.setdefault((r['size'], _label(r), r['dataset']), []).append([r[m] for m in METRICS] + [r['fit_s']])
    mean = {k: np.nanmean(np.array(v, float), axis=0) for k, v in tab.items()}
    for size in SIZES:
        for gname, members in [('all', names)] + [(g, [n for n in names if n in groups.get(g, [])])
                                                  for g in ('informative', 'uninformative')]:
            if not members:
                continue
            print(f"\n{size}, {gname} datasets ({len(members)}): median over datasets of the mean over repeats")
            print(f"  {'model':10s} " + " ".join(f"{m:>9s}" for m in METRICS) + "    fit s")
            for lab in labels:
                M = np.array([mean[(size, lab, n)] for n in members if (size, lab, n) in mean])
                if len(M):
                    med = np.nanmedian(M, axis=0)
                    print(f"  {lab:10s} " + " ".join(f"{v:9.4f}" for v in med[:-1]) + f"  {med[-1]:7.2f}")
    pairs = [('rff_nl_L2', 'gp_mf_L2'), ('rff_l_L2', 'gp_mf_L2'), ('rff_nl_L2', 'rff_l_L2'),
             ('rff_nl_L3', 'rff_nl_L2'), ('gp_mf_L2', 'gp_sf'), ('rff_nl_L2', 'rff_l1'), ('rff_l1', 'gp_sf')]
    for size in SIZES:
        print(f"\n{size}: paired over datasets, 'wins' = datasets where A beats B (mean over repeats); "
              "p = Wilcoxon signed-rank")
        print(f"  {'A vs B':24s} " + " ".join(f"{m:>15s}" for m in ('rmse_top', 'rho_top', 'regret', 'crps')))
        for a, b in pairs:
            cells = []
            for m in ('rmse_top', 'rho_top', 'regret', 'crps'):
                j = METRICS.index(m)
                va = np.array([mean[(size, a, n)][j] for n in names if (size, a, n) in mean and (size, b, n) in mean])
                vb = np.array([mean[(size, b, n)][j] for n in names if (size, a, n) in mean and (size, b, n) in mean])
                ok = np.isfinite(va) & np.isfinite(vb)
                diff = (vb - va) if m in LOWER_BETTER else (va - vb)        # > 0: A better
                wins = int(np.sum(diff[ok] > 0))
                p = wilcoxon(diff[ok]).pvalue if ok.sum() >= 6 and np.any(diff[ok] != 0) else np.nan
                cells.append(f"{wins:2d}/{ok.sum():2d} p={p:5.3f}")
            print(f"  {a + ' vs ' + b:24s} " + " ".join(f"{c:>15s}" for c in cells))


def _wilcoxon_cell(va, vb, lower_better):
    """'wins/n p=..' of A over B, paired over datasets."""
    ok = np.isfinite(va) & np.isfinite(vb)
    diff = (vb - va) if lower_better else (va - vb)
    wins = int(np.sum(diff[ok] > 0))
    p = wilcoxon(diff[ok]).pvalue if ok.sum() >= 6 and np.any(diff[ok] != 0) else np.nan
    return f"{wins:2d}/{ok.sum():2d} p={p:5.3f}"


def compare(variants):
    """The variants' MF-RFF models side by side, against the GP rows of the P2 run (same subsets)."""
    p2 = json.loads((DATA / "lcbench" / "surrogate.json").read_text())['rows']
    gp = [r for r in p2 if (r['model'], r['L']) in (('gp_mf', 2), ('gp_sf', 1))]
    ref = {'rff_l1': 'gp_sf', 'rff_nl_L2': 'gp_mf_L2', 'rff_l_L2': 'gp_mf_L2'}
    show = ('rmse_top', 'regret', 'crps', 'nll', 'cov90')

    def per_dataset(rows):
        tab = {}
        for r in rows:
            if 'error' not in r:
                tab.setdefault((r['size'], _label(r), r['dataset']), []).append(r)
        return tab

    gtab = per_dataset(gp)
    names = sorted({k[2] for k in gtab}, key=str.lower)
    for size in SIZES:
        print(f"\n{size}: median over datasets of the mean over repeats; 'vs GP' = datasets where MF-RFF beats "
              "the GP of the same data (gp_sf for rff_l1, gp_mf_L2 for L = 2), Wilcoxon p; at-bound shares over fits")
        print(f"  {'variant':13s} {'model':10s} " + " ".join(f"{m:>8s}" for m in show)
              + f"  {'vs GP: regret':>15s} {'vs GP: crps':>15s}   eta_lo eta_hi f_bnd lam_lo lam_hi  fit s")
        for lab in ('gp_sf', 'gp_mf_L2'):
            M = np.array([[np.mean([r[m] for r in gtab[(size, lab, n)]]) for m in show] for n in names])
            print(f"  {'(P2 GP)':13s} {lab:10s} " + " ".join(f"{v:8.4f}" for v in np.nanmedian(M, 0)))
        for v in variants:
            path = DATA / "lcbench" / f"surrogate_{v}.json"
            if not path.exists():
                print(f"  {v:13s} (no {path.name})")
                continue
            vtab = per_dataset(json.loads(path.read_text())['rows'])
            for lab in VARIANT_MODELS:
                keys = [n for n in names if (size, lab, n) in vtab]
                if not keys:
                    continue
                M = np.array([[np.mean([r[m] for r in vtab[(size, lab, n)]]) for m in show] for n in keys])
                G = np.array([[np.mean([r[m] for r in gtab[(size, ref[lab], n)]]) for m in show] for n in keys])
                H = np.array([[np.nanmean([r.get(h, np.nan) for r in vtab[(size, lab, n)]])
                               for h in ('eta_lo', 'eta_hi', 'f_at_bound', 'lam_lo', 'lam_hi', 'fit_s')] for n in keys])
                hm = np.nanmean(H, 0) if np.isfinite(H).any() else np.full(6, np.nan)
                cells = [_wilcoxon_cell(M[:, show.index(m)], G[:, show.index(m)], True) for m in ('regret', 'crps')]
                print(f"  {v:13s} {lab:10s} " + " ".join(f"{x:8.4f}" for x in np.nanmedian(M, 0))
                      + f"  {cells[0]:>15s} {cells[1]:>15s}   " + "  ".join(f"{x:5.2f}" for x in hm[:5])
                      + f"  {hm[5]:5.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--workers', type=int, default=max(1, min(16, (os.cpu_count() or 4) - 2)))
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--variant', choices=list(VARIANTS), default=None,
                    help="refit only the MF-RFF models with these settings (settings study)")
    ap.add_argument('--compare', nargs='+', default=None, metavar='VARIANT',
                    help="print the saved variants against the P2 GPs, then exit")
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
        return
    names = lc.names()
    if not names:
        raise SystemExit("No Data/lcbench/*.npz: run `python -m bo_experiments.lcbench_fidelity --convert` first.")
    groups = json.loads((DATA / "lcbench" / "fidelity.json").read_text()).get('groups', {})
    idx = {n: i for i, n in enumerate(names)}
    if a.pilot:
        names, a.reps = ['adult', 'credit-g'], 2
    default_out = 'surrogate' if a.variant is None else f'surrogate_{a.variant}'
    out = DATA / "lcbench" / f"{a.out or (default_out + '_pilot' if a.pilot else default_out)}.json"
    jobs = [(n, idx[n], size, rep, a.variant) for n in names for size in SIZES for rep in range(a.reps)]
    n_fits = 8 if a.variant is None else len(VARIANT_MODELS)
    print(f"P2 surrogate test{'' if a.variant is None else ', variant ' + a.variant}: {len(names)} datasets x "
          f"{len(SIZES)} sizes x {a.reps} repeats = {len(jobs)} subsets, {n_fits} fits each, {a.workers} workers")
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    rows = []
    meta = dict(levels=LEVELS, sizes=SIZES, variant=a.variant,
                settings=None if a.variant is None else VARIANTS[a.variant])
    for i, res in enumerate(Parallel(n_jobs=a.workers, backend='loky', return_as='generator_unordered')(
            delayed(run_subset)(*j) for j in jobs)):
        rows.extend(res)
        if (i + 1) % max(1, len(jobs) // 20) == 0 or i + 1 == len(jobs):
            print(f"  {i + 1}/{len(jobs)} subsets, {time.perf_counter() - t0:.0f}s", flush=True)
            out.write_text(json.dumps(dict(meta, rows=rows)))
    out.write_text(json.dumps(dict(meta, rows=rows)))
    if a.variant is None:
        summarize(rows, groups)
    elif not a.pilot:
        compare([a.variant])
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
