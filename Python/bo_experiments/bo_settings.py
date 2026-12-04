# bo_settings.py
"""
Settings shared by the BO study drivers (bo_noisy_<fn>.py), and their command line.

Models: MF_RFF_bayes with the BO settings of bo/CLAUDE.md (generic bandwidth boxes, nugget box
(-8, 0), m_min = 300, Gamma(3, 6) length-scale prior with MAP tuning, S = 500), non-linear ('nl')
and linear ('l') links. Every criterion runs with both models; the baselines are L=1 LogEI (the 'nl'
settings with one level), random search and Hyperband (harness/bo_experiment.py).

Since stage P2 (Dec 2026): m_min 100 -> 300 and bandwidth_prior='gamma' (LCBench surrogate test,
bo/CLAUDE.md). The synthetic and PD1 studies ran with m_min = 100 and no prior; their settings
signatures differ, so they cannot be merged with new runs.

Command line of every driver:
    --reps N      replicates 1..N (default 20)
    --workers K   parallel processes over replicates (default: CPU count - 2, at most 16)
    --out NAME    output subfolder of plots/<fn>_noisy (default 'bo')
    --pilot       2 replicates, output 'bo_pilot' (a quick check of the whole pipeline)
    --models, --criteria, --baselines   override MODELS (keys), CRITERIA and BASELINES. The settings
                  signature includes them, so give a new --out.
"""
import argparse
import os

BAYES_BO = dict(n_restarts=5, n_samples=500, tune_nugget=True, nugget_bounds=(-8, 0),
                eta_bounds=None, eta_bounds_f=None, m_min=300, bandwidth_prior='gamma')

MODELS = {
    'nl': dict(linear=False, **BAYES_BO),
    'l': dict(linear=True, **BAYES_BO),
}
CRITERIA = ('ei', 'logei', 'mf_logei')
BASELINES = ('l1_logei', 'random', 'hyperband')
SELECT_KW = dict(n_screen=512, n_starts=3, maxiter=100)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--reps', type=int, default=20)
    p.add_argument('--workers', type=int, default=max(1, min(16, (os.cpu_count() or 4) - 2)))
    p.add_argument('--out', default='bo')
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--models', nargs='+', choices=list(MODELS), default=None)
    p.add_argument('--criteria', nargs='+', default=None,
                   choices=['ei', 'logei', 'mf_ei', 'mf_logei'])
    p.add_argument('--baselines', nargs='*', default=None, choices=['l1_logei', 'random', 'hyperband'])
    a = p.parse_args()
    if a.pilot:
        a.reps, a.out = 2, a.out if a.out != 'bo' else 'bo_pilot'
    return a


def run(name, d, oracles, f_star, costs, N_init, budget):
    """Runs one problem with the shared settings and the command-line options."""
    from harness.bo_experiment import run_bo_experiment
    a = parse_args()
    models = MODELS if a.models is None else {m: MODELS[m] for m in a.models}
    criteria = CRITERIA if a.criteria is None else tuple(a.criteria)
    baselines = BASELINES if a.baselines is None else tuple(a.baselines)
    return run_bo_experiment(name, d, oracles, f_star, costs, N_init, budget, models, criteria,
                             baselines=baselines, n_replicates=a.reps, out_name=a.out,
                             select_kw=SELECT_KW, n_workers=a.workers)
