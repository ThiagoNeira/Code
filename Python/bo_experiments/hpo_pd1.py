# hpo_pd1.py
"""
Phase 5: multi-fidelity BO for hyperparameter tuning on PD1 (harness/hpo_benchmarks.py).

Objective: validation error rate of a real training run (XGBoost surrogate of the PD1 data) as a
function of 4 optimizer hyperparameters (initial learning rate and 1 - momentum on log scales,
decay power and decay factor). Minimized.

Fidelity: L = 2 levels, a short run (about 10% of the epochs) and the full run. Each evaluation is
an independent training run (single mode), so its cost is its epochs / the full run's epochs:
costs are in units of one full training, and the budget is a number of full trainings (initial
design included).

    task      model / data                  epochs (low, full)  costs
    lm1b      Transformer LM, LM1B          7, 74               [0.095, 1]
    wmt       Transformer, WMT15 de-en      2, 19               [0.105, 1]
    cifar100  Wide ResNet, CIFAR-100        20, 199             [0.101, 1]
    imagenet  ResNet-50, ImageNet           10, 99              [0.101, 1]

Noise: the surrogates are deterministic; the harness adds Gaussian noise with sd = noise_frac *
sd(f_l), noise_frac set per task so that the target's sd is about 0.005 (half a percentage point
of error, the order of seed-to-seed variation).

f*: unknown for a real task. It is estimated once per task (a 2^18-point Sobol screen and 128
Nelder-Mead runs on the noise-free target, harness/hpo_benchmarks.estimate_minimum) and cached in
Data/pd1_<task>/f_star.json. A method can find a lower value, so regret can be slightly negative.

Models and criteria: as in the synthetic study (bo_settings.py), without plain EI (identical to
LogEI there): 'nl' and 'l' with LogEI (target only) and MF-LogEI; baselines L=1 LogEI
(reference), random search and Hyperband. Output transform: log of the error rate, capped at 1
(bo/CLAUDE.md, settled choices).

Run from Python/:
    python -m bo_experiments.hpo_pd1 --task lm1b [--reps N] [--workers K] [--out NAME] [--pilot]
                                     [--kernel gaussian|matern52|matern32]
Output: plots/pd1_<task>/<out>/ (see harness/bo_experiment.py); data in Data/pd1_<task>/.
A non-Gaussian MF-RFF kernel (all models, L=1 LogEI included) writes to plots/pd1_<task>/<out>_<kernel>/
and reuses the same initial designs, so it pairs replicate by replicate with the Gaussian run.

BoTorch GP baselines (harness/bo_gp.py): `--gp` runs GP LogEI and GP MF-LogEI (the MF-LogEI criterion on
BoTorch's multi-fidelity GP), plus L=1 LogEI as the reference (a rerun that must reproduce the bo study's),
into plots/pd1_<task>/bo_gp/; `--merge` then joins bo and bo_gp into bo_all/ (all methods, paired by
replicate) without running anything. `--gp --gp-methods gp_mf_logei --out NAME` runs a subset.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
import argparse
import json
import os

import numpy as np

from harness.hpo_benchmarks import PD1_TASKS, pd1_oracles, pd1_max_epoch, estimate_minimum
from bo_experiments.bo_settings import MODELS, SELECT_KW
from paths import under_root

TASKS = {
    # task: (low-fidelity epochs, noise_frac)
    'lm1b': (7, 0.055),
    'wmt': (2, 0.03),
    'cifar100': (20, 0.02),
    'imagenet': (10, 0.02),
}
CRITERIA = ('logei', 'mf_logei')
BASELINES = ('l1_logei', 'random', 'hyperband')
GP_BASELINES = ('l1_logei', 'gp_logei', 'gp_mf_logei')     # --gp: BoTorch baselines with the reference
N_INIT = [20, 6]
BUDGET = 30.0                       # full trainings, initial design included
TRANSFORM = dict(kind='log', cap=1.0)


def f_star(task, oracle_T):
    """Cached estimate of the noise-free target's minimum."""
    path = under_root(os.path.join("Data", f"pd1_{task}", "f_star.json"))
    if os.path.exists(path):
        with open(path) as fh:
            rec = json.load(fh)
        if rec['epoch'] == oracle_T.epoch and rec.get('space') == oracle_T.space.names:
            return rec['f_star']
    print(f"Estimating f* for {task} (epoch {oracle_T.epoch}) ...")
    fs, u = estimate_minimum(oracle_T, n_screen=2 ** 18, n_refine=128, seed=0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump({'task': task, 'epoch': oracle_T.epoch, 'space': oracle_T.space.names,
                   'f_star': fs, 'u_star': u.tolist(),
                   'config': oracle_T.space.configs(u[None])[0],
                   'method': 'Sobol 2^18 screen + 128 Nelder-Mead runs, seed 0'}, fh, indent=1)
    print(f"  f* = {fs:.5f} at {oracle_T.space.configs(u[None])[0]}")
    return fs


def main():
    from harness.bo_experiment import run_bo_experiment
    p = argparse.ArgumentParser()
    p.add_argument('--task', default='lm1b', choices=list(TASKS))
    p.add_argument('--reps', type=int, default=20)
    p.add_argument('--workers', type=int, default=max(1, min(16, (os.cpu_count() or 4) - 2)))
    p.add_argument('--out', default='bo')
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--kernel', default='gaussian', choices=['gaussian', 'matern52', 'matern32'],
                   help="MF-RFF kernel; a non-Gaussian kernel writes to <out>_<kernel> by default")
    p.add_argument('--gp', action='store_true',
                   help="run the BoTorch GP baselines (GP LogEI, GP MF-LogEI) with the L=1 LogEI reference, "
                        "into bo_gp (bo_gp_pilot with --pilot)")
    p.add_argument('--gp-methods', nargs='+', default=None, choices=['l1_logei', 'gp_logei', 'gp_mf_logei'],
                   help="with --gp: the baselines to run (default: l1_logei gp_logei gp_mf_logei); give --out too")
    p.add_argument('--merge', action='store_true',
                   help="join the finished bo and bo_gp studies into bo_all; no runs")
    a = p.parse_args()
    tag = 'bo_gp' if a.gp else 'bo'
    if a.pilot:
        a.reps, a.out = 2, f"{tag}_pilot"
    elif a.out == 'bo':
        a.out = tag
    models = MODELS
    if a.kernel != 'gaussian':
        models = {k: dict(v, kernel=a.kernel) for k, v in MODELS.items()}
        a.out = f"{a.out}_{a.kernel}"
    criteria, baselines = ((), tuple(a.gp_methods or GP_BASELINES)) if a.gp else (CRITERIA, BASELINES)

    e_low, noise_frac = TASKS[a.task]
    E = pd1_max_epoch(a.task)
    costs = [e_low / E, 1.0]
    if a.merge:
        from harness.bo_experiment import merge_studies
        merge_studies(os.path.join("plots", f"pd1_{a.task}"), ['bo', 'bo_gp'], 'bo_all', costs, BUDGET,
                      f"pd1_{a.task}", float(np.dot(costs, N_INIT)))
        return
    oracles = pd1_oracles(a.task, [e_low, E])
    print(f"PD1 {a.task}: {PD1_TASKS[a.task][1]}; epochs {[e_low, E]}, costs {np.round(costs, 4).tolist()}")
    run_bo_experiment(f"pd1_{a.task}", 4, oracles, f_star(a.task, oracles[-1]), costs, N_INIT, BUDGET,
                      models, criteria, baselines=baselines, n_replicates=a.reps, noise_frac=noise_frac,
                      out_name=a.out, select_kw=SELECT_KW, n_workers=a.workers, transform=TRANSFORM,
                      data_name=f"pd1_{a.task}")


if __name__ == "__main__":
    main()
