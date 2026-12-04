# bo_noisy_branin.py
"""
BO study, Branin, 3 levels (the RNAmf-paper variants of ../R/branin rnamf-cokr.R; target = the
standard Branin). Costs [1, 3, 10]; initial design N = [12, 6, 3] (cost 60); budget 160 in all.
Noise 5% of sd(f_l).
Run from Python/:   python -m bo_experiments.bo_noisy_branin [--reps N] [--workers K] [--pilot]
Output: plots/branin_noisy/bo/ (see harness/bo_experiment.py).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
from harness.test_functions import branin_l0, branin_l1, branin_l2, F_STAR
from bo_experiments.bo_settings import run

if __name__ == "__main__":
    run("branin", d=2, oracles=[branin_l0, branin_l1, branin_l2], f_star=F_STAR['branin'],
        costs=[1, 3, 10], N_init=[12, 6, 3], budget=160)
