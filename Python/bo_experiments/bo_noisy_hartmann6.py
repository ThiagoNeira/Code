# bo_noisy_hartmann6.py
"""
BO study, Hartmann-6, 2 levels (HPO-sized dimension). The low fidelity (harness/test_functions.py)
is a helpful but imperfect proxy (correlation 0.89, argmin 0.04 from the target's). Costs [1, 10];
initial design N = [30, 8] (cost 110); budget 310 in all. Noise 5% of sd(f_l).
Run from Python/:   python -m bo_experiments.bo_noisy_hartmann6 [--reps N] [--workers K] [--pilot]
Output: plots/hartmann6_noisy/bo/ (see harness/bo_experiment.py).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
from harness.test_functions import hartmann6_l0, hartmann6_l1, F_STAR
from bo_experiments.bo_settings import run

if __name__ == "__main__":
    run("hartmann6", d=6, oracles=[hartmann6_l0, hartmann6_l1], f_star=F_STAR['hartmann6'],
        costs=[1, 10], N_init=[30, 8], budget=310)
