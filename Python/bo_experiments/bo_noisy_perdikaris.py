# bo_noisy_perdikaris.py
"""
BO study, 1-D Perdikaris, 2 levels (f_1 = (x - sqrt 2) f_0^2-like: a quadratic, non-monotone link).
Costs [1, 10]; initial design N = [10, 4] (cost 50); budget 150 in all. Noise 5% of sd(f_l).
Run from Python/:   python -m bo_experiments.bo_noisy_perdikaris [--reps N] [--workers K] [--pilot]
Output: plots/perdikaris_noisy/bo/ (see harness/bo_experiment.py).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
from harness.test_functions import perdikaris_f1, perdikaris_f2, F_STAR
from bo_experiments.bo_settings import run

if __name__ == "__main__":
    run("perdikaris", d=1, oracles=[perdikaris_f1, perdikaris_f2], f_star=F_STAR['perdikaris'],
        costs=[1, 10], N_init=[10, 4], budget=150)
