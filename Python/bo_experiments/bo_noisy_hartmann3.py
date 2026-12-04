# bo_noisy_hartmann3.py
"""
BO study, Hartmann-3, 2 levels. The low fidelity (harness/test_functions.py) misleads near the
optimum: its argmin lies in another basin. Costs [1, 10]; initial design N = [15, 5] (cost 65);
budget 215 in all. Noise 5% of sd(f_l).
Run from Python/:   python -m bo_experiments.bo_noisy_hartmann3 [--reps N] [--workers K] [--pilot]
Output: plots/hartmann3_noisy/bo/ (see harness/bo_experiment.py).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
from harness.test_functions import hartmann3_l0, hartmann3_l1, F_STAR
from bo_experiments.bo_settings import run

if __name__ == "__main__":
    run("hartmann3", d=3, oracles=[hartmann3_l0, hartmann3_l1], f_star=F_STAR['hartmann3'],
        costs=[1, 10], N_init=[15, 5], budget=215)
