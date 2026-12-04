# m_min_study.py
"""
Does a floor on the number of random frequencies (MF_RFF_bayes(m_min=...)) fix the small-N
calibration of the target level? BO starts with few target points, where _resolve_m gives very few
features (p = 4 at N = 3), and roughly N/p of the prior variance is lost far from the data.

For N_T in {3, 5, 8, 12, 20} and m_min in {None, 25, 50, 100, 200}, on noisy designs (5% noise) with
the BO model settings, 10 designs each:
  - coverage of the latent f_T by the model's 95% interval (2.5% / 97.5% quantiles of the coupled
    draws, i.e. the model's own Student-t mixture);
  - mean z^2 with z = (f_T - mean) / sd_epistemic: 1 is calibrated, above 1 overconfident;
  - RMSE / sd(f_T), and the share of fits with a bandwidth at its search bound.
Problems: Park target alone (L = 1, d = 4); the 2-D target f3_1 alone (L = 1); Park with two levels
(N_0 = 30, non-linear link; the floor applies to the target level only). With GPy available, a
GP (ARD RBF + noise) on the target data is added as a reference for the L = 1 problems.

Run from Python/:   python -m bo_experiments.m_min_study
Saves plots/bo/m_min_study.npz.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
import os
import time
import numpy as np
from scipy.stats import qmc

from model.MF_RFF_Bayes import MF_RFF_bayes
from harness.test_functions import park91a, park91alc
from bo_experiments.bo_test import BAYES_BO, noisy_design, fit_quiet, f3_1
from paths import PLOTS

N_T_LIST = [3, 5, 8, 12, 20]
M_MIN_LIST = [None, 25, 50, 100, 200]
N_REP = 10
N_TEST = 1000

PROBLEMS = {
    # name: (d, oracles low -> high, N_0 or None, model settings)
    "park, L=1": (4, [park91a], None, {}),
    "f3_1 (2-D), L=1": (2, [f3_1], None, {}),
    "park, 2 levels, non-linear": (4, [park91alc, park91a], 30, dict(linear=False)),
}


def metrics(model, X_test, f_test):
    T = model.L - 1
    pred = model.predict(X_test, level='all')[T]
    mean = pred['mean'].ravel()
    sd = np.sqrt(np.maximum(pred['var_epistemic'].ravel(), 1e-300))
    Z = model._evaluate_trajectories_at(T, X_test) + model.y_mean[T]
    lo, hi = np.quantile(Z, [0.025, 0.975], axis=1)
    return (float(np.mean((f_test >= lo) & (f_test <= hi))), float(np.mean(((f_test - mean) / sd) ** 2)),
            float(np.sqrt(np.mean((mean - f_test) ** 2)) / np.std(f_test)))


def gp_metrics(X, y, X_test, f_test):
    import GPy
    k = GPy.kern.RBF(X.shape[1], ARD=True)
    m = GPy.models.GPRegression(X, y.reshape(-1, 1), k)
    m.optimize_restarts(3, verbose=False)
    mean, var = m.predict_noiseless(X_test)
    mean, sd = mean.ravel(), np.sqrt(np.maximum(var.ravel(), 1e-300))
    cov = np.mean(np.abs(f_test - mean) <= 1.96 * sd)
    return float(cov), float(np.mean(((f_test - mean) / sd) ** 2)), \
        float(np.sqrt(np.mean((mean - f_test) ** 2)) / np.std(f_test))


if __name__ == "__main__":
    try:
        import GPy  # noqa: F401
        have_gpy = True
    except ImportError:
        have_gpy = False
    out = {}
    t_start = time.perf_counter()
    for k, (name, (d, oracles, N0, settings)) in enumerate(PROBLEMS.items()):
        X_test = qmc.LatinHypercube(d=d, seed=1000 + k).random(N_TEST)
        f_test = oracles[-1](X_test)
        print(f"\n{name}  (coverage of 95% interval | mean z^2 | RMSE/sd | share of fits with a "
              f"bandwidth at its bound), mean over {N_REP} designs")
        header = f"  {'N_T':>4} {'p_T':>14} " + " ".join(f"{('m_min=' + str(m)):>26}" for m in M_MIN_LIST)
        print(header + (f" {'GP (GPy)':>22}" if have_gpy and N0 is None else ""))
        for N_T in N_T_LIST:
            N_list = [N_T] if N0 is None else [N0, N_T]
            res = {m: [] for m in M_MIN_LIST}
            p_T = {m: None for m in M_MIN_LIST}
            gp = []
            for rep in range(N_REP):
                X_list, y_list = noisy_design(d, oracles, N_list, seed=100 * k + rep)
                for m_min in M_MIN_LIST:
                    mm = m_min if N0 is None else [None, m_min]
                    model, msgs = fit_quiet(MF_RFF_bayes(d, seed=rep, m_min=mm, **BAYES_BO, **settings),
                                            X_list, y_list)
                    p_T[m_min] = model.p[-1]
                    res[m_min].append(metrics(model, X_test, f_test)
                                      + (float(any("at search bound" in s for s in msgs)),))
                if have_gpy and N0 is None:
                    gp.append(gp_metrics(X_list[-1], y_list[-1], X_test, f_test))
            line = f"  {N_T:>4} {str([p_T[m] for m in M_MIN_LIST]):>14} "
            for m_min in M_MIN_LIST:
                a = np.mean(res[m_min], axis=0)
                out[f"{name}|N={N_T}|m_min={m_min}"] = np.array(res[m_min])
                line += f"{a[0]:6.2f} |{a[1]:7.2f} |{a[2]:5.2f} |{a[3]:4.1f} "
            if gp:
                g = np.mean(gp, axis=0)
                out[f"{name}|N={N_T}|GP"] = np.array(gp)
                line += f"{g[0]:6.2f} |{g[1]:7.2f} |{g[2]:5.2f}"
            print(line)
    os.makedirs(os.path.join(PLOTS, "bo"), exist_ok=True)
    path = os.path.join(PLOTS, "bo", "m_min_study.npz")
    np.savez(path, **out)
    print(f"\nSaved {path} ({time.perf_counter() - t_start:.0f}s)")
