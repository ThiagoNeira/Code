# test_functions.py
"""
Python oracles of the benchmark functions, for the experiments that evaluate them directly
(active learning, and the noisy data written by noisy_data.py). They match the R definitions
used to generate the nested, noise-free data (../R/ALM Park.R, ../R/ALM Perdikaris.R).
"""
import numpy as np

_EPS = np.sqrt(np.finfo(float).eps)   # R: sqrt(.Machine$double.eps), avoids x1 = 0


# ---- Park (d = 4): level 0 = park91alc, level 1 = park91a
def park91a(X):
    """High fidelity (R: park91a), rows of X in [0, 1]^4."""
    x1 = np.where(X[:, 0] == 0, _EPS, X[:, 0])
    x2, x3, x4 = X[:, 1], X[:, 2], X[:, 3]
    term1 = x1 / 2 * (np.sqrt(1 + (x2 + x3 ** 2) * x4 / (x1 ** 2)) - 1)
    term2 = (x1 + 3 * x4) * np.exp(1 + np.sin(x3))
    return term1 + term2


def park91alc(X):
    """Low fidelity (R: park91alc)."""
    x1 = np.where(X[:, 0] == 0, _EPS, X[:, 0])
    x2, x3 = X[:, 1], X[:, 2]
    yh = park91a(X)
    return (1 + np.sin(x1) / 10) * yh - 2 * x1 + x2 ** 2 + x3 ** 2 + 0.5


# ---- Perdikaris (d = 1): level 0 = perdikaris_f1 (low), level 1 = perdikaris_f2 (high)
def perdikaris_f1(X):
    return np.sin(8 * np.pi * X[:, 0])


def perdikaris_f2(X):
    return (X[:, 0] - np.sqrt(2)) * np.sin(8 * np.pi * X[:, 0]) ** 2


# =====================================================================
# Optimization benchmarks for BO (minimization), with known minima of the target level
# =====================================================================
# ---- Branin, 3 levels (d = 2): mirrors ../R/branin rnamf-cokr.R (braninl, braninm, branin).
# [0, 1]^2 is mapped to [-5, 10] x [0, 15]; the target is the standard Branin.
def _branin_phys(x1, x2):
    return ((-1.275 * x1 ** 2 / np.pi ** 2 + 5 * x1 / np.pi + x2 - 6) ** 2
            + (10 - 5 / (4 * np.pi)) * np.cos(x1) + 10)


def _branin_map(X):
    return -5.0 + 15.0 * X[:, 0], 15.0 * X[:, 1]


def branin_l0(X):
    """Low fidelity (R: braninl)."""
    x1, x2 = _branin_map(X)
    return (10 * np.sqrt(_branin_phys(1.2 * x1 + 0.4, 1.2 * x2 + 0.4)) + 2 * (1.2 * x1 + 1.9)
            - 3 * (3 * (1.2 * x2 + 2.4) - 1) - 1 - 3 * x2 + 1)


def branin_l1(X):
    """Medium fidelity (R: braninm)."""
    x1, x2 = _branin_map(X)
    return 10 * np.sqrt(_branin_phys(x1 + 2, x2 + 2)) + 2 * (x1 - 0.5) - 3 * (3 * x2 - 1) - 1


def branin_l2(X):
    """Target (R: branin): the standard Branin, minimum 0.397887 at three points."""
    return _branin_phys(*_branin_map(X))


# ---- Hartmann-3 and Hartmann-6, 2 levels. The targets are the standard functions
# (Surjanovic & Bingham's library constants). The low fidelity is defined here, not taken from the
# literature: the weight of the fourth term is cut by 30% and a bowl is added,
#     f_0(x) = H(x; alpha * [1, 1, 1, 0.7]) + sum_j (x_j - 0.5)^2.
# Measured on 4096 Sobol points: Hartmann-3, correlation 0.97 but Spearman 0.62 on the target's best
# 10%, and the low-fidelity argmin lies in another basin (target value -3.07 there, vs -3.86):
# a proxy that misleads near the optimum. Hartmann-6, correlation 0.89, argmin 0.04 from the
# target's: a helpful but imperfect proxy.
_H_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_H_LOW_WEIGHTS = np.array([1.0, 1.0, 1.0, 0.7])
_H3_A = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]], dtype=float)
_H3_P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547],
                         [381, 5743, 8828]], dtype=float)
_H6_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8],
                  [17, 8, 0.05, 10, 0.1, 14]], dtype=float)
_H6_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]],
                        dtype=float)


def _hartmann(X, A, P, alpha):
    return -np.sum(alpha * np.exp(-np.sum(A[None] * (X[:, None, :] - P[None]) ** 2, axis=2)), axis=1)


def hartmann3_l0(X):
    return _hartmann(X, _H3_A, _H3_P, _H_ALPHA * _H_LOW_WEIGHTS) + np.sum((X - 0.5) ** 2, axis=1)


def hartmann3_l1(X):
    """Target: the standard Hartmann-3, minimum -3.86278."""
    return _hartmann(X, _H3_A, _H3_P, _H_ALPHA)


def hartmann6_l0(X):
    return _hartmann(X, _H6_A, _H6_P, _H_ALPHA * _H_LOW_WEIGHTS) + np.sum((X - 0.5) ** 2, axis=1)


def hartmann6_l1(X):
    """Target: the standard Hartmann-6, minimum -3.32237."""
    return _hartmann(X, _H6_A, _H6_P, _H_ALPHA)


# Minimum of each target over [0, 1]^d (checked by multistart L-BFGS-B, and for Perdikaris by a
# 1e6-point grid refined with a bounded scalar search).
F_STAR = {
    'perdikaris': -1.352006259811,          # at x = 0.0619146896
    'branin': 0.397887357729738,            # at three points
    'hartmann3': -3.86278214782076,         # at (0.114614, 0.555649, 0.852547)
    'hartmann6': -3.32236801141551,         # at (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573)
}
