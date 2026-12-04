# bo_baselines.py
"""
Model-free baselines for the BO study, with the same oracles, costs and record format as
bo.loop.run_bo_loop (one dict per evaluation: 'spent' after it, 'regret' of the current
recommendation, 'level').

  random_search  target-level evaluations at uniform random points (after the replicate's initial
                 target points); recommendation: the best observed y (noisy, as a practitioner sees it).
  hyperband      Hyperband (Li et al. 2017) with the fidelity levels as rungs: bracket s starts at
                 level T - s with n_s = ceil((s_max + 1) / (s + 1) * eta^s) random configurations and
                 promotes the best 1/eta (by observed y) to the next level, up to the target.
                 Single mode: a promotion is a new run, charged the level's full cost. Brackets
                 cycle s = s_max, ..., 0 until the budget is spent; an evaluation that does not fit
                 in the remaining budget ends the run. Recommendation: the best observed target y
                 (before any target evaluation, the best observed y at the highest level reached).

Both count every evaluation against the same total budget as the BO methods.
"""
import math
import numpy as np


def random_search(oracle_T, f_true, f_star, c_T, budget, X_start, rng, d, level_T):
    """
    oracle_T : noisy target oracle (n, d) -> (n,); f_true: noise-free target; f_star: its minimum.
    X_start  : initial target points (evaluated first, as part of the budget).
    level_T  : index of the target level (recorded as the level of every evaluation).
    Returns the list of records.
    """
    recs, X, Y, spent = [], [], [], 0.0
    queue = list(np.atleast_2d(X_start))
    while spent + c_T <= budget + 1e-9:
        x = queue.pop(0) if queue else rng.random(d)
        y = float(np.ravel(oracle_T(x[None]))[0])
        X.append(x)
        Y.append(y)
        spent += c_T
        best = X[int(np.argmin(Y))]
        recs.append({'spent': spent, 'regret': float(f_true(best[None])[0] - f_star), 'level': level_T})
    return recs


def hyperband(oracles, f_true, f_star, costs, budget, rng, d, eta=3):
    """
    oracles : list of L noisy oracles; costs: (L,) cost per evaluation.
    Returns the list of records ('level' = the level evaluated).
    """
    L = len(costs)
    T, s_max = L - 1, L - 1
    recs, spent = [], 0.0
    best_T = (np.inf, None)                 # best observed target y and its x
    best_hi = (-1, np.inf, None)            # highest level reached, best y there, x

    def evaluate(x, level):
        nonlocal spent, best_T, best_hi
        y = float(np.ravel(oracles[level](x[None]))[0])
        spent += costs[level]
        if level == T and y < best_T[0]:
            best_T = (y, x)
        if level > best_hi[0] or (level == best_hi[0] and y < best_hi[1]):
            best_hi = (level, y, x)
        rec_x = best_T[1] if best_T[1] is not None else best_hi[2]
        recs.append({'spent': spent, 'regret': float(f_true(rec_x[None])[0] - f_star), 'level': level})
        return y

    while True:
        for s in range(s_max, -1, -1):
            n = int(math.ceil((s_max + 1) / (s + 1) * eta ** s))
            configs = [rng.random(d) for _ in range(n)]
            for level in range(T - s, T + 1):
                ys = []
                for x in configs:
                    if spent + costs[level] > budget + 1e-9:
                        return recs
                    ys.append(evaluate(x, level))
                if level < T:
                    keep = max(1, len(configs) // eta)
                    configs = [configs[i] for i in np.argsort(ys)[:keep]]
