# optimize.py
"""
Maximization of an acquisition function over the unit cube, for BO. Same scheme as AL's
_multistart_max (screen a pool, start L-BFGS-B from separated good points, keep the best; never
worse than the screen), with what BO needs on top:
  - values are compared on the scale being optimized ('log' for log criteria, 'linear' for plain
    EI), never through exp, so log values below -745 still compare correctly;
  - the pool can include local candidates (`build_pool`): Gaussian perturbations around given points
    (incumbent, recommendation), since EI maxima are often narrow and near the current best;
  - on the 'linear' scale the objective is divided by the largest |pool value| (L-BFGS-B's
    tolerances are absolute; the argmax is unchanged). A pool of zeros stays zero: plain EI that
    underflows everywhere gives no gradient, which is the known weakness LogEI removes;
  - discrete parameters: each continuous result is snapped and its grid neighbours are rescored.
"""
import numpy as np
from scipy.optimize import minimize

_BIG = 1e300            # stands in for -(non-finite value) inside L-BFGS-B


def build_pool(space, n_screen, rng=None, X_local=None, n_local=64, local_sd=0.05):
    """
    Screening pool: n_screen scrambled Sobol points (a power of 2) and, around each row of X_local,
    the point itself plus n_local Gaussian perturbations with sd local_sd (unit-cube units), clipped
    to the cube. Everything is snapped to the space's grids.
    """
    rng = np.random.default_rng(rng)
    parts = [space.sobol(n_screen, rng=rng)]
    if X_local is not None and len(X_local) and n_local > 0:
        X_local = np.atleast_2d(np.asarray(X_local, dtype=float))
        noise = local_sd * rng.standard_normal((len(X_local), n_local, space.d))
        parts += [X_local, np.clip((X_local[:, None, :] + noise).reshape(-1, space.d), 0.0, 1.0)]
    return space.snap(np.vstack(parts))


def optimize_acqf(f_and_grad, X_pool, v_pool=None, *, scale='log', n_starts=5,
                  min_sep=0.05, maxiter=200, space=None):
    """
    max_x f(x) over [0, 1]^d.

    f_and_grad : X (n, d) -> (values (n,), gradients (n, d)), the criterion to maximize.
    X_pool     : (n_pool, d) screening points (see build_pool).
    v_pool     : their values, if already computed (e.g. from moments shared across levels).
    scale      : 'log' or 'linear', what the values are (see the module docstring).
    n_starts, min_sep, maxiter : L-BFGS-B runs, started from the best pool points taken greedily
                 at least min_sep apart (Euclidean, unit-cube units), and their iteration limit.
    space      : SearchSpace; with discrete parameters, results are snapped and neighbours rescored.

    Returns (x_best (d,), value_best, info), info = {'n_pool', 'pool_best', 'starts', 'local'}
    with 'local' a list of (x, value, n_iterations) per start.
    """
    if scale not in ('log', 'linear'):
        raise ValueError(f"scale must be 'log' or 'linear'; got {scale!r}.")
    X_pool = np.atleast_2d(np.asarray(X_pool, dtype=float))
    d = X_pool.shape[1]
    fv = lambda X: f_and_grad(X)[0]
    if v_pool is None:
        v_pool = fv(X_pool)
    v_pool = np.where(np.isfinite(v_pool), np.asarray(v_pool, dtype=float), -np.inf)
    order = np.argsort(-v_pool, kind='stable')
    best_x, best_v = X_pool[order[0]].copy(), float(v_pool[order[0]])

    starts = []
    for i in order:
        if not np.isfinite(v_pool[i]):
            break
        if all(np.linalg.norm(X_pool[i] - s) >= min_sep for s in starts):
            starts.append(X_pool[i])
            if len(starts) == n_starts:
                break

    norm = 1.0
    if scale == 'linear':
        finite = v_pool[np.isfinite(v_pool)]
        top = float(np.max(np.abs(finite))) if finite.size else 0.0
        norm = top if top > 0 else 1.0

    def neg(x):
        v, g = f_and_grad(x[None, :])
        v, g = float(v[0]), np.asarray(g[0], dtype=float)
        if not (np.isfinite(v) and np.all(np.isfinite(g))):
            return _BIG, np.zeros(d)
        return -v / norm, -g / norm

    discrete = space is not None and space.discrete.any()
    local = []
    for x0 in starts:
        res = minimize(neg, x0=x0, method='L-BFGS-B', jac=True, bounds=[(0.0, 1.0)] * d,
                       options={'maxiter': maxiter})
        x = np.clip(res.x, 0.0, 1.0)
        cand = space.neighbors(x) if discrete else x[None, :]
        vc = np.asarray(fv(cand), dtype=float)
        vc = np.where(np.isfinite(vc), vc, -np.inf)
        j = int(np.argmax(vc))
        local.append((cand[j].copy(), float(vc[j]), int(res.nit)))
        if vc[j] > best_v:
            best_x, best_v = cand[j].copy(), float(vc[j])
    return best_x, best_v, {'n_pool': len(X_pool), 'pool_best': float(v_pool[order[0]]),
                            'starts': len(starts), 'local': local}
