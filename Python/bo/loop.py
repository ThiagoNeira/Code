# loop.py
"""
Multi-fidelity Bayesian optimization (minimization) with MF_RFF_bayes.

  bo_select     one decision on a fitted model: maximize the criterion over x at every allowed
                level and pick the level with the largest criterion per unit cost (log criterion
                minus log C_l on the log scale, criterion / C_l on the linear scale); ties go to
                the lowest level, as in AL.
  recommend     the configuration to report: argmin of mu_T over the evaluated target points
                ('in_sample', the EI-consistent choice) or over the whole cube ('global'; never
                worse than in-sample).
  BayesOptMF    ask/tell interface for real runs: tell(x, level, y) records an evaluation; ask()
                refits the model on all data (outputs transformed) and returns the next (x, level).
                A failed fit or selection falls back to a random point at the cheapest affordable
                level and is recorded; warnings are recorded too. save/load keep the state on disk.
  run_bo_loop   closed loop for benchmarks, built on ask/tell; the initial design's cost counts.

Pool mode (bo_select / BayesOptMF with `candidates`): the choice is restricted to a finite set of
configurations, e.g. replay on stored learning curves (harness/replay.py). The criterion is scored
exactly on every candidate from one gradient-free model.trajectory_moments call; candidate_mask
keeps only the (candidate, level) pairs that add information.

Criteria (CRITERIA): 'ei' and 'logei' evaluate the target level only (the ablation: low fidelities
inform the model but are never chosen); 'mf_ei' and 'mf_logei' (augmented EI) choose the level.
'ei' and 'mf_ei' are optimized on the linear scale (the classic practice), the others on the log
scale. bo_select's alpha1_power (default 1) raises augmented EI's alpha_1 to that power: 2 is the
adaptive level choice of the stage P rerun (bo/CLAUDE.md); BayesOptMF passes it via select_kw.

Model inputs are unit-cube coordinates (SearchSpace); oracles receive values (space.from_unit).
"""
import json
import time
import warnings
import numpy as np

from bo import acquisition as acq
from bo.optimize import build_pool, optimize_acqf
from bo.transforms import OutputTransform

CRITERIA = {             # name: (scale optimized, chooses the level)
    'ei': ('linear', False),
    'logei': ('log', False),
    'mf_ei': ('linear', True),
    'mf_logei': ('log', True),
}
FAILURES = (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)


# =====================================================================
# One decision
# =====================================================================
def _criterion(model, criterion, level, y_star, alpha1_power=1.0):
    """(f_and_grad, pool_values(X_pool, mo_pool)) for one level. pool_values needs no gradients:
    mo_pool may come from trajectory_moments or trajectory_moments_grad (same values).
    alpha1_power applies to the augmented-EI criteria only (acquisition.mf_ei)."""
    if criterion in ('ei', 'logei'):
        log = criterion == 'logei'
        f = lambda X: acq.ei_target(model, X, y_star, log=log)
        return f, lambda X, mo: acq.ei_target(model, X, y_star, log=log, mo=mo, grad=False)[0]
    log = criterion == 'mf_logei'
    f = lambda X: acq.mf_ei(model, X, level, y_star, log=log, alpha1_power=alpha1_power)
    return f, lambda X, mo: acq.mf_ei(model, X, level, y_star, log=log, mo=mo, grad=False,
                                      alpha1_power=alpha1_power)[0]


def candidate_mask(seen, mode):
    """
    (n_c, L) mask of the (candidate, level) pairs worth evaluating, from `seen` (n_c, L), the levels
    already observed per candidate. 'single': any level not yet observed. 'prefix' and 'nested': a
    level above every observed one (an evaluation at l observes 0..l, so lower levels add nothing).
    """
    seen = np.asarray(seen, dtype=bool)
    if mode == 'single':
        return ~seen
    above = np.flip(np.logical_or.accumulate(np.flip(seen, axis=1), axis=1), axis=1)   # seen at >= l
    return ~above


def bo_select(model, criterion, costs, space, X_T, allowed=None, mode='single', rng=None,
              n_screen=1024, n_starts=5, min_sep=0.05, maxiter=200, n_local=64, local_sd=0.05,
              kappa=1.0, candidates=None, cand_mask=None, alpha1_power=1.0):
    """
    One BO decision on a fitted model.

    criterion : a key of CRITERIA.
    costs     : (L,) cost of one evaluation per level; the run cost per level follows `mode`
                (acquisition.run_costs).
    space     : SearchSpace (unit-cube coordinates).
    X_T       : (N_T, d) evaluated target points (incumbent, recommendation).
    allowed   : optional (L,) mask of levels that may be chosen (e.g. affordable ones). Target-only
                criteria also exclude levels below the target.
    rng       : seed or Generator for the screening pool.
    n_screen, n_starts, min_sep, maxiter, n_local, local_sd : see optimize.build_pool / optimize_acqf;
                the local candidates are drawn around the incumbent and the in-sample recommendation.
    kappa     : incumbent risk aversion (acquisition.incumbent).
    candidates: optional (n_c, d) finite set of unit coordinates (pool mode, e.g. replay on stored
                learning curves): the criterion is scored on every candidate from one gradient-free
                trajectory_moments call and the exact argmax is taken; no continuous search, so the
                screening and L-BFGS-B options are ignored.
    cand_mask : optional (n_c, L) bool, the (candidate, level) pairs that may be chosen (default all;
                see candidate_mask).
    alpha1_power : power of alpha_1 in the augmented-EI criteria (acquisition.mf_ei); 1 is the
                classic criterion, bit for bit as before.

    Returns None if no level may be chosen, else a dict: 'level', 'x' (d,), 'crit' (L,) per unit
    cost on the criterion's scale (-inf where not allowed), 'value' (L,) the maximized criterion,
    'X_best' (L, d), 'scale', 'y_star', 'x_star', 'x_rec'; in pool mode also 'index' (the chosen
    candidate) and 'index_best' (L,) (-1 where no candidate was allowed).
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {list(CRITERIA)}; got {criterion!r}.")
    scale, multi = CRITERIA[criterion]
    L, T, d = model.L, model.L - 1, model.d
    allowed = np.ones(L, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool).copy()
    if not multi:
        allowed[:T] = False
    if not allowed.any():
        return None
    rng = np.random.default_rng(rng)
    run = acq.run_costs(costs, mode)

    y_star, x_star = acq.incumbent(model, X_T, kappa=kappa)
    _, x_rec = acq.incumbent(model, X_T, kappa=0.0)
    if candidates is not None:
        return _select_pool(model, criterion, scale, run, allowed, candidates, cand_mask, y_star,
                            x_star, x_rec, alpha1_power)
    X_local = np.unique(np.vstack([x_star, x_rec]), axis=0)
    X_pool = build_pool(space, n_screen, rng=rng, X_local=X_local, n_local=n_local, local_sd=local_sd)
    mo_pool = model.trajectory_moments(X_pool, level=T)      # values only: the screen needs no gradients

    crit, value = np.full(L, -np.inf), np.full(L, np.nan)
    X_best = np.full((L, d), np.nan)
    for l in np.flatnonzero(allowed):
        f, pool_fn = _criterion(model, criterion, l, y_star, alpha1_power)
        x, v, _ = optimize_acqf(f, X_pool, v_pool=pool_fn(X_pool, mo_pool), scale=scale,
                                n_starts=n_starts, min_sep=min_sep, maxiter=maxiter, space=space)
        X_best[l], value[l] = x, v
        crit[l] = v - np.log(run[l]) if scale == 'log' else v / run[l]
    level = int(np.argmax(crit))
    out = {'level': level, 'x': X_best[level].copy(), 'crit': crit, 'value': value, 'X_best': X_best,
           'scale': scale, 'y_star': y_star, 'x_star': x_star, 'x_rec': x_rec}
    return out


def _select_pool(model, criterion, scale, run, allowed, candidates, cand_mask, y_star, x_star, x_rec,
                 alpha1_power=1.0):
    """Pool-mode body of bo_select: exact argmax of the criterion per unit cost over the candidates."""
    L, T, d = model.L, model.L - 1, model.d
    C = np.asarray(candidates, dtype=float).reshape(-1, d)
    mask = (np.ones((len(C), L), dtype=bool) if cand_mask is None
            else np.asarray(cand_mask, dtype=bool).reshape(len(C), L))
    mo = model.trajectory_moments(C, level=T)
    crit, value = np.full(L, -np.inf), np.full(L, np.nan)
    X_best, index_best = np.full((L, d), np.nan), np.full(L, -1)
    for l in np.flatnonzero(allowed):
        if not mask[:, l].any():
            continue
        v = np.where(mask[:, l], _criterion(model, criterion, l, y_star, alpha1_power)[1](C, mo), -np.inf)
        i = int(np.argmax(v))
        index_best[l], X_best[l], value[l] = i, C[i], v[i]
        crit[l] = v[i] - np.log(run[l]) if scale == 'log' else v[i] / run[l]
    if not (index_best >= 0).any():               # no (candidate, level) pair left
        return None
    level = int(np.argmax(np.where(index_best >= 0, crit, -np.inf)))
    return {'level': level, 'x': X_best[level].copy(), 'crit': crit, 'value': value, 'X_best': X_best,
            'scale': scale, 'y_star': y_star, 'x_star': x_star, 'x_rec': x_rec,
            'index': int(index_best[level]), 'index_best': index_best}


def recommend(model, X_T, mode='in_sample', space=None, rng=None, n_screen=1024, n_starts=5, maxiter=200):
    """
    The configuration to report and its predicted target mean (model output units):
      'in_sample' : argmin of mu_T over the evaluated target points X_T;
      'global'    : argmin of mu_T over the cube (multi-start L-BFGS-B on mean_var_grad, started
                    near the in-sample best too); the in-sample point is kept if it is better.
    Returns (x (d,), mu_T(x)).
    """
    T = model.L - 1
    X_T = np.asarray(X_T, dtype=float).reshape(-1, model.d)
    mean = model.mean_var_grad(X_T, level=T)[0]
    i = int(np.argmin(mean))
    x_in, m_in = X_T[i].copy(), float(mean[i])
    if mode == 'in_sample':
        return x_in, m_in
    if mode != 'global':
        raise ValueError(f"mode must be 'in_sample' or 'global'; got {mode!r}.")
    if space is None:
        from bo.space import SearchSpace
        space = SearchSpace.unit_cube(model.d)

    def neg_mean(X):
        m, _, dm, _ = model.mean_var_grad(X, level=T)
        return -m, -dm

    pool = np.vstack([build_pool(space, n_screen, rng=rng, X_local=x_in[None]), X_T])
    x, v, _ = optimize_acqf(neg_mean, pool, scale='linear', n_starts=n_starts, maxiter=maxiter, space=space)
    return (x, -v) if -v < m_in else (x_in, m_in)


# =====================================================================
# Ask / tell
# =====================================================================
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


class BayesOptMF:
    """
    Multi-fidelity BO state and decisions.

    make_model     : function with no arguments returning a new, unfitted MF_RFF_bayes (refitted
                     from scratch, hyperparameters included, at every ask).
    space          : SearchSpace.
    costs          : (L,) nominal cost of one evaluation per level.
    criterion      : a key of CRITERIA. mode: 'single' (default), 'nested' or 'prefix'
                     (acquisition.run_costs).
    budget         : total cost allowed (None: no limit); only affordable levels are proposed.
    transform      : OutputTransform (default: none). Fitted on all outputs, pooled, at every ask.
    seed           : seeds the decision randomness (screening pools, fallbacks).
    recommend_mode : 'in_sample' or 'global' (see recommend).
    select_kw      : options passed to bo_select (n_screen, n_starts, min_sep, maxiter, n_local,
                     local_sd, kappa, alpha1_power).
    candidates     : optional (n_c, d) finite set of unit coordinates (pool mode, as in bo_select).
                     tell(..., index=i) records that candidate i was observed at that level; ask()
                     only proposes (candidate, level) pairs that add information (candidate_mask)
                     and returns the candidate's 'index'. The fallback is a random such pair at the
                     cheapest affordable level; ask() returns None when none is left.
    """

    def __init__(self, make_model, space, costs, criterion='mf_logei', mode='single', budget=None,
                 transform=None, seed=0, recommend_mode='in_sample', select_kw=None, candidates=None):
        if criterion not in CRITERIA:
            raise ValueError(f"criterion must be one of {list(CRITERIA)}; got {criterion!r}.")
        acq.run_costs([1.0], mode)                                  # validates mode
        self.make_model, self.space = make_model, space
        self.costs = np.asarray(costs, dtype=float)
        self.L = len(self.costs)
        self.criterion, self.mode, self.budget = criterion, mode, budget
        self.transform = OutputTransform('none') if transform is None else transform
        self.seed, self.recommend_mode = seed, recommend_mode
        self.select_kw = dict(select_kw or {})
        self.rng = np.random.default_rng(seed)
        self.X = [np.empty((0, space.d)) for _ in range(self.L)]
        self.y = [np.empty(0) for _ in range(self.L)]                # raw outputs (may be NaN / inf)
        self.spent = 0.0
        self.history = []
        self.model, self._model_N = None, None
        self.candidates = None if candidates is None else np.asarray(candidates, dtype=float).reshape(-1, space.d)
        self.cand_seen = None if candidates is None else np.zeros((len(self.candidates), self.L), dtype=bool)

    # ---- data
    def _unit(self, x):
        if isinstance(x, dict):
            return self.space.to_unit(x)[0]
        return self.space.snap(np.asarray(x, dtype=float).reshape(1, -1))[0]

    def tell(self, x, level, y, cost=None, index=None):
        """Records y (raw, possibly NaN / inf for a diverged run) at x (unit coordinates or a config
        dict) and level; charges `cost` (default: the nominal cost of the level). In pool mode,
        index=i records candidate i (its stored coordinates are used and x may be None)."""
        if index is not None:
            if self.candidates is None:
                raise ValueError("index= needs candidates (pool mode).")
            u = self.candidates[index]
            self.cand_seen[index, level] = True
        else:
            u = self._unit(x)
        self.X[level] = np.vstack([self.X[level], u])
        self.y[level] = np.append(self.y[level], float(y))
        self.spent += float(self.costs[level] if cost is None else cost)

    def n_points(self):
        return [len(X) for X in self.X]

    def affordable(self):
        run = acq.run_costs(self.costs, self.mode)
        if self.budget is None:
            return np.ones(self.L, dtype=bool)
        return run <= self.budget - self.spent + 1e-9

    # ---- model
    def fit(self):
        """Fits a new model on all data (outputs transformed). Returns (model, warning messages).
        If the fit raises, self.model is None afterwards, never an earlier model."""
        self.model, self._model_N = None, None
        self.transform.fit(self.y)
        yt = [self.transform.transform(y) for y in self.y]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            model = self.make_model().fit(self.X, yt)
        self.model, self._model_N = model, self.n_points()
        return model, sorted({str(w.message) for w in rec})

    def ask(self, pending=None):
        """
        Next evaluation: {'x' (d,) unit coordinates, 'config' dict, 'level', 'record'}, or None when
        no level is affordable. The record (also appended to history) holds the decision, fit and
        acquisition times, fit warnings, and 'fallback' if the fit or the selection failed.
        """
        if pending:
            raise NotImplementedError("Pending evaluations (parallel workers) are planned for phase 6.")
        allowed = self.affordable()
        if not CRITERIA[self.criterion][1]:
            allowed[:self.L - 1] = False
        mask = None
        if self.candidates is not None:
            mask = candidate_mask(self.cand_seen, self.mode)
            allowed &= mask.any(axis=0)
        if not allowed.any():
            return None
        rec = {'spent': self.spent, 'N': self.n_points()}
        sel = None
        t0 = time.perf_counter()
        try:
            model, msgs = self.fit()
            rec['warnings'] = msgs
        except FAILURES as e:
            model, rec['fallback'] = None, f"fit: {type(e).__name__}: {e}"
        rec['fit_time'] = time.perf_counter() - t0
        if model is not None:
            t0 = time.perf_counter()
            try:
                sel = bo_select(model, self.criterion, self.costs, self.space, self.X[self.L - 1],
                                allowed=allowed, mode=self.mode, rng=self.rng, candidates=self.candidates,
                                cand_mask=mask, **self.select_kw)
            except FAILURES as e:
                rec['fallback'] = f"select: {type(e).__name__}: {e}"
            rec['acq_time'] = time.perf_counter() - t0
        if sel is None:                                             # fallback: random point, cheapest level
            run = acq.run_costs(self.costs, self.mode)
            level = int(np.flatnonzero(allowed)[np.argmin(run[allowed])])
            if self.candidates is None:
                x = self.space.snap(self.rng.random((1, self.space.d)))[0]
            else:
                rec['index'] = int(self.rng.choice(np.flatnonzero(mask[:, level])))
                x = self.candidates[rec['index']].copy()
            rec.update(level=level, x=x)
        else:
            rec.update({k: sel[k] for k in ('level', 'x', 'crit', 'value', 'X_best', 'y_star', 'x_rec',
                                            'index') if k in sel})
        self.history.append(rec)
        out = {'x': rec['x'], 'config': self.space.configs(rec['x'][None])[0], 'level': rec['level'],
               'record': rec}
        if 'index' in rec:
            out['index'] = rec['index']
        return out

    def recommend(self, mode=None):
        """
        The configuration to report: {'x', 'config', 'mean'} with 'mean' the predicted target value
        in raw units (inverse transform of mu_T). Refits first if data arrived since the last fit.
        """
        if self.model is None or self._model_N != self.n_points():
            self.fit()
        x, m = recommend(self.model, self.X[self.L - 1], mode or self.recommend_mode, space=self.space,
                         rng=np.random.default_rng([self.seed, 2]))
        return {'x': x, 'config': self.space.configs(x[None])[0], 'mean': float(self.transform.inverse(m))}

    # ---- persistence
    def state(self):
        tr = self.transform
        return _jsonable({
            'X': self.X, 'y': self.y, 'spent': self.spent, 'history': self.history,
            'rng': self.rng.bit_generator.state, 'costs': self.costs, 'criterion': self.criterion,
            'mode': self.mode, 'budget': self.budget, 'seed': self.seed,
            'recommend_mode': self.recommend_mode, 'select_kw': self.select_kw,
            'transform': {'kind': tr.kind, 'cap': tr.cap, 'shift_frac': tr.shift_frac},
            'cand_seen': self.cand_seen,
        })

    def save(self, path):
        """Writes the state as JSON (NaN / inf allowed). The model is not saved: it is refitted."""
        with open(path, 'w') as fh:
            json.dump(self.state(), fh)

    @classmethod
    def load(cls, path, make_model, space, candidates=None):
        """Restores a saved state; make_model, space (and, in pool mode, candidates) are supplied
        again (they are code or data)."""
        with open(path) as fh:
            s = json.load(fh)
        bo = cls(make_model, space, s['costs'], criterion=s['criterion'], mode=s['mode'],
                 budget=s['budget'], transform=OutputTransform(**s['transform']), seed=s['seed'],
                 recommend_mode=s['recommend_mode'], select_kw=s['select_kw'], candidates=candidates)
        if candidates is not None and s.get('cand_seen') is not None:
            bo.cand_seen = np.asarray(s['cand_seen'], dtype=bool)
        bo.X = [np.asarray(X, dtype=float).reshape(-1, space.d) for X in s['X']]
        bo.y = [np.asarray(y, dtype=float) for y in s['y']]
        bo.spent, bo.history = float(s['spent']), s['history']
        bo.rng.bit_generator.state = s['rng']
        return bo


# =====================================================================
# Closed loop (benchmarks)
# =====================================================================
def _tell_initial(bo, oracles, X_init, y_init, count_init_cost):
    """Records run_bo_loop's initial design (its docstring gives the cost rule of each mode)."""
    space = bo.space
    listed = []                                    # (level, x, y) in listing order
    for l, X in enumerate(X_init):
        X = np.asarray(X, dtype=float)
        if X.size == 0:
            continue
        X = X.reshape(-1, space.d)
        Y = (np.ravel(oracles[l](space.from_unit(X))) if y_init is None or y_init[l] is None
             else np.ravel(y_init[l]))
        listed += [(l, x, float(y)) for x, y in zip(X, Y)]
    if bo.mode != 'prefix':
        for l, x, y in listed:
            bo.tell(x, l, y, cost=bo.costs[l] if count_init_cost else 0.0)
        return
    runs = {}                                      # snapped point -> [x as listed first, {level: y}]
    for l, x, y in listed:
        runs.setdefault(tuple(bo._unit(x)), [x, {}])[1][l] = y
    for k in range(bo.L):                          # level by level, points in listing order
        for x, ys in runs.values():
            top = max(ys)
            if k > top:
                continue
            y = ys[k] if k in ys else float(np.ravel(oracles[k](space.from_unit(bo._unit(x)[None])))[0])
            bo.tell(x, k, y, cost=bo.costs[top] if (k == top and count_init_cost) else 0.0)


def run_bo_loop(make_model, space, oracles, costs, budget, X_init, y_init=None, criterion='mf_logei',
                mode='single', seed=0, transform=None, evaluate=None, count_init_cost=True,
                recommend_mode='in_sample', select_kw=None, verbose=False):
    """
    Runs BO until no level is affordable.

    oracles  : list of L functions, oracles[l](V) -> y for an (n, d) array of values.
    X_init   : list of L arrays of initial unit coordinates; y_init: their outputs (None: evaluated
               with the oracles). In 'prefix' mode a point listed at level l is one run to level l:
               its levels 0..l are all recorded (values from y_init where the point is listed at that
               level, else from the oracles) and it is charged cost[l] once, as in the loop. In
               'single' and 'nested' mode every listed (point, level) pair is charged cost[level].
    budget   : total cost, the initial design included when count_init_cost (the default).
    evaluate : optional function(bo, model) -> dict, added to each record after its fit (e.g. the
               regret of the recommendation). It is skipped when that fit failed (the record then
               holds 'fallback'), so it never sees an earlier model.
    Other arguments as in BayesOptMF. In 'nested' mode an evaluation at level l runs levels 0..l
    (each charged); in 'prefix' mode it observes levels 0..l for the cost of level l.

    Returns (bo, history): one record per decision plus a final record (fit on all data, no decision).
    """
    bo = BayesOptMF(make_model, space, costs, criterion=criterion, mode=mode, budget=budget,
                    transform=transform, seed=seed, recommend_mode=recommend_mode, select_kw=select_kw)
    _tell_initial(bo, oracles, X_init, y_init, count_init_cost)

    while True:
        out = bo.ask()
        if out is None:
            break
        rec, level = out['record'], out['level']
        if evaluate is not None and bo.model is not None:          # None when this ask's fit failed
            rec.update(evaluate(bo, bo.model))
        V = space.from_unit(out['x'][None])
        for k in acq.observed_levels(level, mode):
            y = float(np.ravel(oracles[k](V))[0])
            cost = bo.costs[k] if mode != 'prefix' else (bo.costs[level] if k == level else 0.0)
            bo.tell(out['x'], k, y, cost=cost)
            if k == level:
                rec['y'] = y
        if verbose:
            print(f"  spent {rec['spent']:7.2f} | N {rec['N']} | -> level {level} at "
                  f"{np.round(out['x'], 4).tolist()}, y = {rec['y']:.4g}"
                  + (f" | FALLBACK {rec['fallback']}" if 'fallback' in rec else ""))

    final = {'spent': bo.spent, 'N': bo.n_points()}
    try:
        t0 = time.perf_counter()
        model, msgs = bo.fit()
        final.update(fit_time=time.perf_counter() - t0, warnings=msgs)
        if evaluate is not None:
            final.update(evaluate(bo, model))
    except FAILURES as e:
        final['fallback'] = f"fit: {type(e).__name__}: {e}"
    bo.history.append(final)
    return bo, bo.history
