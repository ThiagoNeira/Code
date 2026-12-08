# replay.py
"""
Replay of multi-fidelity HPO on stored learning curves (stage P3, LCBench): every method may only
choose among the stored configurations, and an "evaluation" looks up the stored validation error
instead of training. The oracle of level l returns the error at epoch epochs[l].

Conventions shared by every arm:
  - Fidelity: epoch prefixes ('prefix' mode). An evaluation at level l observes levels 0..l (the
    checkpoints of one run) and is charged cost[l] = epochs[l]. A configuration seen only at a lower
    level can be promoted; the promotion restarts training and is charged the full cost[l] (no
    continuation from checkpoints, for every arm), and only the new levels are recorded.
  - No (configuration, level) pair is evaluated twice (bo.loop.candidate_mask).
  - The data are one seed per configuration, so no noise is added: the stored value is the truth.
  - Regret of a recommendation: its validation error at the final epoch minus the best final
    validation error in the pool. The test error of the recommendation is recorded too.
  - Records: a list of dicts {'spent', 'regret', 'test', 'index', 'level'}. 'spent' is the cost of
    the data the recommendation was made from. Model arms recommend in-sample (the best predicted
    target value among the configurations evaluated at the target) and also record the pool-wide
    recommendation (the best predicted target value over the whole pool, which MFKG's value assumes)
    as 'regret_pool', 'test_pool', 'index_pool': a diagnostic, since that configuration may never
    have been trained to the final epoch. Model arms record once per decision (the fit made
    before it) plus a final record on all data; the baselines record after every evaluation.

Arms:
  run_rff        MF_RFF_bayes in bo.loop.BayesOptMF's pool mode (criterion 'mf_logei' with L >= 2,
                 'logei' with one level); recommendation in-sample (argmin of mu_T over the evaluated
                 target configurations).
  run_rff_mfkg   MF_RFF_bayes with the pool MFKG criterion (below); the KG inputs come from the
                 model's coupled draws (Gaussian conditioning on the draws, as ALC). In-sample.
  run_gp         BoTorch GP arms, scored exactly on the pool: 'logei' (SingleTaskGP with qLogNEI) and
                 'mfkg' (SingleTaskMultiFidelityGP, fidelity input epochs / final, with the pool
                 MFKG criterion). In-sample recommendation.
  random_search  target evaluations of random unseen configurations after the initial target ones;
                 recommendation: the best observed target value.
  hyperband      Hyperband (Li et al. 2017) over the pool with any list of rung epochs, eta = 3,
                 promotions restarted; recommendation: the best observed target value (before any
                 target evaluation, the best value at the highest rung reached).
  bohb           BOHB (Falkner, Klein and Hutter 2018): a reimplementation of hpbandster's KDE
                 config generator with its defaults, on the Hyperband schedule; each proposal goes to
                 the nearest unseen pool configuration. Recommendation as hyperband.
  dehb           DEHB (Awad, Mallik and Hutter 2021) from the `dehb` package (ask/tell); each
                 proposal goes to the nearest pool configuration not yet seen at that rung or above.
                 Recommendation as hyperband.

Pool MFKG (multi-fidelity knowledge gradient, Wu et al. 2019, with the inner maximization over the
finite pool, i.e. the discrete KG of Frazier, Powell and Dayanik 2009), for maximization of
g = -(transformed error):
    KG(x, l) = E[ max_i mu_{n+1}(x_i) ] - max_i mu_n(x_i),   x_i over the pool at the target level,
with mu_{n+1}(x_i) = mu_n(x_i) + b_i Z, Z ~ N(0, 1), b_i = Cov(g_T(x_i), y_l(x)) / sd(y_l(x)). The
choice is argmax over the unseen pairs of KG / cost[l] (Wu et al.'s inverse-cost utility). Only the
observation at level l enters the criterion: the free lower levels of a prefix run are ignored
(using them would be trace-aware KG).
"""
import time
import warnings
import numpy as np
from scipy.special import ndtr

from bo.loop import BayesOptMF, candidate_mask, FAILURES
from bo.space import SearchSpace
from bo.transforms import OutputTransform

KG_ZMAX = 10.0          # lines dominated by the current best line on |Z| <= KG_ZMAX are dropped (phi(10) ~ 8e-23)


class Curves:
    """
    Stored curves of one dataset. val, test: (n_c, n_epochs + 1) errors indexed by epoch (0 = untrained);
    U: (n_c, d) unit coordinates of the configurations; epochs: the epoch of each level, low -> high.
    """

    def __init__(self, U, val, test, epochs):
        self.U = np.asarray(U, dtype=float)
        self.val = np.asarray(val, dtype=float)
        self.test = np.asarray(test, dtype=float)
        self.epochs = [int(e) for e in epochs]
        self.costs = np.array(self.epochs, dtype=float)
        self.final = self.epochs[-1]
        self.best = float(np.min(self.val[:, self.final]))

    @property
    def n(self):
        return len(self.U)

    @property
    def d(self):
        return self.U.shape[1]

    @property
    def L(self):
        return len(self.epochs)

    def value(self, i, level):
        """The stored validation error of configuration i at level `level` (the oracle)."""
        return float(self.val[i, self.epochs[level]])

    def target_only(self):
        """The same curves with the final epoch as the only level."""
        return Curves(self.U, self.val, self.test, [self.final])

    def _score(self, i):
        if i is None:
            return np.nan, np.nan, -1
        return float(self.val[i, self.final] - self.best), float(self.test[i, self.final]), int(i)

    def record(self, spent, i, level=None, i_pool=False, paid=True):
        """
        A record for recommendation i (None: no recommendation yet). 'paid' is False when i has not
        been evaluated at the target by the arm (Hyperband-family arms before their first target
        evaluation recommend the best configuration at the highest rung reached); its regret is the
        configuration's final value all the same, so summaries skip unpaid records
        (lcbench_bo.at_cost). Model arms also pass i_pool, the pool-wide recommendation (best
        predicted target value over the whole pool, evaluated at the target or not), scored as
        'regret_pool', 'test_pool', 'index_pool'.
        """
        reg, tst, idx = self._score(i)
        rec = {'spent': float(spent), 'regret': reg, 'test': tst, 'index': idx, 'level': level,
               'paid': bool(paid) and i is not None}
        if i_pool is not False:
            rec['regret_pool'], rec['test_pool'], rec['index_pool'] = self._score(i_pool)
        return rec


def _init_cost(curves, init):
    """Cost of an initial design {level: indices} in prefix mode (each configuration at its top level)."""
    return float(sum(curves.costs[l] for l in _top_levels(init).values()))


def _top_levels(init):
    """{configuration: highest level listed} of an initial design {level: indices}."""
    top = {}
    for l, idx in init.items():
        for i in idx:
            top[int(i)] = max(top.get(int(i), -1), int(l))
    return top


def _prefix_observe(i, level, seen, curves, tell):
    """Records the new levels 0..level of configuration i via tell(i, k, y, cost); charges cost[level]
    once (a promotion restarts the run). Returns the target-level y if observed, else None."""
    y_top = None
    for k in range(level + 1):
        if seen[i, k]:
            continue
        y = curves.value(i, k)
        tell(i, k, y, curves.costs[level] if k == level else 0.0)
        if k == curves.L - 1:
            y_top = y
    return y_top


# =====================================================================
# Discrete knowledge gradient (exact)
# =====================================================================
def _f(z):
    return z * ndtr(z) + np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


def _kg_envelope(a, b):
    """E[max_i (a_i + b_i Z)] - max_i a_i for Z ~ N(0, 1), exactly (Frazier et al. 2009, algorithm 1)."""
    order = np.lexsort((a, b))                        # by slope, then intercept
    a, b = a[order], b[order]
    last = np.append(b[1:] != b[:-1], True)           # equal slopes: keep the largest intercept
    a, b = a[last], b[last]
    A, B, C = [a[0]], [b[0]], [-np.inf]               # upper envelope; C[k]: where line k takes over
    for ai, bi in zip(a[1:], b[1:]):
        while True:
            c = (A[-1] - ai) / (bi - B[-1])
            if c <= C[-1] and len(A) > 1:
                A.pop(); B.pop(); C.pop()
            else:
                break
        if c <= C[-1]:                                # only reachable with one line left: it never wins
            A[-1], B[-1] = ai, bi
            continue
        A.append(ai); B.append(bi); C.append(c)
    B, C = np.array(B), np.array(C[1:])
    return float(np.sum(np.diff(B) * _f(-np.abs(C))))


def discrete_kg(a, B, zmax=KG_ZMAX):
    """
    Exact discrete KG of n_cand observations: a (n,) current means over the pool (maximization),
    B (n, n_cand) slopes b_i = Cov(g(x_i), y) / sd(y) of each candidate observation. Returns (n_cand,)
    E[max_i (a_i + B_ij Z)] - max_i a_i >= 0. Lines below the current best line on |Z| <= zmax are
    dropped first (their contribution is below phi(zmax) relative).
    """
    a = np.asarray(a, dtype=float)
    B = np.asarray(B, dtype=float).reshape(len(a), -1)
    i_star = int(np.argmax(a))
    D = (a - a[i_star])[:, None]
    dB = B - B[i_star]
    keep = (D + zmax * dB > 0) | (D - zmax * dB > 0)
    keep[i_star] = True
    out = np.zeros(B.shape[1])
    for j in range(B.shape[1]):
        k = np.flatnonzero(keep[:, j])
        if len(k) > 1:
            out[j] = max(0.0, _kg_envelope(a[k], B[k, j]))
    return out


def _kg_select(a, cov_var, allowed, mask, costs):
    """
    Pool MFKG choice. cov_var(l, ok) -> (Cov (n, len(ok)), Var y (len(ok),)) for level l and candidates
    ok. Returns ((index, level), crit per level), or (None, crit) if no finite value. Ties: the lowest level.
    """
    crit = np.full(len(costs), -np.inf)
    best = (-np.inf, None)
    for l in allowed:
        ok = np.flatnonzero(mask[:, l])
        C, v = cov_var(l, ok)
        kg = discrete_kg(a, C / np.sqrt(np.maximum(v, 1e-300))[None, :])
        kg = np.where(np.isfinite(kg), kg, -np.inf)
        j = int(np.argmax(kg))
        crit[l] = kg[j] / costs[l]
        if crit[l] > best[0]:
            best = (crit[l], (int(ok[j]), l))
    return best[1], crit


# =====================================================================
# MF-RFF (bo.loop.BayesOptMF, pool mode)
# =====================================================================
def run_rff(curves, init, budget, make_model, transform=None, seed=0, select_kw=None):
    """
    curves : Curves (L levels; use curves.target_only() for the single-fidelity arm).
    init   : {level: indices} initial design; in prefix mode a configuration listed at level l also
             gives levels below l. Its cost counts against `budget`.
    make_model : function returning a new, unfitted MF_RFF_bayes with L = curves.L levels.
    transform  : OutputTransform kwargs (e.g. dict(kind='log', cap=1.0)) or None.
    Returns (records, info) with info = {'n_fallback' (decisions that fell back), 'final_fallback'
    (None, or the error of a failed final fit: the last record is then the best observed target
    value), 'fit_time', 'acq_time', 'time', 'levels', 'chosen' [(index, level) per decision], 'spent'}.
    """
    t0 = time.perf_counter()
    L, T = curves.L, curves.L - 1
    criterion = 'mf_logei' if L > 1 else 'logei'
    tf = OutputTransform(**transform) if transform else None
    bo = BayesOptMF(make_model, SearchSpace.unit_cube(curves.d), curves.costs, criterion=criterion,
                    mode='prefix', budget=budget, transform=tf, seed=seed, select_kw=select_kw,
                    candidates=curves.U)
    idx_T = []

    def tell(i, k, y, cost):
        bo.tell(None, k, y, cost=cost, index=i)
        if k == T:
            idx_T.append(i)

    for i, l in _top_levels(init).items():
        _prefix_observe(i, l, bo.cand_seen, curves, tell)

    def recommendation():
        """(in-sample, pool-wide) recommendations; both the best observed target value without a current model."""
        if bo.model is None or bo._model_N != bo.n_points() or not idx_T:
            i = idx_T[int(np.nanargmin(bo.y[T]))] if idx_T else None
            return i, i
        mean = rff_pool_mean(bo.model, curves.U)
        return idx_T[int(np.argmin(mean[np.asarray(idx_T)]))], int(np.argmin(mean))

    recs, levels, chosen = [], [], []
    while True:
        spent = bo.spent
        out = bo.ask()
        if out is None:
            break
        r_in, r_pool = recommendation()
        recs.append(curves.record(spent, r_in, level=out['level'], i_pool=r_pool))
        levels.append(out['level'])
        chosen.append((int(out['index']), int(out['level'])))
        _prefix_observe(out['index'], out['level'], bo.cand_seen, curves, tell)
    final_fallback = None
    try:
        bo.fit()
    except FAILURES as e:                       # the final record falls back to the best observed value
        bo.model = None
        final_fallback = f"fit: {type(e).__name__}: {e}"
    r_in, r_pool = recommendation()
    recs.append(curves.record(bo.spent, r_in, i_pool=r_pool))
    hist = bo.history
    info = {'n_fallback': int(sum('fallback' in h for h in hist)), 'final_fallback': final_fallback,
            'fit_time': float(sum(h.get('fit_time', 0.0) for h in hist)),
            'acq_time': float(sum(h.get('acq_time', 0.0) for h in hist)),
            'time': time.perf_counter() - t0, 'levels': levels, 'chosen': chosen,
            'spent': bo.spent}
    return recs, info


# =====================================================================
# Shared loop of the arms that fit their own model (MF-RFF MFKG, BoTorch GPs)
# =====================================================================
def _model_loop(curves, init, budget, seed, fit_and_score, select):
    """
    fit_and_score(I, Y) -> (state, rec_in, rec_pool) (or raises): fits on the data, I[l] / Y[l] the
    configuration indices and raw values per level; rec_in / rec_pool are the in-sample and pool-wide
    recommendations. select(state, allowed, mask) -> (index, level) or None. A failed fit or selection falls back to a random
    allowed pair at the cheapest level (recommendation: best observed target value); 'n_fallback'
    counts those decisions, and 'final_fallback' holds the error of a failed final fit (None if it
    succeeded). Returns (records, info).
    """
    t0 = time.perf_counter()
    L, T = curves.L, curves.L - 1
    costs = curves.costs
    rng = np.random.default_rng([seed, 5])
    seen = np.zeros((curves.n, L), dtype=bool)
    I = [[] for _ in range(L)]
    Y = [[] for _ in range(L)]
    spent = 0.0

    def tell(i, k, y, cost):
        nonlocal spent
        I[k].append(i)
        Y[k].append(y)
        seen[i, k] = True
        spent += cost

    for i, l in _top_levels(init).items():
        _prefix_observe(i, l, seen, curves, tell)

    recs, levels, chosen, n_fallback, t_fit, t_acq = [], [], [], 0, 0.0, 0.0
    while True:
        mask = candidate_mask(seen, 'prefix')
        allowed = [l for l in range(L) if costs[l] <= budget - spent + 1e-9 and mask[:, l].any()]
        ta = time.perf_counter()
        state, rec_i, rec_p, fit_error = None, None, None, None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                state, rec_i, rec_p = fit_and_score(I, Y)
        except Exception as e:                                    # noqa: BLE001 (any fit failure)
            state, fit_error = None, f"fit: {type(e).__name__}: {e}"
        tb = time.perf_counter()
        t_fit += tb - ta
        choice = None
        if state is not None and allowed:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    choice = select(state, allowed, mask)
            except Exception:                                     # noqa: BLE001 (any selection failure)
                choice = None
        if state is None:
            rec_i = rec_p = I[T][int(np.argmin(Y[T]))] if I[T] else None
        recs.append(curves.record(spent, rec_i, i_pool=rec_p))
        if not allowed:
            final_fallback = fit_error if state is None else None    # the final record, no decision
            break
        if choice is None:
            n_fallback += 1
            l = min(allowed, key=lambda k: costs[k])
            choice = (int(rng.choice(np.flatnonzero(mask[:, l]))), l)
        t_acq += time.perf_counter() - tb
        i, l = choice
        recs[-1]['level'] = l
        levels.append(l)
        chosen.append((i, l))
        _prefix_observe(i, l, seen, curves, tell)

    return recs, {'n_fallback': int(n_fallback), 'final_fallback': final_fallback,
                  'fit_time': t_fit, 'acq_time': t_acq,
                  'time': time.perf_counter() - t0, 'levels': levels, 'chosen': chosen, 'spent': spent}


# =====================================================================
# MF-RFF with the pool MFKG
# =====================================================================
def rff_pool_mean(model, U):
    """predict's target mean of a fitted MF_RFF_bayes at U, without gradients (trajectory_moments)."""
    mo = model.trajectory_moments(U, level=model.L - 1)
    return np.mean(mo['mu'], axis=1) + mo['y_mean']


def rff_kg_inputs(model, U):
    """
    KG inputs of a fitted MF_RFF_bayes (L >= 2) on the pool U (in model output units, maximizing
    g = -f): a (n,) = -mean_T, and cov_var(l, ok) -> (Cov(g_T(U), y_l(U[ok])) (n, len(ok)),
    Var y_l(U[ok])), from the centered coupled draws Z (Gaussian conditioning on the draws, as ALC):
    Cov = -Zc_T Zc_l[ok]^T / S and Var y_l = Var_s Z_l + mean(sig2_draws[l]).
    """
    T = model.L - 1
    mo = model.trajectory_moments(U, level=T)
    a = -(np.mean(mo['mu'], axis=1) + mo['y_mean'])
    Zc = [Z - Z.mean(axis=1, keepdims=True) for Z in mo['Z']]
    S = Zc[T].shape[1]

    def cov_var(l, ok):
        Zl = Zc[l][ok]
        return -(Zc[T] @ Zl.T) / S, np.mean(Zl ** 2, axis=1) + float(np.mean(model.sig2_draws[l]))
    return a, cov_var


def run_rff_mfkg(curves, init, budget, make_model, transform=None, seed=0):
    """MF-RFF with the pool MFKG (module docstring); arguments as run_rff (curves with L >= 2)."""
    if curves.L < 2:
        raise ValueError("run_rff_mfkg needs at least two levels.")
    T = curves.L - 1

    def fit_and_score(I, Y):
        tf = OutputTransform(**(transform or {'kind': 'none'})).fit(Y)
        X_list = [curves.U[np.asarray(ix, dtype=int)] for ix in I]
        y_list = [tf.transform(np.asarray(v, dtype=float)) for v in Y]
        model = make_model().fit(X_list, y_list)
        a, cov_var = rff_kg_inputs(model, curves.U)
        I_T = np.asarray(I[T], dtype=int)
        return (a, cov_var), int(I_T[np.argmax(a[I_T])]), int(np.argmax(a))

    def select(state, allowed, mask):
        a, cov_var = state
        return _kg_select(a, cov_var, allowed, mask, curves.costs)[0]

    return _model_loop(curves, init, budget, seed, fit_and_score, select)


# =====================================================================
# BoTorch GP arms, scored on the pool
# =====================================================================
def run_gp(kind, curves, init, budget, transform=None, seed=0, chunk=500):
    """
    kind   : 'logei' (SingleTaskGP on curves with one level; use curves.target_only()) or 'mfkg'
             (SingleTaskMultiFidelityGP on all levels, fidelity input epochs / final, pool MFKG).
    Other arguments as run_rff. The GP is fitted on -transform(y). Returns (records, info).
    """
    from harness.bo_gp import _fit, _torch
    torch = _torch()
    from botorch.models import SingleTaskGP, SingleTaskMultiFidelityGP
    from botorch.models.transforms import Standardize
    from botorch.acquisition import qLogNoisyExpectedImprovement

    if kind not in ('mfkg', 'logei'):
        raise ValueError(f"kind must be 'mfkg' or 'logei'; got {kind!r}.")
    L, T, d = curves.L, curves.L - 1, curves.d
    if kind == 'logei' and L != 1:
        raise ValueError("kind='logei' takes curves with one level (curves.target_only()).")
    if kind == 'mfkg' and L < 2:
        raise ValueError("kind='mfkg' needs at least two levels.")
    dt = torch.double
    s_lev = curves.costs / curves.costs[T]
    Ut = torch.as_tensor(curves.U, dtype=dt)
    n = curves.n
    rng_t = np.random.default_rng([seed, 6])

    def inputs(idx, level):
        Xt = Ut[np.asarray(idx, dtype=int)]
        if kind == 'logei':
            return Xt
        return torch.cat([Xt, torch.full((len(Xt), 1), float(s_lev[level]), dtype=dt)], dim=1)

    def fit_and_score(I, Y):
        torch.manual_seed(int(rng_t.integers(2 ** 31)))
        tf = OutputTransform(**transform).fit(Y) if transform else None
        tr = (lambda v: tf.transform(np.asarray(v, float))) if tf else (lambda v: np.asarray(v, float))
        train_X = torch.cat([inputs(I[l], l) for l in range(L) if I[l]])
        train_Y = torch.as_tensor(-np.concatenate([tr(Y[l]) for l in range(L) if Y[l]]), dtype=dt)[:, None]
        if kind == 'logei':
            model = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=1))
        else:
            model = SingleTaskMultiFidelityGP(train_X, train_Y, iteration_fidelity=d,
                                              outcome_transform=Standardize(m=1))
        _fit(model)
        model.eval()
        with torch.no_grad():
            m_pool = model.posterior(inputs(np.arange(n), T)).mean.ravel().numpy()
        I_T = np.asarray(I[T], dtype=int)
        return (model, train_X), int(I_T[np.argmax(m_pool[I_T])]), int(np.argmax(m_pool))

    def select(state, allowed, mask):
        model, train_X = state
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter('ignore')
            if kind == 'logei':
                acqf = qLogNoisyExpectedImprovement(model, X_baseline=train_X, prune_baseline=True)
                ok = np.flatnonzero(mask[:, 0])
                vals = np.empty(len(ok))
                for s in range(0, len(ok), chunk):
                    vals[s:s + chunk] = acqf(Ut[ok[s:s + chunk]][:, None, :]).numpy()
                vals = np.where(np.isfinite(vals), vals, -np.inf)
                return int(ok[int(np.argmax(vals))]), 0
            P_T = inputs(np.arange(n), T)
            post_T = model.posterior(P_T)
            a = post_T.mean.ravel().numpy()
            cov_T = post_T.distribution.covariance_matrix.numpy()
            noise = float(model.likelihood.noise.mean()) * float(model.outcome_transform.stdvs.squeeze()) ** 2

            def cov_var(l, ok):
                if l == T:
                    return cov_T[:, ok], np.diag(cov_T)[ok] + noise
                cov = model.posterior(torch.cat([P_T, inputs(ok, l)])).distribution.covariance_matrix.numpy()
                return cov[:n, n:], np.diag(cov)[n:] + noise
            return _kg_select(a, cov_var, allowed, mask, curves.costs)[0]

    return _model_loop(curves, init, budget, seed, fit_and_score, select)


# =====================================================================
# Model-free baselines on the pool
# =====================================================================
def random_search(curves, init_T, budget, rng):
    """
    Target evaluations: first the configurations in init_T, then random unseen ones, until the
    budget is spent. Recommendation: the best observed target value. Returns (records, info).
    """
    T = curves.L - 1
    c = curves.costs[T]
    order = list(dict.fromkeys(int(i) for i in init_T))
    rest = np.setdiff1d(np.arange(curves.n), order)
    order += list(rng.permutation(rest))
    recs, spent, best = [], 0.0, (np.inf, None)
    for i in order:
        if spent + c > budget + 1e-9:
            break
        y = curves.value(i, T)
        spent += c
        if y < best[0]:
            best = (y, i)
        recs.append(curves.record(spent, best[1], level=T))
    return recs, {'spent': spent}


class _RungTracker:
    """Evaluations at rung epochs with the restart cost; recommendation as Hyperband's (the best target
    value, or before any target evaluation the best at the highest rung reached, flagged unpaid)."""

    def __init__(self, curves, rungs):
        self.curves, self.rungs = curves, [int(e) for e in rungs]
        if self.rungs[-1] != curves.final:
            raise ValueError(f"the last rung must be the target epoch {curves.final}; got {rungs}.")
        self.R = len(self.rungs)
        self.seen = np.zeros((curves.n, self.R), dtype=bool)
        self.data = [[] for _ in range(self.R)]                 # (index, error) per rung
        self.recs, self.spent, self.chosen = [], 0.0, []          # chosen: evaluated (index, rung)
        self.best_T, self.best_hi = (np.inf, None), (-1, np.inf, None)

    def fits(self, r, budget):
        return self.spent + self.rungs[r] <= budget + 1e-9

    def unseen(self, r):
        """Configurations not yet observed at rung r or above."""
        return np.flatnonzero(~self.seen[:, r:].any(axis=1))

    def evaluate(self, i, r):
        y = float(self.curves.val[i, self.rungs[r]])
        self.spent += self.rungs[r]
        self.seen[i, r] = True
        self.chosen.append((int(i), int(r)))
        self.data[r].append((int(i), y))
        if r == self.R - 1 and y < self.best_T[0]:
            self.best_T = (y, int(i))
        if r > self.best_hi[0] or (r == self.best_hi[0] and y < self.best_hi[1]):
            self.best_hi = (r, y, int(i))
        paid = self.best_T[1] is not None
        rec_i = self.best_T[1] if paid else self.best_hi[2]
        self.recs.append(self.curves.record(self.spent, rec_i, level=r, paid=paid))
        return y


def hyperband(curves, budget, rng, rungs, eta=3):
    """
    Hyperband over the pool. rungs: increasing epochs (the last is the target epoch), e.g. [5, 51]
    or [2, 6, 17, 51]; an evaluation at rung r costs rungs[r] epochs (promotions restart). Bracket s
    (s = s_max .. 0) starts n_s = ceil((s_max + 1) / (s + 1) * eta^s) unseen configurations at rung
    s_max - s and promotes the best 1/eta to the next rung, up to the target; brackets cycle until an
    evaluation no longer fits the budget. Returns (records, info).
    """
    rungs = [int(e) for e in rungs]
    if rungs[-1] != curves.final:
        raise ValueError(f"the last rung must be the target epoch {curves.final}; got {rungs}.")
    R = len(rungs)
    s_max = R - 1
    pool = list(rng.permutation(curves.n))
    recs, spent = [], 0.0
    best_T = (np.inf, None)
    best_hi = (-1, np.inf, None)

    def evaluate(i, r):
        nonlocal spent, best_T, best_hi
        y = float(curves.val[i, rungs[r]])
        spent += rungs[r]
        if r == R - 1 and y < best_T[0]:
            best_T = (y, i)
        if r > best_hi[0] or (r == best_hi[0] and y < best_hi[1]):
            best_hi = (r, y, i)
        paid = best_T[1] is not None
        rec_i = best_T[1] if paid else best_hi[2]
        recs.append(curves.record(spent, rec_i, level=r, paid=paid))
        return y

    while True:
        for s in range(s_max, -1, -1):
            n = int(np.ceil((s_max + 1) / (s + 1) * eta ** s))
            if len(pool) < n:
                return recs, {'spent': spent, 'pool_exhausted': True}
            configs = [int(pool.pop()) for _ in range(n)]
            for r in range(s_max - s, R):
                ys = []
                for i in configs:
                    if spent + rungs[r] > budget + 1e-9:
                        return recs, {'spent': spent}
                    ys.append(evaluate(i, r))
                if r < R - 1:
                    keep = max(1, len(configs) // eta)
                    configs = [configs[j] for j in np.argsort(ys, kind='stable')[:keep]]


# =====================================================================
# BOHB (reimplementation of hpbandster's config generator, pool mode)
# =====================================================================
class _BOHBKDE:
    """
    hpbandster's BOHB config generator (bohb.py, defaults) for d continuous parameters in [0, 1]:
    per rung, a 'good' KDE on the best top_n_percent and a 'bad' KDE on the rest (product Gaussian
    kernels, statsmodels' normal-reference bandwidths 1.06 sd n^(-1/(4+d)), floored at min_bandwidth),
    fitted once both sets have more than d points; proposals use the model of the highest such rung,
    num_samples draws from the good KDE with bandwidths times bandwidth_factor (truncated to [0, 1]),
    keeping the draw with the smallest bad / good density ratio; a random_fraction of proposals is random.
    """

    def __init__(self, d, rng, top_n_percent=15, num_samples=64, random_fraction=1 / 3,
                 bandwidth_factor=3.0, min_bandwidth=1e-3, min_points=None):
        self.d, self.rng = d, rng
        self.top, self.ns, self.rf = top_n_percent, num_samples, random_fraction
        self.bwf, self.min_bw = bandwidth_factor, min_bandwidth
        self.min_points = d + 1 if min_points is None else min_points

    def _kde(self, X):
        bw = 1.06 * np.std(X, axis=0) * len(X) ** (-1.0 / (4 + self.d))
        return X, np.maximum(bw, self.min_bw)

    @staticmethod
    def _pdf(kde, x):
        X, bw = kde
        z = (x[:, None, :] - X[None, :, :]) / bw
        return np.mean(np.exp(-0.5 * np.sum(z * z, axis=2)) / np.prod(bw * np.sqrt(2 * np.pi)), axis=1)

    def model(self, X, y):
        """(good KDE, bad KDE) from configurations X (N, d) with losses y, or None if too few points."""
        N = len(y)
        if N <= self.min_points - 1:
            return None
        n_good = max(self.min_points, (self.top * N) // 100)
        n_bad = max(self.min_points, ((100 - self.top) * N) // 100)
        idx = np.argsort(y, kind='stable')
        good, bad = X[idx[:n_good]], X[idx[n_good:n_good + n_bad]]
        if len(good) <= self.d or len(bad) <= self.d:
            return None
        return self._kde(good), self._kde(bad)

    def propose(self, models):
        """A vector in [0, 1]^d, or None for a random proposal. models: list of rung models (or None)."""
        from scipy.stats import truncnorm
        fitted = [m for m in models if m is not None]
        if not fitted or self.rng.random() < self.rf:
            return None
        good, bad = fitted[-1]
        X, bw = good
        bw_s = self.bwf * np.maximum(bw, self.min_bw)
        m = X[self.rng.integers(0, len(X), size=self.ns)]
        lo, hi = (0.0 - m) / bw_s, (1.0 - m) / bw_s
        V = truncnorm.rvs(lo, hi, loc=m, scale=bw_s, random_state=self.rng)
        ratio = np.maximum(1e-32, self._pdf(bad, V)) / np.maximum(self._pdf(good, V), 1e-32)
        return V[int(np.argmin(ratio))]


def bohb(curves, budget, rng, rungs, eta=3, **kde_kw):
    """
    BOHB over the pool: Hyperband's brackets (as hyperband) with the first-rung configurations of
    each bracket proposed by _BOHBKDE one at a time (the model is refitted after every evaluation);
    a proposal goes to the nearest (Euclidean, unit cube) configuration not yet seen at the bracket's
    first rung or above, a random proposal to a random such configuration. Promotions restart.
    Returns (records, info).
    """
    tr = _RungTracker(curves, rungs)
    R, s_max = tr.R, tr.R - 1
    kde = _BOHBKDE(curves.d, rng, **kde_kw)
    n_model = 0

    def models():
        out = []
        for r in range(R):
            if not tr.data[r]:
                out.append(None)
                continue
            idx, y = zip(*tr.data[r])
            out.append(kde.model(curves.U[list(idx)], np.array(y)))
        return out

    while True:
        for s in range(s_max, -1, -1):
            n = int(np.ceil((s_max + 1) / (s + 1) * eta ** s))
            r0 = s_max - s
            configs, ys = [], []
            for _ in range(n):
                if not tr.fits(r0, budget):
                    return tr.recs, {'spent': tr.spent, 'n_model': n_model, 'chosen': tr.chosen}
                cand = tr.unseen(r0)
                if not len(cand):
                    return tr.recs, {'spent': tr.spent, 'n_model': n_model, 'chosen': tr.chosen,
                                     'pool_exhausted': True}
                v = kde.propose(models())
                if v is None:
                    i = int(rng.choice(cand))
                else:
                    n_model += 1
                    i = int(cand[np.argmin(np.sum((curves.U[cand] - v) ** 2, axis=1))])
                configs.append(i)
                ys.append(tr.evaluate(i, r0))
            for r in range(r0 + 1, R):
                keep = max(1, len(configs) // eta)
                configs = [configs[j] for j in np.argsort(ys, kind='stable')[:keep]]
                ys = []
                for i in configs:
                    if not tr.fits(r, budget):
                        return tr.recs, {'spent': tr.spent, 'n_model': n_model, 'chosen': tr.chosen}
                    ys.append(tr.evaluate(i, r))


# =====================================================================
# DEHB (the `dehb` package, ask/tell)
# =====================================================================
def dehb(curves, budget, rungs, eta=3, seed=0):
    """
    DEHB over the pool, with min_fidelity = rungs[-1] / eta^(R - 1) so that DEHB's fidelity grid has
    one value per rung (each mapped to the nearest rung). Each DEHB configuration ID is bound to one
    pool row for the whole run: the first time an ID is asked, its vector goes to the nearest
    (Euclidean, unit cube) row not bound to another ID; a promotion (same ID, higher rung) evaluates
    that same row. DEHB is told the row's error. An ID asked again at a rung where its row was
    already evaluated (or above) is told the stored value at no cost and makes no record: no
    (configuration, rung) pair is paid twice. Stops when the next evaluation does not fit the budget.
    Returns (records, info); info['config_ids'] gives the DEHB ID of each evaluation, 'mean_map_dist'
    the mean distance of the bindings, 'n_repeat' the free lookups.

    Until Dec 2026 every ask was mapped afresh to the nearest row not yet seen at that rung, so a
    promoted ID could land on a different row than the one DEHB had ranked (P4's dehb results).
    """
    import tempfile
    import ConfigSpace as CS
    from loguru import logger
    from dehb import DEHB

    tr = _RungTracker(curves, rungs)
    R, d = tr.R, curves.d
    cs = CS.ConfigurationSpace(seed=int(seed))
    cs.add([CS.Float(f'x{j}', (0.0, 1.0)) for j in range(d)])
    names = [f'x{j}' for j in range(d)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        opt = DEHB(cs=cs, dimensions=d, min_fidelity=tr.rungs[-1] / eta ** (R - 1),
                   max_fidelity=tr.rungs[-1], eta=eta, n_workers=1, seed=int(seed),
                   output_path=tmp, save_freq='end', log_level='ERROR')
        logger.remove()                                     # DEHB's file sink in tmp, and its stdout sink
        fids = np.asarray(opt.fidelities, dtype=float)
        if len(fids) != R:
            raise RuntimeError(f"DEHB fidelity grid {fids} does not match the rungs {tr.rungs}")
        row_of, bound = {}, np.zeros(curves.n, dtype=bool)   # DEHB config ID -> its pool row
        config_ids, n_dist, n_repeat, run = [], 0.0, 0, 0
        while True:
            job = opt.ask()
            r = int(np.argmin(np.abs(fids - float(job['fidelity']))))
            cid = int(job['config_id'])
            if cid not in row_of:
                cand = np.flatnonzero(~bound)
                if not len(cand):
                    break
                x = np.array([job['config'][k] for k in names], dtype=float)
                dist = np.sum((curves.U[cand] - x) ** 2, axis=1)
                row_of[cid] = int(cand[np.argmin(dist)])
                bound[row_of[cid]] = True
                n_dist += float(np.sqrt(dist.min()))
            i = row_of[cid]
            if tr.seen[i, r:].any():                    # already paid for at this rung or above
                n_repeat, run = n_repeat + 1, run + 1
                if run > 10000:
                    raise RuntimeError("DEHB keeps asking configurations already evaluated")
                opt.tell(job, {'fitness': float(curves.val[i, tr.rungs[r]]), 'cost': 0.0})
                continue
            run = 0
            if not tr.fits(r, budget):
                break
            y = tr.evaluate(i, r)
            config_ids.append(cid)
            opt.tell(job, {'fitness': y, 'cost': float(tr.rungs[r])})
    return tr.recs, {'spent': tr.spent, 'mean_map_dist': n_dist / max(len(row_of), 1), 'n_repeat': n_repeat,
                     'chosen': tr.chosen, 'config_ids': config_ids}
