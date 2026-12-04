# bo_gp.py
"""
BoTorch GP baselines for the BO study: the standard GP alternatives to MF_RFF_bayes. They run on the
same initial designs, noise streams, output transform, budget and recommendation rules as the MF_RFF
methods (harness/bo_experiment.py), so they pair with them replicate by replicate.

  GP LogEI : SingleTaskGP with BoTorch's defaults (RBF ARD kernel with the dimension-scaled
             log-normal length-scale prior, inferred homoscedastic noise, Standardize), fitted on the
             target data only, with qLogNoisyExpectedImprovement (Ament et al. 2023), q = 1. It mirrors
             'L=1 LogEI': the replicate's initial target points, then target evaluations until the
             budget is spent.
  GP MF-LogEI: SingleTaskMultiFidelityGP with the fidelity as an extra input s_l = c_l / c_T (for PD1,
             epochs / full epochs) and BoTorch's default LinearTruncatedFidelityKernel, with the
             criterion of 'MF-LogEI' (bo.acquisition.mf_ei), so that only the surrogate differs. It
             mirrors the MF methods: the replicate's full initial design. The criterion is
             log EI_T(x) + log alpha_1 + log alpha_2 - log c_l, with
             EI_T the closed-form (Gaussian) log EI of the latent target f(x, s = 1) over Huang's effective
             best (argmax of mu_T - KAPPA sd_T over the evaluated target points, value mu_T there),
             alpha_1 = |Corr(f(x, s_l), f(x, 1))| from the joint posterior (1 at the target) and
             alpha_2 = 1 - sigma_n / sqrt(Var f(x, s_l) + sigma_n^2), sigma_n^2 the inferred noise. Each
             affordable level is optimized over x; the level with the largest value per log cost wins
             (ties: the lowest level).

Both maximize -transform(y): BoTorch maximizes, the study minimizes. Recommendations follow
bo.loop.recommend: in-sample = the evaluated target point with the best target posterior mean; global =
the maximizer of the target posterior mean over the cube, kept only if better than the in-sample one.
A failed fit or acquisition falls back to a random point at the cheapest affordable level and is
counted. Records follow harness.bo_experiment._bo_records: one per decision (each with the fit made
before it) plus a final one on all the data.
"""
import time
import warnings
import numpy as np

EI_OPT = dict(num_restarts=5, raw_samples=512)            # qLogNEI / MF-LogEI optimizer
REC_OPT = dict(num_restarts=2, raw_samples=128)           # global recommendation (as the MF methods)
LBFGS = {'batch_limit': 5, 'maxiter': 200}
KINDS = ('logei', 'mf_logei')
KAPPA = 1.0                                              # incumbent risk aversion, as bo_select


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def _augmented_log_ei(model, best, s, noise_var):
    """
    Augmented log EI (MF-LogEI) of an evaluation at fidelity s, as a BoTorch acquisition function on
    x (b, 1, d): log EI of f(x, 1) over `best` (maximization) + log alpha_1 + log alpha_2.
    """
    import torch
    from botorch.acquisition import AcquisitionFunction
    from botorch.acquisition.analytic import _log_ei_helper
    from botorch.utils.transforms import t_batch_mode_transform

    class AugmentedLogEI(AcquisitionFunction):
        @t_batch_mode_transform(expected_q=1)
        def forward(self, X):
            one = torch.ones(*X.shape[:-1], 1, dtype=X.dtype)
            Z = torch.cat([X, one], dim=-1)                          # (b, 1, d + 1) at the target
            low = s < 1.0
            if low:
                Z = torch.cat([Z, torch.cat([X, one * s], dim=-1)], dim=-2)    # + the point at s
            post = self.model.posterior(Z)
            mu = post.mean[..., 0, 0]
            cov = post.distribution.covariance_matrix
            var_T = cov[..., 0, 0].clamp_min(1e-30)
            var_l = cov[..., -1, -1].clamp_min(1e-30)
            sd_T = var_T.sqrt()
            val = _log_ei_helper((mu - best) / sd_T) + sd_T.log()
            val = val + torch.log1p(-torch.sqrt(noise_var / (var_l + noise_var)))         # alpha_2
            if low:
                val = val + torch.log(cov[..., 0, 1].abs().clamp_min(1e-300)) - 0.5 * (var_T.log() + var_l.log())
            return val

    return AugmentedLogEI(model)


def _fit(model):
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def run_gp_loop(kind, d, oracles, costs, budget, X_init, y_init, f_true, f_star, transform=None,
                X_test=None, y_test=None, seed=0, record_global=True, verbose=False):
    """
    kind      : 'logei' (one level: oracles, costs, X_init, y_init have a single entry, the target) or
                'mf_logei' (all L levels, low -> high fidelity).
    oracles   : noisy oracles per level on unit coordinates, (n, d) -> (n,).
    costs     : (L,) cost per evaluation; budget: total cost, the initial design included.
    X_init, y_init : initial design per level (counted against the budget).
    f_true, f_star : noise-free target and its minimum (for the regret only; never seen by the loop).
    transform : None or bo.transforms.OutputTransform kwargs; refitted on all outputs at every fit.
    X_test, y_test : test set for the target RMSE (model units), or None.
    verbose   : print one line per decision (level, spent, points per level, fit and acquisition seconds).
    Returns {'spent', 'regret_in', 'regret_gl', 'rmse', 'levels', 'n_fallback', 'time'}.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}; got {kind!r}.")
    torch = _torch()
    from botorch.models import SingleTaskGP, SingleTaskMultiFidelityGP
    from botorch.models.transforms import Standardize
    from botorch.acquisition import (qLogNoisyExpectedImprovement, PosteriorMean,
                                     FixedFeatureAcquisitionFunction)
    from botorch.optim import optimize_acqf
    from bo.transforms import OutputTransform

    dt = torch.double
    costs = np.asarray(costs, dtype=float)
    L = len(costs)
    T = L - 1
    if kind == 'logei' and L != 1:
        raise ValueError("kind='logei' takes the target level only (one oracle, cost and design).")
    s_lev = costs / costs[T]                                  # fidelity input of each level
    X = [list(np.atleast_2d(np.asarray(x, dtype=float)).reshape(-1, d)) for x in X_init]
    Y = [list(np.ravel(np.asarray(y, dtype=float))) for y in y_init]
    spent = float(sum(costs[l] * len(X[l]) for l in range(L)))
    rng = np.random.default_rng([seed, 5])
    unit = torch.tensor([[0.0] * d, [1.0] * d], dtype=dt)
    hist, t0 = [], time.perf_counter()

    def at_target(Xn):                                        # (n, d) -> model inputs at the target
        Xt = torch.as_tensor(np.atleast_2d(Xn), dtype=dt)
        return Xt if kind == 'logei' else torch.cat([Xt, torch.ones(len(Xt), 1, dtype=dt)], dim=1)

    while True:
        affordable = [l for l in range(L) if costs[l] <= budget - spent + 1e-9]
        rec = {'spent': spent}
        t_fit = time.perf_counter()
        torch.manual_seed(int(rng.integers(2 ** 31)))
        model = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                tf = OutputTransform(**transform).fit(Y) if transform else None
                tr = (lambda v: tf.transform(np.asarray(v, float))) if tf else (lambda v: np.asarray(v, float))
                if kind == 'logei':
                    train_X = torch.as_tensor(np.array(X[0]), dtype=dt)
                else:
                    train_X = torch.cat([torch.as_tensor(np.column_stack([np.array(X[l]), np.full(len(X[l]), s_lev[l])]),
                                                         dtype=dt) for l in range(L) if X[l]])
                train_Y = torch.as_tensor(-np.concatenate([tr(Y[l]) for l in range(L) if Y[l]]), dtype=dt)[:, None]
                if kind == 'logei':
                    model = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=1))
                else:
                    model = SingleTaskMultiFidelityGP(train_X, train_Y, iteration_fidelity=d,
                                                      outcome_transform=Standardize(m=1))
                _fit(model)
                model.eval()

                # recommendations: best target posterior mean (maximizing -transform(y))
                X_T = np.array(X[T])
                with torch.no_grad():
                    m_T = model.posterior(at_target(X_T)).mean.ravel().numpy()
                i = int(np.argmax(m_T))
                x_in, v_in = X_T[i], float(m_T[i])
                rec['regret_in'] = float(f_true(x_in[None])[0] - f_star)
                pm = PosteriorMean(model)
                if kind != 'logei':
                    pm = FixedFeatureAcquisitionFunction(pm, d=d + 1, columns=[d], values=[1.0])
                if record_global:
                    x_gl = x_in
                    xg, vg = optimize_acqf(pm, bounds=unit, q=1, options=LBFGS, **REC_OPT)
                    if float(vg) > v_in:
                        x_gl = xg.detach().numpy().ravel()
                    rec['regret_gl'] = float(f_true(x_gl[None])[0] - f_star)
                if X_test is not None:
                    with torch.no_grad():
                        mu = -model.posterior(at_target(X_test)).mean.ravel().numpy()
                    rec['rmse'] = float(np.sqrt(np.mean((mu - tr(y_test)) ** 2)))
        except Exception as e:                                # noqa: BLE001 (any fit failure)
            rec['fallback'] = f"fit: {type(e).__name__}: {e}"
            model = None

        if not affordable:                                    # final record: no decision
            hist.append(rec)
            break

        t_acq = time.perf_counter()
        x, level = None, None
        if model is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if kind == 'logei':
                        acq = qLogNoisyExpectedImprovement(model, X_baseline=train_X, prune_baseline=True)
                        cand, _ = optimize_acqf(acq, bounds=unit, q=1, options=LBFGS, **EI_OPT)
                        x, level = cand.detach().numpy().ravel(), 0
                    else:                                     # 'mf_logei'
                        with torch.no_grad():
                            pT = model.posterior(at_target(X_T))
                            mT, sT = pT.mean.ravel(), pT.variance.clamp_min(0.0).sqrt().ravel()
                        best = float(mT[int(torch.argmax(mT - KAPPA * sT))])
                        noise_var = float(model.likelihood.noise.mean()) * float(model.outcome_transform.stdvs.squeeze()) ** 2
                        cands = []
                        for l in affordable:
                            c_l, v_l = optimize_acqf(_augmented_log_ei(model, best, float(s_lev[l]), noise_var),
                                                     bounds=unit, q=1, options=LBFGS, **EI_OPT)
                            cands.append((float(v_l) - np.log(costs[l]), -l, c_l))
                        _, neg_l, c_l = max(cands, key=lambda t: (t[0], t[1]))
                        x, level = c_l.detach().numpy().ravel(), -neg_l
                    if level not in affordable or not np.all(np.isfinite(x)):
                        raise RuntimeError(f"invalid candidate (level {level}, x {x})")
            except Exception as e:                            # noqa: BLE001 (any acquisition failure)
                rec['fallback'] = f"acquisition: {type(e).__name__}: {e}"
                x = None
        if x is None:
            x, level = rng.random(d), min(affordable, key=lambda l: costs[l])
        x = np.clip(x, 0.0, 1.0)
        X[level].append(x)
        Y[level].append(float(np.ravel(oracles[level](x[None]))[0]))
        spent += float(costs[level])
        rec['level'] = level
        hist.append(rec)
        if verbose:
            t_end = time.perf_counter()
            print(f"  [{kind}] decision {len(hist):3d}: level {level}, spent {spent:.3f}/{budget}, "
                  f"N {[len(x_) for x_ in X]}, fit+rec {t_acq - t_fit:.1f} s, acq {t_end - t_acq:.1f} s"
                  + (" (fallback)" if 'fallback' in rec else ""), flush=True)

    return {
        'spent': np.array([h['spent'] for h in hist]),
        'regret_in': np.array([h.get('regret_in', np.nan) for h in hist]),
        'regret_gl': np.array([h.get('regret_gl', np.nan) for h in hist]),
        'rmse': np.array([h.get('rmse', np.nan) for h in hist]),
        'levels': np.array([h['level'] for h in hist[:-1]], dtype=int),
        'n_fallback': int(sum('fallback' in h for h in hist)),
        'time': time.perf_counter() - t0,
    }
