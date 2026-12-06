# acquisition.py
"""
Acquisition functions for multi-fidelity Bayesian optimization (minimization) with MF_RFF_bayes.
Every function takes n query points X (n, d) and returns (value (n,), gradient (n, d)), with the
exact x-gradient from model.trajectory_moments_grad. The values are per evaluation: the level
choice divides them by the cost of the run (or subtracts log C_l on the log scale), as in AL.

Notation: T = L - 1 is the target level. Given trajectory s, the latent f_T(x) is Student-t with
nu = N_T + 2a dof, location mu_s(x) and variance c_s H_s(x), so the predictive of f_T(x) is an
equal-weight mixture over the S trajectories (one closed-form component when L = 1).

  ei_target  EI (or log EI) of f_T(x) over an incumbent y*: the mixture average of S closed-form
             EIs. Components are Student-t by default (the model's exact predictive; at small
             N_T the Gaussian approximation misses much of the tail), or Gaussian with
             sd_s = sqrt(c_s H_s).
  mf_ei      Augmented EI (Huang, Allen, Notz and Miller 2006) for an evaluation at level l:
                 EI_T(x) * alpha_1 * alpha_2,
                 alpha_1 = |Corr(f_T(x), f_l(x))|          (1 at l = T)
                 alpha_2 = 1 - sigma_l / sqrt(Var[f_l(x)] + sigma_l^2)
             from the coupled draws Z_l, Z_T at x and the mean noise variance of level l.
             Huang's cost factor c_T / c_l is the division by the cost in the level choice.

Helpers: incumbent (the Huang "effective best" among the evaluated target points), run_costs and
observed_levels (cost modes).
"""
import numpy as np

from bo.acq_math import SD_FLOOR, mixture_ei, mixture_log_ei

LOG_FLOOR = -1e6        # stands in for a non-finite log value (log 0), with zero gradient
COST_MODES = ('single', 'nested', 'prefix')


# =====================================================================
# Cost modes
# =====================================================================
def run_costs(costs, mode='single'):
    """
    Cost of an evaluation at each level:
      'single' : one independent run at level l, cost c_l (non-nested designs);
      'nested' : runs at levels 0..l, cost C_l = c_0 + ... + c_l (the AL convention);
      'prefix' : one run whose checkpoints give levels 0..l (e.g. epochs), cost c_l.
    """
    costs = np.asarray(costs, dtype=float)
    if mode == 'nested':
        return np.cumsum(costs)
    if mode in ('single', 'prefix'):
        return costs
    raise ValueError(f"mode must be one of {COST_MODES}; got {mode!r}.")


def observed_levels(level, mode='single'):
    """Levels observed by an evaluation at `level`."""
    if mode not in COST_MODES:
        raise ValueError(f"mode must be one of {COST_MODES}; got {mode!r}.")
    return [level] if mode == 'single' else list(range(level + 1))


# =====================================================================
# Helpers
# =====================================================================
def _target(model):
    return model.L - 1


def _floor_log(value, grad):
    """Replaces non-finite log values by LOG_FLOOR, with zero gradient there."""
    bad = ~np.isfinite(value)
    if bad.any():
        value = np.where(bad, LOG_FLOOR, value)
        grad = grad.copy()
        grad[bad] = 0.0
    return value, grad


def _centered(Z, dZ):
    """Draws and gradients centered over the S trajectories (axis 1)."""
    return Z - Z.mean(axis=1, keepdims=True), dZ - dZ.mean(axis=1, keepdims=True)


def _component_sd(mo):
    """Per-trajectory latent sd_s = sqrt(c_s H_s) (floored) and its gradient: (n, S'), (n, S', d)."""
    c = mo['c'][None, :]
    sd = np.sqrt(np.maximum(c * mo['H'], SD_FLOOR ** 2))
    dsd = c[..., None] * mo['dH'] / (2.0 * sd[..., None])
    return sd, dsd


def incumbent(model, X_T, kappa=1.0):
    """
    Huang et al.'s effective best: x** = argmin over the evaluated target points of
    mu_T(x) + kappa sd_T(x) (sd of the latent f_T), and y* = mu_T(x**). kappa = 0 gives the
    plug-in incumbent min mu_T. Noisy outputs make the best observed y an optimistic incumbent,
    so it is never used.
    Returns (y_star, x_star) in the model's output units.
    """
    X_T = np.asarray(X_T, dtype=float).reshape(-1, model.d)
    mean, var, _, _ = model.mean_var_grad(X_T, level=_target(model))
    i = int(np.argmin(mean + kappa * np.sqrt(np.maximum(var, 0.0))))
    return float(mean[i]), X_T[i].copy()


# =====================================================================
# EI and log EI of the target level
# =====================================================================
def ei_target(model, X, y_star, log=False, student_t=True, mo=None, grad=True):
    """
    EI(x) = E[(y* - f_T(x))^+] under the mixture predictive, or log EI (log=True).
    student_t=True (default): the exact Student-t components (nu = N_T + 2a dof, variance c_s H_s);
    False: Gaussian components with the same variance.
    mo: precomputed model.trajectory_moments_grad(X, level=T) (or model.trajectory_moments when
        grad=False), to share it with other criteria.
    grad: False returns (value, None), the same values without any gradient work.
    Returns (value (n,), gradient (n, d) or None).
    """
    if mo is None:
        moments = model.trajectory_moments_grad if grad else model.trajectory_moments
        mo = moments(X, level=_target(model))
    ys = y_star - mo['y_mean']
    nu = mo['nu'] if student_t else None
    if not grad:
        sd = np.sqrt(np.maximum(mo['c'][None, :] * mo['H'], SD_FLOOR ** 2))
        val = (mixture_log_ei if log else mixture_ei)(mo['mu'], sd, ys, nu=nu)[0]
        return (np.where(np.isfinite(val), val, LOG_FLOOR) if log else val), None
    sd, dsd = _component_sd(mo)
    if log:
        val, d_mu, d_sd = mixture_log_ei(mo['mu'], sd, ys, nu=nu)
    else:
        val, d_mu, d_sd = mixture_ei(mo['mu'], sd, ys, nu=nu)
    grad = np.einsum('ns,nsd->nd', d_mu, mo['dmu']) + np.einsum('ns,nsd->nd', d_sd, dsd)
    return _floor_log(val, grad) if log else (val, grad)


# =====================================================================
# Augmented (multi-fidelity) EI
# =====================================================================
def _log_aei_factors(model, mo, level, grad=True, alpha1_power=1.0):
    """
    log(alpha_1^p alpha_2) and its gradient (n,), (n, d) (None if not grad), from the draws in `mo`,
    with p = alpha1_power (1: Huang et al.'s augmented EI; 2: alpha_1^2, the share of the target's
    variance explained by the level, which weighs the correlation more against the cost ratio).
    """
    T = _target(model)
    Zl = mo['Z'][level]
    Bl = Zl - Zl.mean(axis=1, keepdims=True)
    S = Bl.shape[1]
    var_l = np.mean(Bl ** 2, axis=1)
    if grad:
        _, dBl = _centered(Zl, mo['dZ'][level])
        dvar_l = 2.0 * np.einsum('ns,nsd->nd', Bl, dBl) / S
    with np.errstate(divide='ignore', invalid='ignore'):
        sn2 = float(np.mean(model.sig2_draws[level]))
        tot = var_l + sn2
        alpha2 = 1.0 - np.sqrt(sn2 / tot)
        la = np.log(alpha2)
        if grad:
            dalpha2 = 0.5 * np.sqrt(sn2) * tot[:, None] ** -1.5 * dvar_l
            dla = dalpha2 / alpha2[:, None]
        if level != T:
            Zt = mo['Z'][T]
            Bt = Zt - Zt.mean(axis=1, keepdims=True)
            cov = np.mean(Bt * Bl, axis=1)
            var_t = np.mean(Bt ** 2, axis=1)
            p = float(alpha1_power)
            if p == 1.0:              # the original expression, so the default is bit for bit as before
                la = la + np.log(np.abs(cov)) - 0.5 * np.log(var_t) - 0.5 * np.log(var_l)
            else:
                la = la + p * (np.log(np.abs(cov)) - 0.5 * np.log(var_t) - 0.5 * np.log(var_l))
            if grad:
                _, dBt = _centered(Zt, mo['dZ'][T])
                dcov = (np.einsum('nsd,ns->nd', dBt, Bl) + np.einsum('ns,nsd->nd', Bt, dBl)) / S
                dvar_t = 2.0 * np.einsum('ns,nsd->nd', Bt, dBt) / S
                if p == 1.0:
                    dla = (dla + dcov / cov[:, None] - 0.5 * dvar_t / var_t[:, None]
                           - 0.5 * dvar_l / var_l[:, None])
                else:
                    dla = (dla + p * (dcov / cov[:, None] - 0.5 * dvar_t / var_t[:, None]
                                      - 0.5 * dvar_l / var_l[:, None]))
    return (la, dla) if grad else (la, None)


def mf_ei(model, X, level, y_star, log=True, student_t=True, mo=None, grad=True, alpha1_power=1.0):
    """
    Augmented EI of an evaluation at `level`: EI_T(x) alpha_1^p alpha_2, or its log (log=True, the
    default). Not divided by the cost. p = alpha1_power: 1 (default) is Huang et al.'s augmented EI,
    bit for bit as before; 2 uses alpha_1^2 (stage P rerun, bo/CLAUDE.md).
    mo     : precomputed model.trajectory_moments_grad(X, level=T) (or model.trajectory_moments when
             grad=False), shared across levels and criteria.
    grad   : False returns (value, None), the same values without any gradient work.
    Returns (value (n,), gradient (n, d) or None).
    """
    T = _target(model)
    if not 0 <= level <= T:
        raise ValueError(f"level must be in 0..{T}; got {level}.")
    if mo is None:
        mo = (model.trajectory_moments_grad if grad else model.trajectory_moments)(X, level=T)
    v, g = ei_target(model, X, y_star, log=log, student_t=student_t, mo=mo, grad=grad)
    la, dla = _log_aei_factors(model, mo, level, grad=grad, alpha1_power=alpha1_power)
    if not grad:
        if log:
            val = v + la
            return np.where(np.isfinite(val), val, LOG_FLOOR), None
        fac = np.exp(la)
        return v * np.where(np.isfinite(fac), fac, 0.0), None
    if log:
        return _floor_log(v + la, g + dla)
    fac = np.exp(la)
    fac = np.where(np.isfinite(fac), fac, 0.0)
    dla = np.where(np.isfinite(dla), dla, 0.0)
    return v * fac, (g + v[:, None] * dla) * fac[:, None]

