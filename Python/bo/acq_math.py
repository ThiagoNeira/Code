# acq_math.py
"""
Closed-form pieces of the BO acquisition functions, on plain arrays (no model). Minimization
throughout: the improvement over an incumbent y* is (y* - Y)^+.

Expected improvement (EI) of a Student-t Y = mu + s T_nu (s the scale, variance s^2 nu / (nu - 2)),
with z = (y* - mu) / s:
    EI = s h_nu(z),   h_nu(z) = z T_nu(z) + (nu + z^2) / (nu - 1) t_nu(z),
    dEI/dmu = -T_nu(z),   dEI/ds = (nu + z^2) / (nu - 1) t_nu(z).
Log EI (the idea of Ament et al. 2023, "Unexpected improvements to expected improvement"):
log EI = log s + log h_nu(z), with log h_nu evaluated stably (`log_h_t`). The tails are polynomial,
so the only cancellation costs about log10(nu) digits and nothing underflows; the log keeps a useful
gradient where EI itself is negligible.

Mixtures: the MF-RFF predictive of f_T(x) is an equal-weight mixture over S trajectories, so
    EI = mean_s EI_s,   log EI = logsumexp_s(log EI_s) - log S.
"""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as _student_t

SD_FLOOR = 1e-150                                       # floor on predictive sd (sd^2 stays > 0)


# =====================================================================
# EI for one component
# =====================================================================
def ei_student_t(mu, scale, nu, y_star):
    """Student-t EI (location mu, scale s, nu > 1 dof) and its partials (dEI/dmu, dEI/dscale)."""
    z = (y_star - mu) / scale
    cdf = _student_t.cdf(z, nu)
    dens = (nu + z ** 2) / (nu - 1.0) * _student_t.pdf(z, nu)
    return scale * (z * cdf + dens), -cdf, dens


def log_h_t(z, nu):
    """
    log h_nu(z), h_nu(z) = z T_nu(z) + (nu + z^2)/(nu - 1) t_nu(z), the Student-t EI at unit scale.
    For z < 0 it is evaluated as log t_nu(z) + log((nu + z^2)/(nu - 1) - |z| T_nu(z)/t_nu(z)): the
    tails are polynomial, so the bracket loses only about log10(nu) digits however negative z is,
    and nothing underflows.
    """
    z = np.asarray(z, dtype=float)
    lpdf = _student_t.logpdf(z, nu)
    lcdf = _student_t.logcdf(z, nu)
    fac = (nu + z ** 2) / (nu - 1.0)
    pos = z >= 0
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(pos,
                        np.log(np.where(pos, z, 0.0) * np.exp(lcdf) + fac * np.exp(lpdf)),
                        lpdf + np.log(fac - np.abs(z) * np.exp(lcdf - lpdf)))


def log_ei_student_t(mu, scale, nu, y_star):
    """log of the Student-t EI and its partials (dlogEI/dmu, dlogEI/dscale)."""
    z = (y_star - mu) / scale
    lh = log_h_t(z, nu)
    g = np.exp(_student_t.logcdf(z, nu) - lh)            # dlog h_nu / dz = T_nu / h_nu
    return np.log(scale) + lh, -g / scale, (1.0 - z * g) / scale


# =====================================================================
# EI of an equal-weight mixture: mu, sd of shape (n, S)
# =====================================================================
def mixture_ei(mu, sd, y_star, nu):
    """
    EI of an equal-weight mixture of S Student-t components with nu > 2 dof, each with mean mu[:, s]
    and standard deviation sd[:, s] (scale sd sqrt((nu - 2) / nu), so its variance is sd^2).
    y_star: scalar or broadcastable to (n, S).
    Returns (EI (n,), dEI/dmu (n, S), dEI/dsd (n, S)).
    """
    S = mu.shape[1]
    k = np.sqrt((nu - 2.0) / nu)
    e, d_mu, d_scale = ei_student_t(mu, sd * k, nu, y_star)
    d_sd = d_scale * k
    return e.mean(axis=1), d_mu / S, d_sd / S


def mixture_log_ei(mu, sd, y_star, nu):
    """
    log EI of an equal-weight mixture (components as in mixture_ei): logsumexp_s(log EI_s) - log S,
    with partials w_s dlogEI_s/dmu and w_s dlogEI_s/dsd, w = softmax_s(log EI_s).
    Returns (log EI (n,), (n, S), (n, S)).
    """
    S = mu.shape[1]
    k = np.sqrt((nu - 2.0) / nu)
    lv, d_mu, d_scale = log_ei_student_t(mu, sd * k, nu, y_star)
    d_sd = d_scale * k
    lse = logsumexp(lv, axis=1)
    with np.errstate(invalid='ignore'):
        w = np.exp(lv - lse[:, None])
    w = np.nan_to_num(w, nan=0.0)                       # all components at log 0
    return lse - np.log(S), w * d_mu, w * d_sd
