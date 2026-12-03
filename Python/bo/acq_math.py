# acq_math.py
"""
Closed-form pieces of the BO acquisition functions, on plain arrays (no model). Minimization
throughout: the improvement over an incumbent y* is (y* - Y)^+.

Expected improvement (EI) of Y ~ N(mu, sd^2), with z = (y* - mu) / sd and h(z) = phi(z) + z Phi(z):
    EI = sd h(z),   dEI/dmu = -Phi(z),   dEI/dsd = phi(z).
Student-t Y = mu + s T_nu (s the scale, variance s^2 nu / (nu - 2)), with z = (y* - mu) / s:
    EI = s [z T_nu(z) + (nu + z^2) / (nu - 1) t_nu(z)],   dEI/dmu = -T_nu(z),
    dEI/ds = (nu + z^2) / (nu - 1) t_nu(z).
Log EI (Ament et al. 2023, "Unexpected improvements to expected improvement"): log EI = log sd + log h(z),
with log h evaluated stably for very negative z (`log_h`), so it stays finite and has a useful
gradient where EI itself underflows to 0 (z below about -38). The gradient piece Phi/h is computed
as a ratio (`dlog_h`), not as a difference of huge logs, so it stays accurate however negative z is.

Log Student-t EI: log s + log h_nu(z) (`log_h_t`). The tails are polynomial, so the only
cancellation costs about log10(nu) digits and nothing underflows.

Mixtures: the MF-RFF predictive of f_T(x) is an equal-weight mixture over S trajectories, so
    EI = mean_s EI_s,   log EI = logsumexp_s(log EI_s) - log S.
"""
import numpy as np
from scipy.special import erfcx, logsumexp, ndtr
from scipy.stats import t as _student_t

_C1 = 0.5 * np.log(2.0 * np.pi)
_SQRT_PI_2 = np.sqrt(np.pi / 2.0)
_SERIES_FROM = 100.0                                    # |z| from which the tail uses the series
SD_FLOOR = 1e-150                                       # floor on predictive sd (sd^2 stays > 0)


def _as_float_array(z):
    z = np.asarray(z, dtype=float)
    return z, z.ndim == 0


def norm_pdf(z):
    return np.exp(-0.5 * np.square(z) - _C1)


def log_norm_pdf(z):
    return -0.5 * np.square(z) - _C1


def h(z):
    """h(z) = phi(z) + z Phi(z) = E[(z - U)^+], U ~ N(0, 1). Underflows to 0 for z below about -38."""
    return np.maximum(norm_pdf(z) + z * ndtr(z), 0.0)


def _tail_ratios(x):
    """
    For x = |z| >= 1 (z <= -1): the Mills ratio M = Phi(z)/phi(z) and R = h(z)/phi(z) = 1 - x M,
    both computed without forming phi(z) (which underflows):
      x < 100 : M = sqrt(pi/2) erfcx(x/sqrt 2)  and  R = 1 - x M   (relative error ~ eps x^2)
      x >= 100: the asymptotic series
                M = (1/x)(1 - 1/x^2 + 3/x^4 - 15/x^6 + 105/x^8 - 945/x^10),
                R = (1/x^2)(1 - 3/x^2 + 15/x^4 - 105/x^6 + 945/x^8 - 10395/x^10),
                truncation error below 1e-19 (relative).
    """
    M = np.empty_like(x)
    R = np.empty_like(x)
    near = x < _SERIES_FROM
    xn = x[near]
    M[near] = _SQRT_PI_2 * erfcx(xn / np.sqrt(2.0))
    R[near] = 1.0 - xn * M[near]
    u = 1.0 / np.square(x[~near])
    M[~near] = np.sqrt(u) * (1 - u * (1 - u * (3 - u * (15 - u * (105 - 945 * u)))))
    R[~near] = u * (1 - u * (3 - u * (15 - u * (105 - u * (945 - 10395 * u)))))
    return M, R


def log_h(z):
    """
    log h(z), stable for all z. As in Ament et al. (2023, eq. 9) for z > -1 (direct) and in the
    erfcx form below it, log h = log phi(z) + log(h/phi), except that h/phi switches to its exact
    asymptotic series at z = -100 instead of z = -1/sqrt(eps): the erfcx form loses about
    eps z^2 relative accuracy, which would spoil the gradient far out (see `_tail_ratios`).
    """
    z, scalar = _as_float_array(z)
    z = np.atleast_1d(z)
    out = np.empty_like(z)
    a = z > -1.0
    out[a] = np.log(norm_pdf(z[a]) + z[a] * ndtr(z[a]))
    with np.errstate(over='ignore', divide='ignore'):
        _, R = _tail_ratios(-z[~a])
        out[~a] = log_norm_pdf(z[~a]) + np.log(R)
    return out[0] if scalar else out


def dlog_h(z):
    """d log h / dz = Phi(z) / h(z) (= M / R in the tail), finite and accurate for all z."""
    z, scalar = _as_float_array(z)
    z = np.atleast_1d(z)
    out = np.empty_like(z)
    a = z > -1.0
    out[a] = ndtr(z[a]) / (norm_pdf(z[a]) + z[a] * ndtr(z[a]))
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        M, R = _tail_ratios(-z[~a])
        out[~a] = M / R
    return out[0] if scalar else out


# =====================================================================
# EI for one component
# =====================================================================
def ei_gauss(mu, sd, y_star):
    """Gaussian EI and its partials (dEI/dmu, dEI/dsd); arrays broadcast."""
    z = (y_star - mu) / sd
    return sd * h(z), -ndtr(z), norm_pdf(z)


def log_ei_gauss(mu, sd, y_star):
    """log of the Gaussian EI and its partials (dlogEI/dmu, dlogEI/dsd)."""
    z = (y_star - mu) / sd
    g = dlog_h(z)
    return np.log(sd) + log_h(z), -g / sd, (1.0 - z * g) / sd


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
def mixture_ei(mu, sd, y_star, nu=None):
    """
    EI of an equal-weight mixture of S components, each with mean mu[:, s] and standard deviation
    sd[:, s]: Gaussian (nu=None) or Student-t with nu > 2 dof (scale sd sqrt((nu - 2) / nu), so its
    variance is sd^2). y_star: scalar or broadcastable to (n, S).
    Returns (EI (n,), dEI/dmu (n, S), dEI/dsd (n, S)).
    """
    S = mu.shape[1]
    if nu is None:
        e, d_mu, d_sd = ei_gauss(mu, sd, y_star)
    else:
        k = np.sqrt((nu - 2.0) / nu)
        e, d_mu, d_scale = ei_student_t(mu, sd * k, nu, y_star)
        d_sd = d_scale * k
    return e.mean(axis=1), d_mu / S, d_sd / S


def mixture_log_ei(mu, sd, y_star, nu=None):
    """
    log EI of an equal-weight mixture (components as in mixture_ei): logsumexp_s(log EI_s) - log S,
    with partials w_s dlogEI_s/dmu and w_s dlogEI_s/dsd, w = softmax_s(log EI_s).
    Returns (log EI (n,), (n, S), (n, S)).
    """
    S = mu.shape[1]
    if nu is None:
        lv, d_mu, d_sd = log_ei_gauss(mu, sd, y_star)
    else:
        k = np.sqrt((nu - 2.0) / nu)
        lv, d_mu, d_scale = log_ei_student_t(mu, sd * k, nu, y_star)
        d_sd = d_scale * k
    lse = logsumexp(lv, axis=1)
    with np.errstate(invalid='ignore'):
        w = np.exp(lv - lse[:, None])
    w = np.nan_to_num(w, nan=0.0)                       # all components at log 0
    return lse - np.log(S), w * d_mu, w * d_sd

