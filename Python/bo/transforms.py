# transforms.py
"""
Output transform for BO: what the model sees in place of the raw objective (validation loss).
One monotone increasing map, fitted on the outputs pooled over every level, so the argmin is
preserved and the relation between levels stays meaningful for the linear link. Regret and the
history stay in raw units; the transform is for modelling only.

kinds:
  'none'        y
  'log'         log y                              (y > 0; the default for losses)
  'log_shift'   log(y - c), c = min y - shift_frac (median y - min y): spreads out the values near
                the optimum; c is refitted with the data
  'yeo_johnson' Yeo-Johnson power transform of the standardized y, lambda by maximum likelihood
                (as in HEBO)

Diverged runs (NaN, inf, or above the cap) are replaced by the cap before transforming and flagged.
The cap is the task's natural worst value in raw units, e.g. the loss of an untrained model:
ln(vocabulary size) for a language model, ln(number of classes) for a classifier. Without a cap,
the worst finite value plus 10% of the observed range is used.
"""
import numpy as np
from scipy.stats import yeojohnson, yeojohnson_normmax

KINDS = ('none', 'log', 'log_shift', 'yeo_johnson')


def _yj_inverse(t, lam):
    """Inverse of the Yeo-Johnson transform with parameter lam."""
    t = np.asarray(t, dtype=float)
    x = np.empty_like(t)
    pos = t >= 0
    if abs(lam) > 1e-12:
        x[pos] = np.power(t[pos] * lam + 1.0, 1.0 / lam) - 1.0
    else:
        x[pos] = np.expm1(t[pos])
    if abs(lam - 2.0) > 1e-12:
        x[~pos] = 1.0 - np.power(1.0 - (2.0 - lam) * t[~pos], 1.0 / (2.0 - lam))
    else:
        x[~pos] = -np.expm1(-t[~pos])
    return x


class OutputTransform:
    """
    fit(y) on raw outputs (one array, or a list of per-level arrays, pooled), then transform(y)
    and inverse(t). Diverged values are capped (see the module docstring).
    """

    def __init__(self, kind='log', cap=None, shift_frac=0.1):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}; got {kind!r}.")
        self.kind = kind
        self.cap = None if cap is None else float(cap)
        self.shift_frac = float(shift_frac)
        self.fitted = False

    @staticmethod
    def _pool(y):
        if isinstance(y, (list, tuple)):
            return np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in y])
        return np.ravel(np.asarray(y, dtype=float))

    def capped(self, y):
        """(y with diverged values replaced by the cap, mask of diverged values)."""
        y = np.asarray(y, dtype=float)
        bad = ~np.isfinite(y)
        if self.cap_ is None:
            if bad.any():
                raise ValueError("Non-finite outputs, but the transform was fitted without a cap: "
                                 "refit it on outputs that include them, or pass cap=.")
            return y.copy(), bad
        with np.errstate(invalid='ignore'):
            bad |= y > self.cap_
        return np.where(bad, self.cap_, y), bad

    def fit(self, y):
        pooled = self._pool(y)
        finite = pooled[np.isfinite(pooled)]
        if finite.size == 0:
            raise ValueError("No finite outputs to fit the transform on.")
        if self.cap is not None:
            self.cap_ = self.cap
        elif finite.size < pooled.size:
            span = finite.max() - finite.min()
            self.cap_ = float(finite.max() + 0.1 * (span if span > 0 else max(abs(finite.max()), 1.0)))
        else:
            self.cap_ = None
        yc, _ = self.capped(pooled)
        if self.kind == 'log' and np.any(yc <= 0):
            raise ValueError("kind='log' needs positive outputs; use 'log_shift', 'yeo_johnson' or 'none'.")
        if self.kind == 'log_shift':
            lo, med = yc.min(), np.median(yc)
            gap = med - lo if med > lo else max(abs(lo), 1.0)
            self.shift_ = float(lo - self.shift_frac * gap)
        if self.kind == 'yeo_johnson':
            self.loc_ = float(yc.mean())
            self.scale_ = float(yc.std()) if yc.std() > 0 else 1.0
            self.lam_ = float(yeojohnson_normmax((yc - self.loc_) / self.scale_))
        self.fitted = True
        return self

    def transform(self, y):
        """Transformed outputs, same shape as y (diverged values capped first)."""
        if not self.fitted:
            raise RuntimeError("Call fit before transform.")
        y, _ = self.capped(y)
        if self.kind == 'none':
            return y.copy()
        if self.kind == 'log':
            return np.log(y)
        if self.kind == 'log_shift':
            if np.any(y <= self.shift_):
                raise ValueError("Outputs below the log_shift offset: refit the transform on them first.")
            return np.log(y - self.shift_)
        return yeojohnson((y - self.loc_) / self.scale_, lmbda=self.lam_)

    def inverse(self, t):
        """Raw units from transformed values (diverged values come back as the cap)."""
        if not self.fitted:
            raise RuntimeError("Call fit before inverse.")
        t = np.asarray(t, dtype=float)
        if self.kind == 'none':
            return t.copy()
        if self.kind == 'log':
            return np.exp(t)
        if self.kind == 'log_shift':
            return np.exp(t) + self.shift_
        return _yj_inverse(t, self.lam_) * self.scale_ + self.loc_
