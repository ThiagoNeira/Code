# space.py
"""
Search space for BO over quantitative hyperparameters. The model and the optimizer work on the unit
cube [0, 1]^d (the bandwidth boxes assume it); a SearchSpace maps unit coordinates u to values and
back, one parameter per coordinate:

  Param(name, low, high)                         float, linear:  v = low + u (high - low)
  Param(name, low, high, log=True)               float, log:     log v linear in u (e.g. learning rate)
  Param(name, low, high, integer=True)           integer, linear (e.g. number of layers)
  Param(name, low, high, log=True, integer=True) integer, log    (e.g. hidden size)
  Param(name, low, high, base=2)                 powers of 2 only, log scale (e.g. batch size);
                                                 low and high must be powers of the base

Integers and powers are handled by relaxation: the optimizer works on the continuous cube and the
result is snapped to the grid (`snap`), then its grid neighbours (`neighbors`) are rescored.
"""
import numpy as np
from scipy.stats import qmc

from al.active_learning import candidate_set


def int_seed(rng):
    """
    An integer seed drawn from rng (None, an int or a Generator). Pass this, not the Generator, to
    scipy.stats.qmc engines: given a Generator, SciPy (1.15) spawns a child from its SeedSequence
    instead of drawing from its state, so the scrambling would depend on spawn bookkeeping that
    Generator.bit_generator.state does not hold, and a saved and restored state would not reproduce
    the same points.
    """
    return int(np.random.default_rng(rng).integers(2 ** 63 - 1))


class Param:
    def __init__(self, name, low, high, log=False, integer=False, base=None):
        low, high = float(low), float(high)
        if not low < high:
            raise ValueError(f"Param {name!r}: need low < high; got {low}, {high}.")
        if base is not None:
            base = float(base)
            if base <= 1:
                raise ValueError(f"Param {name!r}: base must be > 1.")
            k_lo, k_hi = np.log(low) / np.log(base), np.log(high) / np.log(base)
            if low <= 0 or not (np.isclose(k_lo, round(k_lo)) and np.isclose(k_hi, round(k_hi))):
                raise ValueError(f"Param {name!r}: low and high must be powers of {base:g}.")
            log, integer = True, False
            self.k_lo, self.k_hi = int(round(k_lo)), int(round(k_hi))
        if log and low <= 0:
            raise ValueError(f"Param {name!r}: a log-scaled parameter needs low > 0.")
        if integer and not (float(low).is_integer() and float(high).is_integer()):
            raise ValueError(f"Param {name!r}: an integer parameter needs integer bounds.")
        self.name, self.low, self.high = name, low, high
        self.log, self.integer, self.base = bool(log), bool(integer), base

    @property
    def discrete(self):
        return self.integer or self.base is not None

    @property
    def int_valued(self):
        """Every grid value is an integer: integer parameters, and powers of an integer base from
        base^0 up (e.g. batch sizes 16..512). Powers below 1, such as 1e-4..1e-1, are floats."""
        if self.integer:
            return True
        return self.base is not None and float(self.base).is_integer() and self.k_lo >= 0

    def _t(self, v):
        """Value -> the coordinate that is linear in u (log v on log scales)."""
        return np.log(v) if self.log else v

    def to_unit(self, v):
        v = np.asarray(v, dtype=float)
        lo, hi = self._t(self.low), self._t(self.high)
        return (self._t(v) - lo) / (hi - lo)

    def from_unit(self, u, snap=True):
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        if self.base is not None:
            k = self.k_lo + u * (self.k_hi - self.k_lo)
            return self.base ** (np.round(k) if snap else k)
        lo, hi = self._t(self.low), self._t(self.high)
        t = lo + u * (hi - lo)
        v = np.exp(t) if self.log else t
        if self.integer and snap:
            v = np.clip(np.round(v), self.low, self.high)
        return v

    def grid_neighbors(self, u):
        """The (one or two) grid values bracketing the continuous value at u, as unit coordinates."""
        if self.base is not None:
            k = self.k_lo + np.clip(u, 0, 1) * (self.k_hi - self.k_lo)
            vals = {self.base ** np.floor(k), self.base ** np.ceil(k)}
        else:
            v = self.from_unit(u, snap=False)
            vals = {np.clip(np.floor(v), self.low, self.high), np.clip(np.ceil(v), self.low, self.high)}
        return sorted(float(self.to_unit(v)) for v in vals)


class SearchSpace:
    def __init__(self, params):
        self.params = list(params)
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError(f"Parameter names must be unique; got {names}.")
        self.names = names
        self.d = len(self.params)
        self.bounds = [(0.0, 1.0)] * self.d
        self.discrete = np.array([p.discrete for p in self.params])

    @classmethod
    def unit_cube(cls, d):
        """d linear float parameters on [0, 1]."""
        return cls([Param(f"x{j + 1}", 0.0, 1.0) for j in range(d)])

    def to_unit(self, configs):
        """Configurations (a dict, a list of dicts, or an (n, d) array of values) -> (n, d) unit coordinates."""
        if isinstance(configs, dict):
            configs = [configs]
        if len(configs) and isinstance(configs[0], dict):
            V = np.array([[c[name] for name in self.names] for c in configs], dtype=float)
        else:
            V = np.atleast_2d(np.asarray(configs, dtype=float))
        return np.column_stack([p.to_unit(V[:, j]) for j, p in enumerate(self.params)])

    def from_unit(self, U, snap=True):
        """(n, d) unit coordinates -> (n, d) values (snapped to the integer / power grids)."""
        U = np.atleast_2d(np.asarray(U, dtype=float))
        return np.column_stack([p.from_unit(U[:, j], snap=snap) for j, p in enumerate(self.params)])

    def configs(self, U):
        """(n, d) unit coordinates -> list of dicts: int values for the integer-valued parameters
        (Param.int_valued), floats otherwise (a power grid such as 1e-4..1e-1 stays float)."""
        V = self.from_unit(U)
        return [{p.name: (int(round(v[j])) if p.int_valued else float(v[j])) for j, p in enumerate(self.params)}
                for v in V]

    def snap(self, U):
        """Unit coordinates of the nearest grid points (continuous coordinates are only clipped)."""
        U = np.clip(np.atleast_2d(np.asarray(U, dtype=float)), 0.0, 1.0)
        if not self.discrete.any():
            return U
        return self.to_unit(self.from_unit(U))

    def neighbors(self, u, max_combos=64):
        """
        Grid points around a continuous point u (d,): every floor/ceil combination of the discrete
        coordinates (continuous ones kept), or, above max_combos combinations, the snapped point and
        its one-coordinate flips. Returns unique (k, d) unit coordinates, the snapped point first.
        """
        u = np.clip(np.asarray(u, dtype=float).ravel(), 0.0, 1.0)
        base = self.snap(u[None])[0]
        idx = np.flatnonzero(self.discrete)
        opts = [self.params[j].grid_neighbors(u[j]) for j in idx]
        n_combos = int(np.prod([len(o) for o in opts])) if len(opts) else 1
        rows = [base]
        if n_combos <= max_combos:
            grids = np.meshgrid(*opts, indexing='ij') if len(opts) else []
            for combo in zip(*(g.ravel() for g in grids)):
                r = base.copy()
                r[idx] = combo
                rows.append(r)
        else:
            for j, o in zip(idx, opts):
                for val in o:
                    r = base.copy()
                    r[j] = val
                    rows.append(r)
        R = np.unique(np.round(np.array(rows), 15), axis=0)
        not_base = np.array([not np.allclose(r, base) for r in R])
        return R[np.argsort(not_base, kind='stable')]

    def sobol(self, n, rng=None):
        """n scrambled Sobol points (n a power of 2), snapped to the grids."""
        return self.snap(candidate_set(self.d, n, seed=int_seed(rng)))

    def lhs(self, n, rng=None):
        """n Latin hypercube points, snapped to the grids (initial designs)."""
        return self.snap(qmc.LatinHypercube(d=self.d, seed=int_seed(rng)).random(n))
