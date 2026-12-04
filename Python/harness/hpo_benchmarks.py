# hpo_benchmarks.py
"""
Hyperparameter-optimization benchmarks as BO oracles on the unit cube (phase 5).

PD1 (Wang et al. 2024, "Pre-trained Gaussian processes for Bayesian optimization"; packaged with
XGBoost surrogates by mf-prior-bench, `pip install "mf-prior-bench[pd1]"`): validation error rate
of real training runs as a function of 4 optimizer hyperparameters and the number of epochs.

    lr_decay_factor     final / initial learning rate  linear
    lr_initial          initial learning rate          log scale
    lr_power            exponent of the decay schedule linear
    one_minus_momentum  1 - momentum (Nesterov)        log scale

The bounds are those of mf-prior-bench's ConfigSpace for each task, read from the package; the
scales too, except momentum (see pd1_space). Each fidelity level is one epoch count; a level-l evaluation is a separate training run
(single mode), so its cost is proportional to the epochs.

The surrogates are deterministic (noise is added by the harness) and, being tree ensembles,
piecewise constant in the hyperparameters.

Data: the surrogates are looked up in $MFPBENCH_DATA/pd1/surrogates (default ~/mfpbench_data),
downloaded with
    python -m mfpbench download --benchmark pd1 --data-dir <that folder>
(about 700 MB). Keep the folder outside the repository and OneDrive.
"""
import os
import numpy as np

from bo.space import Param, SearchSpace

PD1_TASKS = {
    # short name: (mf-prior-bench class, family)
    'lm1b': ('PD1lm1b_transformer_2048', 'Transformer language model, LM1B'),
    'wmt': ('PD1translatewmt_xformer_64', 'Transformer translation, WMT15 de-en'),
    'uniref50': ('PD1uniref50_transformer_128', 'Transformer protein model, UniRef50'),
    'cifar100': ('PD1cifar100_wideresnet_2048', 'Wide ResNet, CIFAR-100'),
    'imagenet': ('PD1imagenet_resnet_512', 'ResNet-50, ImageNet'),
}
PD1_METRIC = 'valid_error_rate'


_MODELS = {}          # surrogate path -> (XGBRegressor, feature names), shared by the oracles of a process


def _load_surrogate(path):
    """Loads an XGBoost surrogate once per process (the JSON files take tens of seconds each)."""
    if path not in _MODELS:
        import warnings
        from xgboost import XGBRegressor
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"PD1 surrogate not found: {path}\nDownload it with "
                f"`python -m mfpbench download --benchmark pd1 --data-dir {data_root()}` "
                f"or set MFPBENCH_DATA.")
        m = XGBRegressor()
        with warnings.catch_warnings():          # saved by an older XGBoost: harmless format warning
            warnings.simplefilter('ignore')
            m.load_model(path)
        m.set_params(n_jobs=1)
        _MODELS[path] = (m, list(m.get_booster().feature_names))
    return _MODELS[path]


def data_root():
    return os.environ.get('MFPBENCH_DATA', os.path.join(os.path.expanduser('~'), 'mfpbench_data'))


def _pd1_class(task):
    import mfpbench.pd1.benchmarks as b
    return getattr(b, PD1_TASKS[task][0])


def pd1_space(task):
    """
    SearchSpace of a PD1 task: mf-prior-bench's hyperparameters, order and bounds, with one change
    of coordinates. Momentum is searched as one_minus_momentum = 1 - opt_momentum on a log scale
    (the oracle converts back), as PD1's data were sampled. mf-prior-bench puts opt_momentum itself
    on a log scale over [6e-5, 0.999], which squeezes every momentum in [0.9, 0.999] into the top
    1% of the axis. The function and its optimum are unchanged; only the coordinates differ.
    """
    cs = _pd1_class(task)._create_space()
    params = []
    for hp in cs.values():
        if hp.name == 'opt_momentum':
            params.append(Param('one_minus_momentum', 1.0 - hp.upper, 1.0 - hp.lower, log=True))
        else:
            params.append(Param(hp.name, hp.lower, hp.upper, log=bool(hp.log)))
    return SearchSpace(params)


def _to_pd1_columns(names, V):
    """(names, values) of our space -> mf-prior-bench's columns (opt_momentum = 1 - one_minus_momentum)."""
    names, V = list(names), np.array(V, dtype=float, copy=True)
    if 'one_minus_momentum' in names:
        j = names.index('one_minus_momentum')
        V[:, j] = 1.0 - V[:, j]
        names[j] = 'opt_momentum'
    return names, V


def pd1_max_epoch(task):
    return int(_pd1_class(task).pd1_fidelity_range[1])


class PD1Oracle:
    """
    Noise-free validation error of a PD1 task at a fixed epoch count, on unit coordinates:
    oracle(U) with U of shape (n, 4) in [0, 1]^4 -> (n,) error rates in [0, 1].

    Picklable: it holds no model; the XGBoost surrogate is loaded lazily, once per process and
    task, and predicts on one thread.
    """

    def __init__(self, task, epoch, metric=PD1_METRIC):
        if task not in PD1_TASKS:
            raise ValueError(f"task must be one of {list(PD1_TASKS)}; got {task!r}.")
        cls = _pd1_class(task)
        lo, hi, _ = cls.pd1_fidelity_range
        if not lo <= epoch <= hi:
            raise ValueError(f"{task}: epoch must be in [{lo}, {hi}]; got {epoch}.")
        self.task, self.epoch, self.metric = task, int(epoch), metric
        self.pd1_name = cls.pd1_name
        self.space = pd1_space(task)
        self.__name__ = f"pd1_{task}_e{self.epoch}"

    @property
    def surrogate_path(self):
        return os.path.join(data_root(), 'pd1', 'surrogates', f"{self.pd1_name}-{self.metric}.json")

    def values(self, V):
        """Error rates at hyperparameter values V (n, 4), in this space's parameter order."""
        import pandas as pd
        model, features = _load_surrogate(self.surrogate_path)
        names, V = _to_pd1_columns(self.space.names, np.atleast_2d(np.asarray(V, dtype=float)))
        df = pd.DataFrame(V, columns=names)
        df['epoch'] = float(self.epoch)
        return np.clip(model.predict(df[features]), 0.0, 1.0).astype(float)

    def __call__(self, U):
        return self.values(self.space.from_unit(np.atleast_2d(U)))


def pd1_oracles(task, epochs):
    """One oracle per level, low -> high fidelity (epochs increasing)."""
    if list(epochs) != sorted(epochs):
        raise ValueError(f"epochs must increase with the level; got {epochs}.")
    return [PD1Oracle(task, e) for e in epochs]


def estimate_minimum(oracle, n_screen=2 ** 18, n_refine=64, seed=0):
    """
    Best value of a (piecewise-constant) oracle on [0, 1]^d: a scrambled Sobol screen, then
    Nelder-Mead from the best screen points. Returns (f_min, u_min).
    """
    from scipy.optimize import minimize
    from scipy.stats import qmc
    d = oracle.space.d
    U = qmc.Sobol(d, scramble=True, seed=seed).random(n_screen)
    y = np.concatenate([oracle(U[i:i + 65536]) for i in range(0, n_screen, 65536)])
    best_u, best_y = U[np.argmin(y)], float(np.min(y))
    f = lambda u: float(oracle(np.clip(u, 0, 1)[None])[0])
    for i in np.argsort(y)[:n_refine]:
        r = minimize(f, U[i], method='Nelder-Mead',
                     options=dict(initial_simplex=U[i] + 0.02 * np.vstack([np.zeros(d), np.eye(d)]),
                                  xatol=1e-4, fatol=1e-7, maxiter=400))
        if r.fun < best_y:
            best_y, best_u = float(r.fun), np.clip(r.x, 0, 1)
    return best_y, best_u
