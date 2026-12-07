# bo_settings.py
"""
MF-RFF settings of the BO arms (bo/CLAUDE.md): generic bandwidth boxes, nugget box (-8, 0),
m_min = 300, the Gamma(3, 6) length-scale prior with MAP tuning, S = 500. Set after the LCBench
surrogate test (stage P2); lcbench_surrogate.py keeps the settings P2 ran with frozen, so P2 stays
reproducible.
"""

BAYES_BO = dict(n_restarts=5, n_samples=500, tune_nugget=True, nugget_bounds=(-8, 0),
                eta_bounds=None, eta_bounds_f=None, m_min=300, bandwidth_prior='gamma')
