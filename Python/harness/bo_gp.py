# bo_gp.py
"""
BoTorch helpers for the GP arms of the replay harness (harness/replay.py, run_gp).

  _torch : imports torch, limited to one thread (jobs run in parallel processes).
  _fit   : fits a GP's hyperparameters by maximizing the exact marginal likelihood.

torch is imported inside the functions, so importing this module does not load it.
"""


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def _fit(model):
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model
