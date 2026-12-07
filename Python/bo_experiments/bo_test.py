# bo_test.py
"""
Checks for Bayesian optimization (BO) with MF_RFF_bayes. Run from Python/:
    python -m bo_experiments.bo_test          (all phases)
    python -m bo_experiments.bo_test 2        (phase 2 only; several phases: 1 2)
No GPy needed. Exit code 1 if a check fails. Phase 5 needs mf-prior-bench and the PD1 surrogates
(harness/hpo_benchmarks.py); its PD1 checks are skipped without them.

Phase 5 (HPO): S1 the harness transform option keeps the phase-4 settings signature; for each PD1
task with a surrogate, H1 the oracle equals mf-prior-bench's query and H2 it pickles without the
model; H3 the momentum change of coordinates maps unit 0 / 1 to the package's momentum bounds.

Phase 1 (model API), on noisy, non-nested designs (the BO setting) with the BO model settings
(generic bandwidth boxes, nugget box (-8, 0)), for a non-linear and a linear 2-level model, a
non-linear model with the m_min floor active, and a 3-level model with mixed links:
  A. trajectory_moments_grad's draws Z, dZ equal latent_draws_grad's; A2 trajectory_moments (no
     gradients) returns the same values bit for bit.
  B. mean_var_grad's mean and variance equal predict's 'mean' and 'var_epistemic', and its
     variance and gradient equal epistemic_var_grad's.
  C. mean_var_grad's gradients vs central differences of predict.
  D. the per-trajectory gradients dmu, dH vs central differences of trajectory_moments_grad.
  E. m_min: the floor sets p; a floor below the formula leaves the fit unchanged (bit for bit).
  F. n_jobs=1 gives the same fit and predictions as the threaded default (bit for bit).
  G. the p <= N warning fires for a primal-sized level and not for the BO settings.
  R. bandwidth hyperprior (docs/hyperprior_design.pdf): R1 the Gamma(3, 6) length-scale penalty
     equals scipy's log density and its gradient matches central differences; R2 bandwidth_prior=None
     reproduces the default fit bit for bit; R3 on the park problems, the MAP fit has the lower
     level-0 objective J = NLML + R, the ML fit the lower NLML, and no input is switched off (lower
     bandwidth bound) under the prior.

Phase 2a (acquisition math, no model; bo/acq_math.py):
  M1. log_h and dlog_h = Phi/h against mpmath at 80 digits, from z = 3 to -1e9
      (against the direct formula on [-25, 5] if mpmath is missing), and dlog_h vs FD of log_h.
  M2. Gaussian and Student-t EI against 4e6 Monte Carlo draws; Student-t -> Gaussian as nu grows;
      log Student-t EI against mpmath (nu = 3, 8, 30; z down to -1e6); log EI = log(EI) for both;
      partials vs FD.
  M3. mixture EI and log EI (Gaussian and Student-t components): log EI = log(mixture EI),
      partials vs FD.
Phase 2b (acquisition functions on fitted models; bo/acquisition.py), same designs as phase 1:
  G1. gradients of EI and log EI (Student-t and Gaussian components), MF-EI and MF-log EI at every
      level vs central differences of the functions themselves. Log criteria are checked within
      25 nats of their best value over the check points (finite differences of a steep log surface
      far below its maximum are not informative).
  G2. value relations: EI >= 0; log versions = log of the plain ones; MF-EI <= EI at every
      level, and MF-EI at the target = EI * alpha_2.
  G3. Student-t mixture EI against the EI estimated from the coupled draws (one exact draw per
      component), S = 2000; how far the Gaussian components are from it.
Phase 2c (bo/transforms.py):
  T1. round trip, monotonicity, divergence cap and mask, cap fallback, pooled fit, log rejects y <= 0.
Phase 3f (pool mode, stage P3): P1 candidate_mask; P2 bo_select over a candidate set = brute-force
  argmax per unit cost for every criterion; P3 a prefix-mode pool loop never repeats a pair.
Phase 8 (replay harness, harness/replay.py, synthetic curves): Q1 lookups and prefix observations
  (promotions restart at full cost); Q2 MF-RFF pool loop: cost accounting, no repeated pair; Q3
  random search; Q4 Hyperband bracket sizes and cost; Q5 pool MFKG (discrete KG exactness, MF-RFF and
  GP loops, GP KG vs BoTorch fantasies); Q6 BOHB and DEHB.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
import time
import warnings
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc

from model.MF_RFF_Bayes import MF_RFF_bayes
from harness.test_functions import park91a, park91alc, perdikaris_f1, perdikaris_f2
from bo import acq_math as am
from bo import acquisition as acq
from bo.transforms import OutputTransform

TOL_VALUE = 1e-10       # relative: max |a - b| / max |b|
TOL_GRAD = 1e-4         # relative to max |finite difference|
H_FD = 1e-5             # central-difference step (inputs live in [0, 1]^d)
NOISE_FRAC = 0.05       # noise sd / sd(f_l), as in the noisy benchmarks
N_CHECK = 20            # check points: box corners and edges, then random interior points

# BO model settings: no knowledge of the test function in the bandwidth boxes.
BAYES_BO = dict(n_restarts=3, n_samples=250, tune_nugget=True, nugget_bounds=(-8, 0),
                eta_bounds=None, eta_bounds_f=None, verbose=False)


# ---- 3-level, 2-D test problem: linear link 0 -> 1, non-linear link 1 -> 2
def f3_0(X):
    return np.sin(2 * np.pi * X[:, 0]) + 0.5 * np.cos(2 * np.pi * X[:, 1])


def f3_1(X):
    return 1.5 * f3_0(X) + 0.5 * X[:, 0] - 0.3


def f3_2(X):
    return (X[:, 0] - np.sqrt(2)) * f3_1(X) ** 2 + 0.2 * X[:, 1]


PROBLEMS = {
    # name: (d, oracles low -> high, N per level, model settings)
    "perdikaris, non-linear":    (1, [perdikaris_f1, perdikaris_f2], [20, 8], dict(linear=False)),
    "park, linear":              (4, [park91alc, park91a], [30, 10], dict(linear=True)),
    "park, non-linear, m_min=50": (4, [park91alc, park91a], [30, 10], dict(linear=False, m_min=50)),
    "3-level, linear + non-linear": (2, [f3_0, f3_1, f3_2], [25, 15, 8], dict(linear=[True, False])),
}


def noisy_design(d, oracles, N_list, seed):
    """Independent LHS per level (non-nested) and y_l = f_l(x) + NOISE_FRAC * sd(f_l) * eps."""
    ss = np.random.SeedSequence(seed).spawn(len(N_list) + 1)
    X_sd = qmc.LatinHypercube(d=d, seed=np.random.default_rng(ss[0])).random(20000)
    X_list, y_list = [], []
    for l, (f, n) in enumerate(zip(oracles, N_list)):
        rng = np.random.default_rng(ss[l + 1])
        X = qmc.LatinHypercube(d=d, seed=rng).random(n)
        sd = NOISE_FRAC * np.std(f(X_sd))
        X_list.append(X)
        y_list.append(f(X) + sd * rng.standard_normal(n))
    return X_list, y_list


def check_points(d, seed):
    edges = np.array([np.zeros(d), np.ones(d), np.full(d, 1e-3), np.full(d, 1 - 1e-3)])
    return np.vstack([edges, np.random.default_rng(seed).random((N_CHECK - len(edges), d))])


def fit_quiet(model, X_list, y_list):
    """Fits with warnings recorded instead of printed; returns (model, warning messages)."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        model.fit(X_list, y_list)
    return model, [str(w.message) for w in rec]


def rel_err(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


RESULTS = []


def report(name, err, tol):
    ok = bool(err <= tol)
    RESULTS.append((name, ok))
    print(f"    {'PASS' if ok else 'FAIL'}  {name:58s} {err:.1e}  (tol {tol:.0e})")


def report_bool(name, ok):
    RESULTS.append((name, bool(ok)))
    print(f"    {'PASS' if ok else 'FAIL'}  {name}")


def fd_rows(X, h):
    """Rows [X + h e_j for all j, X - h e_j for all j], with the slices to read them back."""
    n, d = X.shape
    plus = [X + h * np.eye(d)[j] for j in range(d)]
    minus = [X - h * np.eye(d)[j] for j in range(d)]
    return np.vstack(plus + minus), n, d


def check_model_api(name, model, X):
    """Checks A-D at every level of a fitted model."""
    P, n, d = fd_rows(X, H_FD)
    pred = model.predict(X, level='all')
    pred_fd = model.predict(P, level='all')
    for l in range(model.L):
        print(f"  level {l}  (N={model.N[l]}, p={model.p[l]}, {'linear' if model.linear[l] else 'non-linear'})")
        mo = model.trajectory_moments_grad(X, level=l)

        # A. draws
        Z_ref, dZ_ref = model.latent_draws_grad(X, level=l)
        errA = max(max(rel_err(a, b) for a, b in zip(mo['Z'], Z_ref)),
                   max(rel_err(a, b) for a, b in zip(mo['dZ'], dZ_ref)))
        report("A  draws Z, dZ = latent_draws_grad", errA, 0.0)
        mo0 = model.trajectory_moments(X, level=l)
        errA2 = max([rel_err(a, b) for a, b in zip(mo0['Z'], mo['Z'])]
                    + [rel_err(mo0[k], mo[k]) for k in ('mu', 'H', 'c')])
        report_bool(f"A2 trajectory_moments (no gradients) = trajectory_moments_grad values (err {errA2:.0e})",
                    errA2 == 0.0 and mo0['nu'] == mo['nu'] and mo0['y_mean'] == mo['y_mean']
                    and all(z is None for z in mo0['dZ']) and mo0['dmu'] is None and mo0['dH'] is None)

        # B. values vs predict and epistemic_var_grad
        mean, var, dmean, dvar = model.mean_var_grad(X, level=l)
        v_evg, g_evg = model.epistemic_var_grad(X, level=l)
        report("B  mean = predict 'mean'", rel_err(mean, pred[l]['mean'].ravel()), TOL_VALUE)
        report("B  var = predict 'var_epistemic'", rel_err(var, pred[l]['var_epistemic'].ravel()), TOL_VALUE)
        report("B  var, grad = epistemic_var_grad", max(rel_err(var, v_evg), rel_err(dvar, g_evg)), TOL_VALUE)

        # C. mean and variance gradients vs central differences of predict
        m_fd = pred_fd[l]['mean'].ravel().reshape(2, d, n)
        v_fd = pred_fd[l]['var_epistemic'].ravel().reshape(2, d, n)
        dmean_fd = ((m_fd[0] - m_fd[1]) / (2 * H_FD)).T                  # (n, d)
        dvar_fd = ((v_fd[0] - v_fd[1]) / (2 * H_FD)).T
        report("C  dmean vs FD of predict", rel_err(dmean, dmean_fd), TOL_GRAD)
        report("C  dvar vs FD of predict", rel_err(dvar, dvar_fd), TOL_GRAD)

        # D. per-trajectory gradients vs central differences of trajectory_moments_grad
        dmu_fd, dH_fd = np.empty_like(mo['dmu']), np.empty_like(mo['dH'])
        for j in range(d):
            e = H_FD * np.eye(d)[j]
            mp, mm = model.trajectory_moments_grad(X + e, level=l), model.trajectory_moments_grad(X - e, level=l)
            dmu_fd[:, :, j] = (mp['mu'] - mm['mu']) / (2 * H_FD)
            dH_fd[:, :, j] = (mp['H'] - mm['H']) / (2 * H_FD)
        report(f"D  dmu_s vs FD ({mo['mu'].shape[1]} trajectories)", rel_err(mo['dmu'], dmu_fd), TOL_GRAD)
        report(f"D  dH_s vs FD ({mo['H'].shape[1]} trajectories)", rel_err(mo['dH'], dH_fd), TOL_GRAD)


def phase1():
    print("Phase 1: model API for BO (noisy, non-nested designs)\n")
    for k, (name, (d, oracles, N_list, settings)) in enumerate(PROBLEMS.items()):
        X_list, y_list = noisy_design(d, oracles, N_list, seed=k)
        t0 = time.perf_counter()
        model, msgs = fit_quiet(MF_RFF_bayes(d, seed=k, **BAYES_BO, **settings), X_list, y_list)
        print(f"{name}: d={d}, N={N_list}, p={model.p}, fit {time.perf_counter() - t0:.1f}s, "
              f"{len(msgs)} fit warning(s)")
        for m in sorted(set(msgs)):
            print(f"    warning: {m}")
        check_model_api(name, model, check_points(d, seed=k))
        report_bool("G  no p <= N warning with the BO settings",
                    not any("legacy primal" in m for m in msgs))
        print()

    # ---- E. m_min floor
    print("m_min floor (perdikaris, non-linear)")
    d, oracles, N_list, settings = PROBLEMS["perdikaris, non-linear"]
    X_list, y_list = noisy_design(d, oracles, N_list, seed=0)
    X_chk = check_points(d, seed=0)
    base, _ = fit_quiet(MF_RFF_bayes(d, seed=0, **BAYES_BO, **settings), X_list, y_list)
    low, _ = fit_quiet(MF_RFF_bayes(d, seed=0, m_min=2, **BAYES_BO, **settings), X_list, y_list)
    high, _ = fit_quiet(MF_RFF_bayes(d, seed=0, m_min=[10, 100], **BAYES_BO, **settings), X_list, y_list)
    pb = base.predict(X_chk, level=-1, return_samples=True)
    pl = low.predict(X_chk, level=-1, return_samples=True)
    report_bool(f"E  m_min below the formula: same p {low.p} and identical predictions",
                low.p == base.p and all(np.array_equal(a, b) for a, b in zip(pb, pl)))
    report_bool(f"E  m_min=[10, 100] sets p = max(2 m_min, formula): {base.p} -> {high.p}",
                high.p == [max(2 * 10, base.p[0]), max(2 * 100, base.p[1])])
    try:
        MF_RFF_bayes(d, m_min=1.5, **BAYES_BO).fit(X_list, y_list)
        report_bool("E  m_min=1.5 is rejected", False)
    except ValueError:
        report_bool("E  m_min=1.5 is rejected", True)

    # ---- F. n_jobs
    print("\nn_jobs (perdikaris, non-linear)")
    serial, _ = fit_quiet(MF_RFF_bayes(d, seed=0, n_jobs=1, **BAYES_BO, **settings), X_list, y_list)
    ps = serial.predict(X_chk, level=-1, return_samples=True)
    report_bool("F  n_jobs=1: identical fit and predictions to the threaded default",
                np.array_equal(serial.W[1], base.W[1]) and all(np.array_equal(a, b) for a, b in zip(pb, ps)))

    # ---- G. p <= N warning on a primal-sized level
    print("\np <= N warning")
    _, msgs = fit_quiet(MF_RFF_bayes(d, seed=0, feature_mults=[1, 20], **BAYES_BO, **settings),
                        [np.vstack([X_list[0], np.random.default_rng(1).random((20, 1))]), X_list[1]],
                        [np.concatenate([y_list[0], np.zeros(20)]), y_list[1]])
    report_bool("G  warning fires for N_0=40, feature_mults[0]=1 (p_0=38)",
                any("legacy primal" in m for m in msgs))

    # ---- R. bandwidth hyperprior (MAP tuning; docs/hyperprior_design.pdf)
    print("\nBandwidth hyperprior, Gamma(3, 6) on the length-scales")
    from scipy.stats import gamma as gamma_dist
    from model.MF_RFF_Bayes import _lengthscale_gamma_penalty as gamma_pen
    from model.rff_linear_algebra import score_bayes
    from model.features_full import phi, scale_frequencies
    th = np.linspace(-2.5, 2.5, 9)
    r, g = gamma_pen(th, 3.0, 6.0, grad=True)
    ell = (2.0 * 10.0 ** th) ** -0.5
    report("R1 penalty = -sum of scipy's Gamma(3, 6) log density (relative)",
           abs(r + gamma_dist.logpdf(ell, 3.0, scale=1 / 6).sum()) / abs(r), 1e-12)
    fd = np.array([(gamma_pen(th + 1e-6 * e, 3.0, 6.0) - gamma_pen(th - 1e-6 * e, 3.0, 6.0)) / 2e-6
                   for e in np.eye(th.size)])
    report("R1 penalty gradient vs central differences", rel_err(g, fd), 1e-6)
    from scipy.stats import lognorm
    from model.MF_RFF_Bayes import _lengthscale_lognormal_penalty as lognormal_pen
    spec = MF_RFF_bayes._parse_bandwidth_prior('lognormal', 7)
    mu_ln, s_ln = spec[1], spec[2]
    report_bool(f"R1 'lognormal' at d=7 is BoTorch's LogNormal(sqrt(2) + log(7)/2, sqrt(3)) [{mu_ln:.4f}, {s_ln:.4f}]",
                spec[0] == 'lognormal' and np.isclose(mu_ln, np.sqrt(2) + 0.5 * np.log(7))
                and np.isclose(s_ln, np.sqrt(3)))
    r, g = lognormal_pen(th, mu_ln, s_ln, grad=True)
    report("R1 LogNormal penalty = -sum of scipy's lognorm log density (relative)",
           abs(r + lognorm.logpdf(ell, s_ln, scale=np.exp(mu_ln)).sum()) / abs(r), 1e-12)
    fd = np.array([(lognormal_pen(th + 1e-6 * e, mu_ln, s_ln) - lognormal_pen(th - 1e-6 * e, mu_ln, s_ln)) / 2e-6
                   for e in np.eye(th.size)])
    report("R1 LogNormal penalty gradient vs central differences", rel_err(g, fd), 1e-6)
    for k, name in enumerate(("park, linear", "park, non-linear, m_min=50"), start=1):
        d_p, oracles_p, N_p, settings_p = PROBLEMS[name]
        X_p, y_p = noisy_design(d_p, oracles_p, N_p, seed=k)
        X_q = check_points(d_p, seed=k)
        ml, _ = fit_quiet(MF_RFF_bayes(d_p, seed=k, **BAYES_BO, **settings_p), X_p, y_p)
        off, _ = fit_quiet(MF_RFF_bayes(d_p, seed=k, bandwidth_prior=None, **BAYES_BO, **settings_p), X_p, y_p)
        report_bool(f"R2 {name}: bandwidth_prior=None reproduces the default fit and predictions (bit for bit)",
                    all(np.array_equal(a, b) for a, b in zip(ml.eta, off.eta)) and ml.lam == off.lam
                    and np.array_equal(ml.predict(X_q, level=-1)[0], off.predict(X_q, level=-1)[0]))
        mp, _ = fit_quiet(MF_RFF_bayes(d_p, seed=k, bandwidth_prior='gamma', **BAYES_BO, **settings_p), X_p, y_p)

        def J0(m, use_prior):        # level-0 objective at a fit's tuned (eta_0, lam_0), recomputed
            omega = scale_frequencies(m.base_freq[0], m.eta[0])
            v = score_bayes(phi(X_p[0], omega), y_p[0] - m.y_mean[0], mu=m.mu[0],
                            Sigma=m._prec_vector(0, m.lam[0]), a=m.a_prior, b=m.b_prior)
            return v + (gamma_pen(np.log10(m.eta[0]), 3.0, 6.0) if use_prior else 0.0)
        report_bool(f"R3 {name}: level 0, J(MAP fit) <= J(ML fit) and NLML(ML fit) <= NLML(MAP fit) "
                    f"[J {J0(mp, True):.2f} vs {J0(ml, True):.2f}]",
                    J0(mp, True) <= J0(ml, True) + 1e-8 and J0(ml, False) <= J0(mp, False) + 1e-8)
        lo = -2.0 - np.log10(d_p) + 0.01
        n_off_ml = sum(int(np.sum(np.log10(e[:d_p]) <= lo)) for e in ml.eta)
        n_off_mp = sum(int(np.sum(np.log10(e[:d_p]) <= lo)) for e in mp.eta)
        report_bool(f"R3 {name}: no input switched off under the prior ({n_off_ml} under ML, {n_off_mp} under MAP)",
                    n_off_mp == 0)

    # ---- Timing: one point at the top level of the non-linear model
    print("\nTiming, one point, top level (perdikaris, non-linear, S=250)")
    x1 = X_chk[5:6]
    for label, fn in (("epistemic_var_grad", lambda: base.epistemic_var_grad(x1)),
                      ("trajectory_moments_grad", lambda: base.trajectory_moments_grad(x1)),
                      ("mean_var_grad", lambda: base.mean_var_grad(x1))):
        fn()
        t0 = time.perf_counter()
        for _ in range(20):
            fn()
        print(f"    {label:24s} {(time.perf_counter() - t0) / 20 * 1e3:.1f} ms")


# =====================================================================
# Phase 2a: acquisition math (no model)
# =====================================================================
def fd_grad(f, X, h):
    """Central differences of f(X) -> (n,) with respect to every column of X (n, d)."""
    n, d = X.shape
    g = np.empty((n, d))
    for j in range(d):
        e = h * np.eye(d)[j]
        g[:, j] = (f(X + e) - f(X - e)) / (2 * h)
    return g


def fd_partials(f, args, k, h):
    """Central difference of f(*args)[0] with respect to args[k] (elementwise, same shapes)."""
    up = list(args); up[k] = args[k] + h
    dn = list(args); dn[k] = args[k] - h
    return (f(*up)[0] - f(*dn)[0]) / (2 * h)


def max_rel(a, b):
    """Elementwise relative error max |a - b| / |b|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def phase2_math():
    print("Phase 2a: acquisition math (bo/acq_math.py)")
    # ---- M1. log_h and its gradient ratio
    zs = np.array([3.0, -0.5, -1.0, -1.0001, -5, -20, -50, -99.999, -100.001, -1e3, -1e5, -1e7,
                   -6e7, -7e7, -1e9])
    try:
        import mpmath
        mpmath.mp.dps = 80
        refs = []
        for z in zs:
            zz = mpmath.mpf(z)
            hh = mpmath.npdf(zz) + zz * mpmath.ncdf(zz)
            refs.append([float(mpmath.log(hh)), float(mpmath.ncdf(zz) / hh)])
        refs = np.array(refs)
        for k, (lab, fn) in enumerate((("log_h", am.log_h), ("dlog_h = Phi/h", am.dlog_h))):
            report(f"M1 {lab} vs mpmath, z from 3 to -1e9 (relative)", max_rel(fn(zs), refs[:, k]), 1e-11)
    except ImportError:
        z = np.linspace(-25, 5, 601)
        report("M1 log_h vs the direct formula on [-25, 5] (mpmath missing)",
               float(np.max(np.abs(am.log_h(z) - np.log(am.norm_pdf(z) + z * ndtr(z))))), 1e-9)
    z = np.concatenate([np.linspace(-3, 3, 61), -np.logspace(0.5, 4, 150)])
    hz = 1e-6 * np.maximum(1.0, np.abs(z))
    fd = (am.log_h(z + hz) - am.log_h(z - hz)) / (2 * hz)
    report("M1 dlog_h vs FD of log_h, z in [-1e4, 3]", max_rel(am.dlog_h(z), fd), 1e-6)

    # ---- M2. one component
    rng = np.random.default_rng(0)
    n_mc = 4_000_000
    mu, sd, ys, nu = 0.3, 0.7, 0.1, 5.0
    imp = np.maximum(ys - (mu + sd * rng.standard_normal(n_mc)), 0.0)
    e = am.ei_gauss(mu, sd, ys)[0]
    report("M2 Gaussian EI vs Monte Carlo (4e6 draws, in standard errors)",
           abs(e - imp.mean()) / (imp.std() / np.sqrt(n_mc)), 4.0)
    imp = np.maximum(ys - (mu + sd * rng.standard_t(nu, n_mc)), 0.0)
    e = am.ei_student_t(mu, sd, nu, ys)[0]
    report("M2 Student-t EI (nu=5) vs Monte Carlo (in standard errors)",
           abs(e - imp.mean()) / (imp.std() / np.sqrt(n_mc)), 4.0)
    big_nu = 1e8
    report("M2 Student-t EI -> Gaussian EI (nu=1e8, same variance)",
           max_rel(am.ei_student_t(mu, sd * np.sqrt((big_nu - 2) / big_nu), big_nu, ys)[0],
                   am.ei_gauss(mu, sd, ys)[0]), 1e-6)
    zg = np.linspace(-30, 5, 71)
    mus = ys - zg * sd
    report("M2 log EI = log(EI), z in [-30, 5] (absolute, log scale)",
           float(np.max(np.abs(am.log_ei_gauss(mus, sd, ys)[0] - np.log(am.ei_gauss(mus, sd, ys)[0])))), 1e-9)
    report("M2 log Student-t EI = log(Student-t EI), z in [-30, 5] (absolute, log scale)",
           float(np.max(np.abs(am.log_ei_student_t(mus, sd, nu, ys)[0]
                               - np.log(am.ei_student_t(mus, sd, nu, ys)[0])))), 1e-9)
    try:
        import mpmath
        mpmath.mp.dps = 80
        errs = []
        for nu_ in (3.0, 8.0, 30.0):
            for z in (2.0, -0.5, -3.0, -30.0, -1e3, -1e6):
                zz, nn = mpmath.mpf(z), mpmath.mpf(nu_)
                tail = mpmath.betainc(nn / 2, mpmath.mpf(0.5), 0, nn / (nn + zz ** 2), regularized=True) / 2
                cdf = tail if z < 0 else 1 - tail
                pdf = (mpmath.gamma((nn + 1) / 2) / (mpmath.sqrt(nn * mpmath.pi) * mpmath.gamma(nn / 2))
                       * (1 + zz ** 2 / nn) ** (-(nn + 1) / 2))
                ref = float(mpmath.log(zz * cdf + (nn + zz ** 2) / (nn - 1) * pdf))
                errs.append(abs(float(am.log_h_t(z, nu_)) - ref) / abs(ref))
        report("M2 log Student-t h vs mpmath (nu = 3, 8, 30; z from 2 to -1e6; relative)", max(errs), 1e-10)
    except ImportError:
        print("    skip  M2 log Student-t h vs mpmath (mpmath missing)")
    mu_v = ys - np.array([-30.0, -5.0, 0.0, 2.0]) * sd
    sd_v = np.full(4, sd)
    for lab, f in (("Gaussian EI", lambda m, s: am.ei_gauss(m, s, ys)),
                   ("log EI", lambda m, s: am.log_ei_gauss(m, s, ys)),
                   ("Student-t EI", lambda m, s: am.ei_student_t(m, s, nu, ys)),
                   ("log Student-t EI", lambda m, s: am.log_ei_student_t(m, s, nu, ys))):
        _, dm, ds = f(mu_v, sd_v)
        err = max(max_rel(dm, fd_partials(f, (mu_v, sd_v), 0, 1e-6)),
                  max_rel(ds, fd_partials(f, (mu_v, sd_v), 1, 1e-6)))
        report(f"M2 {lab}: partials vs FD (z = -30, -5, 0, 2)", err, 1e-6)

    # ---- M3. mixtures
    mu_m = rng.normal(0.0, 1.0, (4, 30))
    sd_m = rng.uniform(0.2, 1.0, (4, 30))
    y_m = -0.5
    err = 0.0
    for nu_ in (None, 7.0):
        v = am.mixture_ei(mu_m, sd_m, y_m, nu=nu_)[0]
        err = max(err, float(np.max(np.abs(am.mixture_log_ei(mu_m, sd_m, y_m, nu=nu_)[0] - np.log(v)))))
    report("M3 mixture log EI = log(mixture EI), Gaussian and Student-t (absolute, log scale)", err, 1e-12)
    for lab, f in (("mixture EI", lambda m, s: am.mixture_ei(m, s, y_m)),
                   ("mixture EI, Student-t (nu=7)", lambda m, s: am.mixture_ei(m, s, y_m, nu=7.0)),
                   ("mixture log EI", lambda m, s: am.mixture_log_ei(m, s, y_m)),
                   ("mixture log EI, Student-t (nu=7)", lambda m, s: am.mixture_log_ei(m, s, y_m, nu=7.0))):
        _, dm, ds = f(mu_m, sd_m)
        an, fd = [], []
        for i, s in ((0, 0), (1, 5), (3, 29)):
            for k, partial in ((0, dm), (1, ds)):
                E = np.zeros_like(mu_m); E[i, s] = 1e-6
                up = [mu_m + E * (k == 0), sd_m + E * (k == 1)]
                dn = [mu_m - E * (k == 0), sd_m - E * (k == 1)]
                an.append(partial[i, s])
                fd.append((f(*up)[0][i] - f(*dn)[0][i]) / 2e-6)
        report(f"M3 {lab}: partials vs FD (relative to the largest)", rel_err(an, fd), 1e-6)


# =====================================================================
# Phase 2b: acquisition functions on fitted models
# =====================================================================
H_FD_ACQ = 1e-6               # FD step for the acquisition functions (steep log surfaces)
LOG_WINDOW = 25.0             # log criteria are checked within this many nats of their best value


def phase2_acquisition():
    print("\nPhase 2b: acquisition functions on fitted models (bo/acquisition.py)")
    # ---- G1, G2 on the phase-1 designs
    for k, (name, (d, oracles, N_list, settings)) in enumerate(PROBLEMS.items()):
        X_list, y_list = noisy_design(d, oracles, N_list, seed=k)
        model, _ = fit_quiet(MF_RFF_bayes(d, seed=k, **BAYES_BO, **settings), X_list, y_list)
        X = check_points(d, seed=k)
        T = model.L - 1
        ys, _ = acq.incumbent(model, X_list[T])
        print(f"\n{name}: y* = {ys:.4g}")
        crits = [("EI", lambda Z: acq.ei_target(model, Z, ys)),
                 ("EI, Gaussian components", lambda Z: acq.ei_target(model, Z, ys, student_t=False)),
                 ("log EI", lambda Z: acq.ei_target(model, Z, ys, log=True)),
                 ("log EI, Gaussian components", lambda Z: acq.ei_target(model, Z, ys, log=True, student_t=False))]
        for l in range(model.L):
            crits += [(f"MF-EI, level {l}", lambda Z, l=l: acq.mf_ei(model, Z, l, ys, log=False)),
                      (f"MF-log EI, level {l}", lambda Z, l=l: acq.mf_ei(model, Z, l, ys, log=True))]
        vals = {}
        for lab, f in crits:
            v, g = f(X)
            vals[lab] = v
            fd = fd_grad(lambda Z: f(Z)[0], X, H_FD_ACQ)
            if lab.startswith(("log", "MF-log")):
                keep = v >= v.max() - LOG_WINDOW
                report(f"G1 {lab}: gradient vs FD ({keep.sum()}/{len(v)} points)",
                       rel_err(g[keep], fd[keep]), TOL_GRAD)
            else:
                report(f"G1 {lab}: gradient vs FD", rel_err(g, fd), TOL_GRAD)

        report_bool("G2 EI >= 0", np.all(vals["EI"] >= 0))
        pairs = [("log EI", "EI")] + [(f"MF-log EI, level {l}", f"MF-EI, level {l}") for l in range(model.L)]
        err = 0.0
        for lg, pl in pairs:
            m = vals[pl] > 1e-250
            if m.any():
                err = max(err, float(np.max(np.abs(vals[lg][m] - np.log(vals[pl][m])))))
        report("G2 log versions = log of the plain ones (absolute, log scale)", err, 1e-9)
        fin = vals["log EI"] > acq.LOG_FLOOR
        report_bool("G2 MF-EI <= EI at every level",
                    all(np.all(vals[f"MF-log EI, level {l}"][fin] <= vals["log EI"][fin] + 1e-12)
                        for l in range(model.L)))
        mo = model.trajectory_moments_grad(X, level=T)
        B = mo['Z'][T] - mo['Z'][T].mean(axis=1, keepdims=True)
        sn2 = np.mean(model.sig2_draws[T])
        la2 = np.log(1.0 - np.sqrt(sn2 / (np.mean(B ** 2, axis=1) + sn2)))
        report("G2 MF-log EI at the target = log EI + log alpha_2",
               float(np.max(np.abs(vals[f"MF-log EI, level {T}"][fin] - (vals["log EI"] + la2)[fin]))), 1e-10)

        # ---- G4. alpha_1 power (stage P5): p = 1 is the default; p = 2 adds log alpha_1 (recomputed here)
        Bt = mo['Z'][T] - mo['Z'][T].mean(axis=1, keepdims=True)
        for l in range(T):
            Bl = mo['Z'][l] - mo['Z'][l].mean(axis=1, keepdims=True)
            la1 = np.log(np.abs(np.mean(Bt * Bl, axis=1))
                         / np.sqrt(np.mean(Bt ** 2, axis=1) * np.mean(Bl ** 2, axis=1)))
            v0, g0 = acq.mf_ei(model, X, l, ys)
            v1, g1 = acq.mf_ei(model, X, l, ys, alpha1_power=1.0)
            v2, g2 = acq.mf_ei(model, X, l, ys, alpha1_power=2.0)
            v2n, _ = acq.mf_ei(model, X, l, ys, alpha1_power=2.0, grad=False)
            p2, _ = acq.mf_ei(model, X, l, ys, log=False, alpha1_power=2.0)
            report_bool(f"G4 level {l}: alpha1_power=1 = the default, values and gradient bit for bit",
                        np.array_equal(v0, v1) and np.array_equal(g0, g1))
            ok = (v1 > acq.LOG_FLOOR) & np.isfinite(la1)
            report(f"G4 level {l}: power 2 = power 1 + log alpha_1 ({ok.sum()}/{len(ok)} points, absolute)",
                   float(np.max(np.abs(v2[ok] - (v1 + la1)[ok]))), 1e-10)
            report_bool(f"G4 level {l}: power 2 with grad=False gives the same values", np.array_equal(v2, v2n))
            m = p2 > 1e-250
            report(f"G4 level {l}: power 2, log version = log of the plain one",
                   float(np.max(np.abs(v2[m] - np.log(p2[m])))) if m.any() else 0.0, 1e-9)
            fd = fd_grad(lambda Z: acq.mf_ei(model, Z, l, ys, alpha1_power=2.0)[0], X, H_FD_ACQ)
            keep = v2 >= v2.max() - LOG_WINDOW
            report(f"G1 MF-log EI, level {l}, alpha1_power=2: gradient vs FD ({keep.sum()}/{len(v2)} points)",
                   rel_err(g2[keep], fd[keep]), TOL_GRAD)

    # ---- G3. Student-t mixture EI vs EI from the draws
    print("\nG3 (perdikaris, non-linear, S=2000)")
    d, oracles, N_list, settings = PROBLEMS["perdikaris, non-linear"]
    X_list, y_list = noisy_design(d, oracles, N_list, seed=0)
    big, _ = fit_quiet(MF_RFF_bayes(d, seed=0, **{**BAYES_BO, 'n_samples': 2000}, **settings), X_list, y_list)
    X = check_points(d, seed=0)
    T = big.L - 1
    ys, _ = acq.incumbent(big, X_list[T])
    mo = big.trajectory_moments_grad(X, level=T)
    ei_t = acq.ei_target(big, X, ys, student_t=True, mo=mo)[0]
    ei_g = acq.ei_target(big, X, ys, student_t=False, mo=mo)[0]
    imp = np.maximum(ys - (mo['Z'][T] + mo['y_mean']), 0.0)
    S = imp.shape[1]
    est, se = imp.mean(axis=1), imp.std(axis=1, ddof=1) / np.sqrt(S)
    m = se > 0
    report("G3 Student-t mixture EI vs the draws' EI (max over points, in standard errors)",
           float(np.max(np.abs(ei_t[m] - est[m]) / se[m])), 4.0)
    rel = np.abs(ei_g - ei_t)[m] / ei_t[m]
    print(f"    info: Gaussian vs Student-t components, nu = {mo['nu']:.0f}: relative EI difference "
          f"median {np.median(rel):.3f}, max {rel.max():.3f}")


# =====================================================================
# Phase 2c: output transform
# =====================================================================
def phase2_transforms():
    print("\nPhase 2c: output transform (bo/transforms.py)")
    rng = np.random.default_rng(0)
    y = np.exp(rng.normal(1.0, 0.4, 60))                              # positive, loss-like
    y_bad = np.concatenate([y, [np.nan, np.inf, 50.0]])
    for kind in ('none', 'log', 'log_shift', 'yeo_johnson'):
        tr = OutputTransform(kind, cap=20.0).fit([y_bad[:30], y_bad[30:]])   # pooled over two levels
        t = tr.transform(y)
        report(f"T1 {kind}: inverse(transform(y)) = y", rel_err(tr.inverse(t), y), 1e-12)
        yc, bad = tr.capped(y_bad)
        report_bool(f"T1 {kind}: monotone; NaN, inf and values above the cap flagged and set to the cap",
                    bool(np.all(np.diff(t[np.argsort(y)]) > 0)) and bad[-3:].all() and not bad[:-3].any()
                    and np.all(yc[-3:] == 20.0))
    tr = OutputTransform('log').fit(y_bad)
    finite = y_bad[np.isfinite(y_bad)]
    report_bool("T1 no cap given: worst finite value + 10% of the range",
                np.isclose(tr.cap_, finite.max() + 0.1 * (finite.max() - finite.min())))
    try:
        OutputTransform('log').fit(np.array([1.0, -0.5]))
        report_bool("T1 'log' rejects outputs <= 0", False)
    except ValueError:
        report_bool("T1 'log' rejects outputs <= 0", True)


def phase2():
    phase2_math()
    phase2_acquisition()
    phase2_transforms()


# =====================================================================
# Phase 3: search space, optimizer, loop
# =====================================================================
from bo.space import Param, SearchSpace
from bo.optimize import build_pool, optimize_acqf
from bo import loop as bl

LOOP_SELECT = dict(n_screen=256, n_starts=3, maxiter=100)
PERD_COSTS = [1.0, 5.0]


def phase3_space():
    print("Phase 3a: search space (bo/space.py)")
    sp = SearchSpace([Param('lr', 1e-5, 1e-1, log=True), Param('dropout', 0.0, 0.5),
                      Param('layers', 2, 8, integer=True), Param('hidden', 32, 1024, log=True, integer=True),
                      Param('batch', 16, 512, base=2)])
    U = np.random.default_rng(0).random((200, 5))
    V = sp.from_unit(U)
    lo = np.array([p.low for p in sp.params]); hi = np.array([p.high for p in sp.params])
    on_grid = (np.all(V[:, 2] == np.round(V[:, 2])) and np.all(V[:, 3] == np.round(V[:, 3]))
               and np.allclose(np.log2(V[:, 4]), np.round(np.log2(V[:, 4]))))
    report_bool("S1 values inside the bounds; integers and powers of 2 on their grids",
                bool(np.all((V >= lo - 1e-12) & (V <= hi + 1e-12))) and on_grid)
    report("S1 log scale: u = 0.5 maps to the geometric mean of the bounds",
           abs(sp.params[0].from_unit(0.5) - 1e-3) / 1e-3, 1e-12)
    report("S1 continuous round trip to_unit(from_unit(u, snap=False)) = u",
           rel_err(sp.to_unit(sp.from_unit(U, snap=False)), U), 1e-12)
    Us = sp.snap(U)
    report_bool("S1 snap is idempotent and leaves continuous coordinates unchanged",
                np.allclose(sp.snap(Us), Us, atol=1e-14) and np.allclose(Us[:, :2], U[:, :2]))
    cfg = sp.configs(U[:1])[0]
    report_bool(f"S1 configs: ints for discrete parameters ({cfg})",
                all(isinstance(cfg[n], int) for n in ('layers', 'hidden', 'batch'))
                and all(isinstance(cfg[n], float) for n in ('lr', 'dropout')))
    ok = True
    for u in U[:20]:
        N = sp.neighbors(u)
        n_expected = int(np.prod([len(sp.params[j].grid_neighbors(u[j])) for j in (2, 3, 4)]))
        ok &= (np.allclose(N[0], sp.snap(u[None])[0]) and np.allclose(sp.snap(N), N, atol=1e-14)
               and len(N) == n_expected and np.allclose(N[:, :2], u[:2]))
    report_bool("S1 neighbors: snapped point first, every floor/ceil combination, all on the grid", ok)
    bad = 0
    for kw in (dict(base=2, low=10, high=512), dict(log=True, low=0.0, high=1.0), dict(integer=True, low=0.5, high=3)):
        try:
            Param('p', **kw)
        except ValueError:
            bad += 1
    report_bool("S1 invalid parameters are rejected (base bounds, log with low <= 0, non-integer bounds)", bad == 3)


def phase3_optimizer():
    print("\nPhase 3b: acquisition optimizer (bo/optimize.py)")
    centers = np.array([[0.2, 0.3], [0.75, 0.8], [0.6, 0.15]])
    heights, w = np.array([1.0, 1.6, 1.2]), 0.06

    def f_lin(X):
        D = X[:, None, :] - centers[None]
        E = heights * np.exp(-np.sum(D ** 2, axis=2) / (2 * w ** 2))
        return E.sum(axis=1), -(E[:, :, None] * D).sum(axis=1) / w ** 2

    def f_log(X):
        v, g = f_lin(X)
        return np.log(v), g / v[:, None]

    g1 = np.linspace(0, 1, 801)
    G = np.array(np.meshgrid(g1, g1)).reshape(2, -1).T
    gmax = f_lin(G)[0].max()
    sp = SearchSpace.unit_cube(2)
    pool = build_pool(sp, 64, rng=0)
    for scale, f in (('log', f_log), ('linear', f_lin)):
        x, v, info = optimize_acqf(f, pool, scale=scale, space=sp)
        report(f"O1 {scale} scale: 3-peak function, max vs an 801x801 grid (relative shortfall)",
               max(0.0, (gmax - f_lin(x[None])[0][0]) / gmax), 1e-6)
        report_bool(f"O1 {scale} scale: never worse than the pool, inside the cube",
                    v >= info['pool_best'] and np.all((x >= 0) & (x <= 1)))

    def f_spike(X):          # zero everywhere at double precision except a tiny spike: no gradient
        r2 = np.sum((X - 0.9) ** 2, axis=1)
        v = np.exp(-r2 / 2e-8)
        return v, -(X - 0.9) * (v / 1e-8)[:, None]
    x, v, info = optimize_acqf(f_spike, pool, scale='linear', space=sp)
    report_bool("O1 linear scale, criterion zero over the whole pool: returns a pool point, no failure",
                np.isfinite(v) and any(np.allclose(x, p) for p in pool))

    spd = SearchSpace([Param('k', 1, 10, integer=True), Param('x', 0.0, 1.0)])

    def f_disc(U):
        k, xx = 1 + 9 * U[:, 0], U[:, 1]
        v = np.exp(-((k - 4.4) ** 2 + 10 * (xx - 0.3) ** 2))
        return v, np.column_stack([-2 * (k - 4.4) * 9 * v, -20 * (xx - 0.3) * v])
    x, v, _ = optimize_acqf(f_disc, build_pool(spd, 64, rng=0), scale='linear', space=spd)
    cfg = spd.configs(x[None])[0]
    report_bool(f"O1 integer parameter: relaxed optimum k=4.4 snapped to the best grid point ({cfg})",
                cfg['k'] == 4 and abs(cfg['x'] - 0.3) < 1e-4)


def perdikaris_problem(seed=0, N_list=(8, 3)):
    """1-D noisy Perdikaris, non-linear model, as in phase 1 but with BO-sized designs."""
    d, oracles, _, settings = PROBLEMS["perdikaris, non-linear"]
    X_list, y_list = noisy_design(d, oracles, list(N_list), seed=seed)
    make = lambda: MF_RFF_bayes(d, seed=seed, m_min=100, **BAYES_BO, **settings)
    return d, oracles, X_list, y_list, make


def phase3_loop():
    print("\nPhase 3c: decisions and loop (bo/loop.py), 1-D noisy Perdikaris, costs [1, 5]")
    d, oracles, X_list, y_list, make = perdikaris_problem(N_list=(20, 8))
    model, _ = fit_quiet(make(), X_list, y_list)
    sp = SearchSpace.unit_cube(1)
    X_T = X_list[1]
    grid = np.linspace(0, 1, 4001)[:, None]
    sels = {}
    for crit in bl.CRITERIA:
        sel = bl.bo_select(model, crit, PERD_COSTS, sp, X_T, rng=0, **LOOP_SELECT)
        sels[crit] = sel
        scale = sel['scale']
        run = acq.run_costs(PERD_COSTS, 'single')
        for l in np.flatnonzero(np.isfinite(sel['crit'])):
            f, _ = bl._criterion(model, crit, l, sel['y_star'], True)
            vg = f(grid)[0].max()
            short = max(0.0, (vg - sel['value'][l]) if scale == 'log' else (vg - sel['value'][l]) / vg)
            label = (f"O2 {crit}, level {l}: optimizer vs 4001-point grid "
                     f"({'nats' if scale == 'log' else 'relative'} shortfall)")
            grid_crit = vg - np.log(run[l]) if scale == 'log' else vg / run[l]
            chosen = sel['crit'][sel['level']]
            if short > 1e-6 and l != sel['level'] and grid_crit < chosen:
                # A missed optimum that would still lose to the chosen level cannot change the decision.
                report_bool(f"{label} {short:.1e}: missed, but the grid optimum per unit cost "
                            f"({grid_crit:.3f}) still loses to the chosen level ({chosen:.3f}): decision unaffected", True)
            else:
                report(label, short, 1e-6)
        report_bool(f"L1 {crit}: chosen level = argmax of crit per unit cost {np.round(sel['crit'], 3).tolist()}"
                    + (", target only" if not bl.CRITERIA[crit][1] else ""),
                    sel['level'] == int(np.argmax(sel['crit']))
                    and (bl.CRITERIA[crit][1] or (sel['level'] == 1 and np.isneginf(sel['crit'][0]))))
    sel = bl.bo_select(model, 'mf_logei', PERD_COSTS, sp, X_T, allowed=[True, False], rng=0, **LOOP_SELECT)
    report_bool("L1 allowed mask respected (only level 0 allowed)", sel['level'] == 0)
    report_bool("L1 nothing allowed: bo_select returns None",
                bl.bo_select(model, 'ei', PERD_COSTS, sp, X_T, allowed=[True, False]) is None)

    x_in, m_in = bl.recommend(model, X_T, 'in_sample')
    mean_T = model.mean_var_grad(X_T, level=1)[0]
    x_gl, m_gl = bl.recommend(model, X_T, 'global', space=sp, rng=0)
    report_bool(f"L2 recommend: in-sample = argmin of mu_T over X_T ({x_in[0]:.4f}); "
                f"global {x_gl[0]:.4f} with mu_T {m_gl:.4f} <= {m_in:.4f}",
                any(np.allclose(x_in, x) for x in X_T) and np.isclose(m_in, mean_T.min()) and m_gl <= m_in + 1e-12)

    # ---- L3. closed loops, one per criterion
    f_true = lambda V: perdikaris_f2(V)
    f_min = perdikaris_f2(np.linspace(0, 1, 200001)[:, None]).min()

    def evaluate(bo, mdl):
        x, _ = bl.recommend(mdl, bo.X[mdl.L - 1])
        return {'regret': float(f_true(x[None])[0] - f_min)}

    d, oracles, X_init, y_init, make = perdikaris_problem(seed=1, N_list=(8, 3))
    init_cost = 8 * PERD_COSTS[0] + 3 * PERD_COSTS[1]
    budget = init_cost + 30.0
    print(f"  L3 loops: initial design N=[8, 3] (cost {init_cost:g}), budget {budget:g}, true min {f_min:.4f}")
    for crit in bl.CRITERIA:
        t0 = time.perf_counter()
        bo, hist = bl.run_bo_loop(make, sp, oracles, PERD_COSTS, budget, X_init, y_init=y_init,
                                  criterion=crit, seed=1, evaluate=evaluate, select_kw=LOOP_SELECT)
        dec = hist[:-1]
        steps_ok = all(np.array_equal(np.array(b['N']) - np.array(a['N']), np.eye(2, dtype=int)[a['level']])
                       for a, b in zip(hist[:-1], hist[1:]))
        levels = [r['level'] for r in dec]
        n_fb = sum('fallback' in r for r in hist)
        print(f"    {crit:9s}: {len(dec)} evaluations, levels {np.bincount(levels, minlength=2).tolist()}, "
              f"spent {bo.spent:g}, regret {hist[0]['regret']:.4f} -> {hist[-1]['regret']:.4f}, "
              f"{time.perf_counter() - t0:.0f}s")
        report_bool(f"L3 {crit}: within budget, N grows by one at the chosen level, no fallback, final record",
                    bo.spent <= budget + 1e-9 and steps_ok and n_fb == 0 and 'level' not in hist[-1])

    # ---- L4. save / load
    import tempfile, os
    bo = bl.BayesOptMF(make, sp, PERD_COSTS, criterion='mf_logei', budget=budget, seed=3, select_kw=LOOP_SELECT)
    for l in range(2):
        for x, y in zip(X_init[l], y_init[l]):
            bo.tell(x, l, y)
    for _ in range(2):
        out = bo.ask()
        bo.tell(out['x'], out['level'], float(oracles[out['level']](out['x'][None])[0]))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bo_state.json")
        bo.save(path)
        bo2 = bl.BayesOptMF.load(path, make, sp)
    a1, a2 = bo.ask(), bo2.ask()
    report_bool("L4 save/load: same data and spend, and the next decision is identical",
                all(np.array_equal(p, q) for p, q in zip(bo.X, bo2.X)) and bo.spent == bo2.spent
                and a1['level'] == a2['level'] and np.array_equal(a1['x'], a2['x']))

    # ---- L5. diverged runs
    nan_oracles = [oracles[0], lambda V: np.where(V[:, 0] > 0.85, np.nan, perdikaris_f2(V))]
    X5 = [X_init[0], np.vstack([X_init[1], [[0.9]]])]
    bo, hist = bl.run_bo_loop(make, sp, nan_oracles, PERD_COSTS, budget, X5, criterion='logei', seed=2,
                              transform=OutputTransform('none', cap=1.0), select_kw=LOOP_SELECT)
    n_nan = int(np.sum(~np.isfinite(bo.y[1])))
    _, flagged = bo.transform.capped(bo.y[1])
    report_bool(f"L5 diverged runs: {n_nan} NaN target output(s) kept raw, capped for the model, no fallback",
                n_nan >= 1 and int(flagged.sum()) == n_nan and not any('fallback' in r for r in hist))

    # ---- L6. fallback when the fit fails
    class Boom:
        def fit(self, X, y):
            raise RuntimeError("boom")
    bo = bl.BayesOptMF(lambda: Boom(), sp, PERD_COSTS, criterion='mf_logei', seed=0)
    for l in range(2):
        for x, y in zip(X_init[l], y_init[l]):
            bo.tell(x, l, y)
    out = bo.ask()
    report_bool(f"L6 failed fit: fallback recorded, random point at the cheapest level ({out['record'].get('fallback')})",
                'fallback' in out['record'] and out['level'] == 0 and 0 <= out['x'][0] <= 1)


def phase3_pool():
    """Pool mode (finite candidate set, stage P3): candidate_mask, bo_select over candidates, the loop."""
    print("\nPhase 3f: pool mode (finite candidate set), 1-D noisy Perdikaris, costs [1, 5]")
    seen = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    want = {'single': [[1, 1], [0, 1], [1, 0], [0, 0]], 'prefix': [[1, 1], [0, 1], [0, 0], [0, 0]]}
    report_bool("P1 candidate_mask: 'single' = unseen pairs; 'prefix'/'nested' = levels above every seen one",
                all(np.array_equal(bl.candidate_mask(seen, m), np.array(want['single' if m == 'single' else 'prefix'],
                                                                         bool)) for m in ('single', 'prefix', 'nested')))
    d, oracles, X_list, y_list, make = perdikaris_problem(N_list=(20, 8))
    model, _ = fit_quiet(make(), X_list, y_list)
    sp = SearchSpace.unit_cube(1)
    C = np.random.default_rng(5).random((300, 1))
    mask = np.ones((len(C), 2), dtype=bool)
    mask[:100, 1] = False                                        # some pairs already seen
    mask[200:, 0] = False
    for crit in bl.CRITERIA:
        sel = bl.bo_select(model, crit, PERD_COSTS, sp, X_list[1], rng=0, candidates=C, cand_mask=mask)
        run = acq.run_costs(PERD_COSTS, 'single')
        ok, best = True, (-np.inf, None)
        levels = range(2) if bl.CRITERIA[crit][1] else [1]
        for l in levels:                                         # brute force with the gradient path
            f, _ = bl._criterion(model, crit, l, sel['y_star'], True)
            v = np.where(mask[:, l], f(C)[0], -np.inf)
            i = int(np.argmax(v))
            c = v[i] - np.log(run[l]) if sel['scale'] == 'log' else v[i] / run[l]
            ok &= sel['index_best'][l] == i and np.isclose(sel['crit'][l], c, rtol=1e-12, atol=1e-12)
            if c > best[0]:
                best = (c, (i, l))
        report_bool(f"P2 {crit}: pool choice = brute-force argmax over the allowed pairs "
                    f"(candidate {sel['index']}, level {sel['level']})",
                    ok and (sel['index'], sel['level']) == best[1] and mask[sel['index'], sel['level']])
    none = bl.bo_select(model, 'mf_logei', PERD_COSTS, sp, X_list[1], rng=0, candidates=C,
                        cand_mask=np.zeros_like(mask))
    report_bool("P2 no pair left: bo_select returns None", none is None)

    # P3. closed pool loop in prefix mode: no repeated pair, promotions allowed, within budget
    d, oracles, X_init, y_init, make = perdikaris_problem(seed=1, N_list=(8, 3))
    C = np.random.default_rng(6).random((40, 1))
    budget = 60.0
    bo = bl.BayesOptMF(make, sp, PERD_COSTS, criterion='mf_logei', mode='prefix', budget=budget, seed=1,
                       candidates=C)
    for i in range(6):
        bo.tell(None, 0, float(oracles[0](C[i:i + 1])[0]), index=i)
    for i in range(3):                                           # the model needs 3 points per level
        bo.tell(None, 1, float(oracles[1](C[i:i + 1])[0]), cost=0.0, index=i)
    pairs, promos = [], 0
    while (out := bo.ask()) is not None:
        i, l = out['index'], out['level']
        pairs.append((i, l))
        promos += int(l == 1 and bo.cand_seen[i, 0])
        new = [k for k in range(l + 1) if not bo.cand_seen[i, k]]
        for k in new:
            bo.tell(None, k, float(oracles[k](C[i:i + 1])[0]), cost=PERD_COSTS[l] if k == l else 0.0, index=i)
    report_bool(f"P3 pool loop (prefix): {len(pairs)} evaluations, {promos} promotion(s), no repeated pair, "
                f"spent {bo.spent:g} <= {budget:g}, no fallback",
                len(set(pairs)) == len(pairs) and bo.spent <= budget + 1e-9
                and all(len(bo.X[k]) == bo.cand_seen[:, k].sum() for k in range(2))
                and not any('fallback' in r for r in bo.history))


def phase3_eta_bounds():
    """Which bandwidths hit their search box, and at which end (the 'eta at search bound' warnings)."""
    print("\nPhase 3d: bandwidths at their search bounds (10 designs each, BO settings)")
    for name, oracles, N_list, settings in (("park, L=1, N=20", [park91a], [20], {}),
                                            ("park, 2 levels non-linear, N=[30, 10]", [park91alc, park91a],
                                             [30, 10], dict(linear=False))):
        d = 4
        hits = {}
        for rep in range(10):
            X_list, y_list = noisy_design(d, oracles, N_list, seed=200 + rep)
            model, _ = fit_quiet(MF_RFF_bayes(d, seed=rep, m_min=100, **BAYES_BO, **settings), X_list, y_list)
            for l in range(model.L):
                lo_x, hi_x = -2 - np.log10(d), np.log10(5000) - np.log10(d)
                lo = [lo_x] * d + ([-2.0] if model.eta[l].size > d else [])
                hi = [hi_x] * d + ([np.log10(500.0)] if model.eta[l].size > d else [])
                le = np.log10(model.eta[l])
                for j, (v, a, b) in enumerate(zip(le, lo, hi)):
                    tol = 0.02 * (b - a)
                    key = (l, 'f' if j == d else f"x{j + 1}")
                    hits.setdefault(key, [0, 0])
                    hits[key][0] += v < a + tol
                    hits[key][1] += v > b - tol
        print(f"  {name}: (level, input): fits at the lower / upper bound, out of 10")
        print("    " + "  ".join(f"({l},{k}) {lo_}/{hi_}" for (l, k), (lo_, hi_) in sorted(hits.items())))


def phase3_plot():
    """
    Visual check on 1-D noisy Perdikaris (N = [20, 8]): the target-level model, then the log
    criteria per unit cost over x at each level, with the optimizer's maximum per level marked.
    Saves plots/bo/perdikaris_acquisitions.png.
    """
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from paths import PLOTS

    # Reference palette (dataviz skill): categorical slots 1-2, text and grid inks, light surface.
    LEVEL_COLORS = ['#257de0', '#f47230']            # level 0 (low fidelity), level 1 (target)
    INK, INK2, GRID = '#222222', '#666666', '#e7e7e7'

    d, oracles, X_list, y_list, make = perdikaris_problem(N_list=(20, 8))
    model, _ = fit_quiet(make(), X_list, y_list)
    sp = SearchSpace.unit_cube(1)
    x = np.linspace(0, 1, 2001)[:, None]
    run = acq.run_costs(PERD_COSTS, 'single')
    pred = model.predict(x, level='all')[1]
    mean, sd = pred['mean'].ravel(), np.sqrt(pred['var_epistemic'].ravel())

    rows = [('logei', 'log EI, target level only'), ('mf_logei', 'multi-fidelity log EI (augmented EI)')]
    fig, axes = plt.subplots(len(rows) + 1, 1, figsize=(9, 8.5), sharex=True)

    def style(ax, title, ylabel):
        ax.set_title(title, loc='left', fontsize=11, color=INK)
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)

    ax = axes[0]
    ax.fill_between(x[:, 0], mean - 2 * sd, mean + 2 * sd, color=LEVEL_COLORS[1], alpha=0.18, linewidth=0,
                    label='target model, mean +/- 2 sd (latent)')
    ax.plot(x[:, 0], mean, color=LEVEL_COLORS[1], linewidth=1.6, label='target model, mean')
    ax.plot(x[:, 0], perdikaris_f2(x), color=INK2, linewidth=1.2, linestyle='--', label='true target f_1')
    ax.plot(X_list[1][:, 0], y_list[1], 'o', color=LEVEL_COLORS[1], markersize=6, markeredgecolor='white',
            markeredgewidth=1.0, label='target observations (8)')
    lo, hi = ax.get_ylim()
    ax.plot(X_list[0][:, 0], np.full(len(X_list[0]), lo), '|', color=LEVEL_COLORS[0], markersize=10,
            markeredgewidth=1.5, label='level-0 inputs (20)')
    ax.set_ylim(lo - 0.45 * (hi - lo), hi)                 # empty strip below the data for the legend
    style(ax, 'Target-level model, noisy Perdikaris, non-nested design N = [20, 8]', 'y')
    ax.legend(fontsize=8, frameon=False, loc='lower center', ncol=3)

    for ax, (crit, title) in zip(axes[1:], rows):
        sel = bl.bo_select(model, crit, PERD_COSTS, sp, X_list[1], rng=0, **LOOP_SELECT)
        top = -np.inf
        for l in np.flatnonzero(np.isfinite(sel['crit'])):
            f, _ = bl._criterion(model, crit, l, sel['y_star'], True)
            v = f(x)[0] - np.log(run[l])
            top = max(top, v.max())
            ax.plot(x[:, 0], v, color=LEVEL_COLORS[l], linewidth=1.6)
            ax.plot(sel['X_best'][l][0], sel['crit'][l], 'o', color=LEVEL_COLORS[l], markersize=8,
                    markeredgecolor='white', markeredgewidth=1.5, zorder=5)
        ax.set_ylim(top - 30, top + 3)
        style(ax, f"{title}: chosen level {sel['level']}", 'log criterion - log cost')
    axes[-1].set_xlabel('x', color=INK2)
    handles = [plt.Line2D([], [], color=LEVEL_COLORS[l], linewidth=1.6, marker='o', markersize=7,
                          markeredgecolor='white', markeredgewidth=1.5) for l in range(2)]
    fig.legend(handles, [f"level 0, low fidelity (cost {run[0]:g})", f"level 1, target (cost {run[1]:g})"],
               loc='upper center', ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.959, "criterion panels: log criterion per unit cost over x; dots = optimizer maximum per level",
             ha='center', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.942))
    out_dir = os.path.join(PLOTS, "bo")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "perdikaris_acquisitions.png")
    fig.savefig(path, dpi=130, facecolor='white')
    plt.close(fig)
    print(f"\nPhase 3e: saved {path}")


def phase3():
    phase3_space()
    phase3_optimizer()
    phase3_loop()
    phase3_pool()
    phase3_eta_bounds()
    phase3_plot()


# =====================================================================
# Phase 4: benchmarks and baselines of the study
# =====================================================================
def phase4():
    from scipy.optimize import minimize
    from harness import test_functions as tf
    from harness.bo_baselines import random_search, hyperband
    from harness.bo_experiment import _on_grid_nan

    print("Phase 4a: optimization benchmarks (harness/test_functions.py)")
    known = {
        'perdikaris': (tf.perdikaris_f2, [[0.0619146896]]),
        'branin': (tf.branin_l2, [[(-np.pi + 5) / 15, 12.275 / 15], [(np.pi + 5) / 15, 2.275 / 15],
                                  [(9.42478 + 5) / 15, 2.475 / 15]]),
        'hartmann3': (tf.hartmann3_l1, [[0.114614, 0.555649, 0.852547]]),
        'hartmann6': (tf.hartmann6_l1, [[0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]]),
    }
    for name, (f, xs) in known.items():
        xs = np.array(xs)
        d = xs.shape[1]
        at = f(xs)
        U = qmc.Sobol(d, scramble=True, seed=0).random(4096)
        best = min(minimize(lambda u: f(u[None])[0], u0, bounds=[(0, 1)] * d, method='L-BFGS-B',
                            options={'ftol': 1e-15, 'gtol': 1e-12}).fun for u0 in U[np.argsort(f(U))[:20]])
        report_bool(f"P1 {name}: f at the known minimizer(s) {np.round(at, 6).tolist()} = F_STAR "
                    f"{tf.F_STAR[name]:.6f} (1e-5), multistart finds nothing lower ({best:.10f})",
                    np.all(np.abs(at - tf.F_STAR[name]) < 1e-5) and best >= tf.F_STAR[name] - 1e-9)

    print("\nPhase 4b: baselines (harness/bo_baselines.py) and the cost grid")
    f0 = lambda X: np.sum(X, axis=1)                         # deterministic oracles: ranking is checkable
    f1 = lambda X: np.sum((X - 0.3) ** 2, axis=1)
    rng = np.random.default_rng(0)
    recs = random_search(f1, f1, 0.0, 10.0, 95.0, rng.random((3, 2)), rng, 2, 1)
    report_bool(f"B1 random search: {len(recs)} target evaluations of cost 10 within budget 95, regret >= 0",
                len(recs) == 9 and recs[-1]['spent'] == 90.0 and all(r['regret'] >= 0 for r in recs))
    calls = []

    def logged(level, f):
        def g(X):
            calls.append((level, X[0].copy(), float(f(X)[0])))
            return f(X)
        return g
    recs = hyperband([logged(0, f0), logged(1, f1)], f1, 0.0, [1.0, 10.0], 13.0, np.random.default_rng(1), 2)
    lvl0 = [c for c in calls if c[0] == 0]
    lvl1 = [c for c in calls if c[0] == 1]
    promoted_ok = len(lvl0) == 3 and len(lvl1) == 1 and np.allclose(lvl1[0][1], min(lvl0, key=lambda c: c[2])[1])
    report_bool("B2 hyperband (L=2, eta=3): first bracket evaluates 3 configurations at level 0 and promotes the "
                "best one to level 1; spend 13 = budget", promoted_ok and recs[-1]['spent'] == 13.0)
    recs = hyperband([f0, f1], f1, 0.0, [1.0, 10.0], 200.0, np.random.default_rng(2), 2)
    report_bool(f"B2 hyperband within budget 200 (spent {recs[-1]['spent']:g}), both levels used",
                recs[-1]['spent'] <= 200.0 and {r['level'] for r in recs} == {0, 1})
    g = _on_grid_nan(np.array([50.0, 60.0, 80.0]), np.array([3.0, 2.0, 1.0]), np.array([0.0, 49.9, 50.0, 70.0, 100.0]))
    report_bool(f"B3 cost grid: NaN before the first record, then a step function ({g.tolist()})",
                np.isnan(g[:2]).all() and g[2:].tolist() == [3.0, 2.0, 1.0])


def phase5():
    import os
    import pickle
    from harness.bo_experiment import _settings_signature
    print("Phase 5: HPO benchmarks (harness/hpo_benchmarks.py) and the harness transform option")

    # S1: the output-transform option leaves the signature of the earlier studies unchanged
    args = ("p", 1, [1, 10], [4, 2], 50, {'nl': {'linear': False}}, ['logei'], ['random'], 0.05, 0, {}, True)
    old = repr((args[0], args[1], [1.0, 10.0], [4, 2], 50.0, [('nl', [('linear', False)])], ['logei'],
                ['random'], 0.05, 0, [], True))
    report_bool("S1 settings signature without a transform = the phase-4 format (finished studies resume)",
                _settings_signature(*args) == old
                and _settings_signature(*args, transform={'kind': 'log', 'cap': 1.0}) != old)

    try:
        import mfpbench.pd1.benchmarks as mb
        from harness.hpo_benchmarks import PD1Oracle, PD1_TASKS, pd1_max_epoch, data_root
    except ImportError as e:
        print(f"    SKIP  PD1 checks: {e} (pip install \"mf-prior-bench[pd1]\")")
        return
    rng = np.random.default_rng(0)
    for task in PD1_TASKS:
        E = pd1_max_epoch(task)
        o = PD1Oracle(task, E)
        if not os.path.exists(o.surrogate_path):
            print(f"    SKIP  {task}: no surrogate at {o.surrogate_path}")
            continue
        B = getattr(mb, PD1_TASKS[task][0])(datadir=os.path.join(data_root(), 'pd1'))
        U = rng.random((5, 4))
        ref = []
        for c in o.space.configs(U):
            c['opt_momentum'] = 1.0 - c.pop('one_minus_momentum')
            ref.append(B.query(c, at=E).as_dict()['valid_error_rate'])
        report(f"H1 {task}: oracle = mf-prior-bench query (5 configurations)", np.max(np.abs(o(U) - ref)), 1e-12)
        o2 = pickle.loads(pickle.dumps(o))
        report_bool(f"H2 {task}: the pickled oracle holds no model and gives the same values",
                    len(pickle.dumps(o)) < 100_000 and np.array_equal(o2(U), o(U)))

    task = next(iter(PD1_TASKS))
    o = PD1Oracle(task, pd1_max_epoch(task))
    hp = mb.__dict__[PD1_TASKS[task][0]]._create_space()['opt_momentum']
    j = o.space.names.index('one_minus_momentum')
    ends = o.space.from_unit(np.array([[0.5] * 4, [0.5] * 4]) + np.eye(4)[j] * np.array([[-0.5], [0.5]]))[:, j]
    report_bool(f"H3 momentum coordinate: unit 0 / 1 -> opt_momentum {1 - ends[0]:.6g} / {1 - ends[1]:.6g} "
                f"= the package's upper / lower bound", np.allclose(1 - ends, [hp.upper, hp.lower]))


def phase6():
    """BoTorch GP baselines (harness/bo_gp.py) on a small two-level problem."""
    print("Phase 6: BoTorch GP baselines (harness/bo_gp.py)")
    try:
        import botorch  # noqa: F401
    except ImportError as e:
        print(f"    SKIP  GP baselines: {e} (pip install botorch)")
        return
    from harness.bo_gp import run_gp_loop
    from harness.test_functions import F_STAR, branin_l1, branin_l2
    d, costs, budget = 2, [0.1, 1.0], 6.5            # 1.7 to spend: a few decisions
    f_T, fs = branin_l2, F_STAR['branin']
    rng0 = np.random.default_rng(0)
    X0, X1 = rng0.random((8, d)), rng0.random((4, d))
    Xt = rng0.random((64, d))

    def noisy(fs_, sd):
        r = np.random.default_rng([1, 1])
        return [lambda X, f=f, s=s: f(X) + s * r.standard_normal(len(np.atleast_2d(X))) for f, s in zip(fs_, sd)]

    t0 = time.perf_counter()
    for kind, orc, c, Xi in (('logei', [f_T], [1.0], [X1]), ('mf_logei', [branin_l1, f_T], costs, [X0, X1])):
        yi = [o(X) for o, X in zip(noisy([branin_l1, f_T][-len(orc):], [1.0] * len(orc)), Xi)]
        runs = [run_gp_loop(kind, d, noisy(orc, [1.0] * len(orc)), c, budget, Xi, yi, f_T, fs,
                            X_test=Xt, y_test=f_T(Xt), seed=3) for _ in range(2)]
        r = runs[0]
        n_dec = len(r['levels'])
        report_bool(f"B1 {kind}: records consistent ({n_dec} decisions, spent {r['spent'][0]:.1f} -> "
                    f"{r['spent'][-1]:.1f} <= {budget}, {r['n_fallback']} fallback(s))",
                    len(r['spent']) == n_dec + 1 and np.all(np.diff(r['spent']) > 0)
                    and r['spent'][-1] <= budget + 1e-9 and r['n_fallback'] == 0
                    and np.all(np.isfinite(r['regret_in'])) and np.all(np.isfinite(r['rmse'])))
        report_bool(f"B2 {kind}: every regret >= 0 against the known minimum "
                    f"(final regret_in {r['regret_in'][-1]:.3g}, regret_gl {r['regret_gl'][-1]:.3g})",
                    np.all(r['regret_in'] >= -1e-9) and np.all(r['regret_gl'] >= -1e-9))
        levels_ok = set(r['levels'].tolist()) <= ({0} if kind == 'logei' else {0, 1})
        report_bool(f"B3 {kind}: levels chosen {np.bincount(r['levels'], minlength=len(c)).tolist()} are valid", levels_ok)
        report_bool(f"B4 {kind}: same seed -> identical records",
                    all(np.array_equal(runs[0][k], runs[1][k], equal_nan=True)
                        for k in ('spent', 'regret_in', 'regret_gl', 'rmse', 'levels')))
    print(f"    ({time.perf_counter() - t0:.0f} s)")


def phase7():
    """
    Augmented EI (acquisition.mf_ei) on the phase-1 designs:
      E1. MF-LogEI at every level equals an independent recomputation of log EI + log alpha_1 + log alpha_2
          from the draws (alpha_1 = 1 at the target).
    """
    print("Phase 7: augmented EI against an independent recomputation")
    for k, (name, (d, oracles, N_list, settings)) in enumerate(PROBLEMS.items()):
        X_list, y_list = noisy_design(d, oracles, N_list, seed=k)
        model, _ = fit_quiet(MF_RFF_bayes(d, seed=k, **BAYES_BO, **settings), X_list, y_list)
        X = check_points(d, seed=k)
        T = model.L - 1
        ys, _ = acq.incumbent(model, X_list[T])
        print(f"\n{name}")
        mo = model.trajectory_moments_grad(X, level=T)
        lei = acq.ei_target(model, X, ys, log=True, mo=mo)[0]
        fin = lei > acq.LOG_FLOOR
        Bt = mo['Z'][T] - mo['Z'][T].mean(axis=1, keepdims=True)
        for l in range(model.L):
            Bl = mo['Z'][l] - mo['Z'][l].mean(axis=1, keepdims=True)
            vl = np.mean(Bl ** 2, axis=1)
            sn2 = np.mean(model.sig2_draws[l])
            la2 = np.log(1.0 - np.sqrt(sn2 / (vl + sn2)))
            la1 = (np.zeros(len(X)) if l == T else
                   np.log(np.abs(np.mean(Bt * Bl, axis=1)) / np.sqrt(np.mean(Bt ** 2, axis=1) * vl)))
            full = acq.mf_ei(model, X, l, ys, mo=mo)[0]
            report(f"E1 level {l}: MF-LogEI = log EI + log a1 + log a2 (absolute)",
                   float(np.max(np.abs(full - (lei + la1 + la2))[fin])), 1e-10)


def phase8():
    """
    Replay harness (harness/replay.py, stage P3) on synthetic learning curves (no LCBench needed):
      Q1. exact lookups: Curves.value(i, l) = val[i, epochs[l]]; a record's regret and test error.
      Q2. MF-RFF pool loop (prefix, promotions restart): spent = initial cost + sum of cost[level] over
          the decisions; no repeated pair and no pair below an observed level; data = stored values.
      Q3. random search: target evaluations only, no repeats, best-observed recommendation.
      Q4. Hyperband: the first brackets follow n_s = ceil((s_max + 1) / (s + 1) eta^s) and keep the best
          1/eta; spent = sum of rung epochs <= budget.
      Q5. pool MFKG: the discrete KG against its two-line closed form and Monte Carlo; MF-RFF KG
          inputs (a = -mean_T, Var y = draws + noise); MF-RFF MFKG and GP MFKG loops (accounting as
          Q2); the GP's exact pool KG against Monte Carlo over BoTorch's fantasized models.
      Q6. BOHB and DEHB on rungs {2, 6, 17, 51}: bracket schedule, spent = sum of rung epochs <= budget,
          no pair below an observed rung (skips DEHB without the package).
      Q7. L = 3 (stage P5): prefix records and restart cost with epochs {5, 17, 51}; lcbench_bo's L = 3
          design (the L = 2 design's full curves, disjoint levels); an MF-RFF loop with alpha_1^2
          (accounting as Q2).
      Q8. TaskSet (stage P6, harness/taskset.py) on synthetic arrays: unit coordinates, capping at the
          initial loss, the eligibility rule, load(); an alpha_1^2 loop on capped loss curves with
          levels {5, 50} (accounting as Q2).
    """
    from harness.replay import Curves, run_rff, run_gp, random_search, hyperband, _init_cost, _prefix_observe
    print("Phase 8: replay harness on synthetic learning curves")
    rng = np.random.default_rng(0)
    n, d, E = 120, 3, 51
    U = rng.random((n, d))
    final = 0.1 + 0.3 * np.sum((U - 0.4) ** 2, axis=1) + 0.01 * rng.standard_normal(n) ** 2
    tau = 2.0 + 10.0 * U[:, 0]
    e = np.arange(E + 1)
    val = final[:, None] + (0.9 - final[:, None]) * np.exp(-e[None, :] / tau[:, None])
    test = val + 0.005
    C = Curves(U, val, test, [5, 51])

    i = 7
    rec = C.record(100.0, i)
    report_bool("Q1 lookups: value = val[i, epoch]; record regret = val_final - pool min, test = test_final",
                C.value(i, 0) == val[i, 5] and C.value(i, 1) == val[i, 51] and C.best == val[:, 51].min()
                and rec['regret'] == val[i, 51] - val[:, 51].min() and rec['test'] == test[i, 51])
    seen, told = np.zeros((n, 2), dtype=bool), []

    def tell(j, k, y, cost):
        told.append((j, k, y, cost))
        seen[j, k] = True
    _prefix_observe(i, 0, seen, C, tell)
    _prefix_observe(i, 1, seen, C, tell)                         # promotion: restarts, charged in full
    _prefix_observe(8, 1, seen, C, tell)                         # fresh at the target: both levels, one charge
    report_bool(f"Q1 prefix observations: promotion records only the new level at the full cost; a fresh "
                f"target run records levels 0, 1 at cost[1] once ({[(j, k, float(c)) for j, k, _, c in told]})",
                told == [(i, 0, val[i, 5], 5.0), (i, 1, val[i, 51], 51.0), (8, 0, val[8, 5], 0.0),
                         (8, 1, val[8, 51], 51.0)])

    def accounting(name, info, init, recs, budget, C=C):
        nl = len(C.costs)
        seen = np.zeros((n, nl), dtype=bool)
        for l, idx in init.items():
            for j in idx:
                seen[j, :l + 1] = True
        ok, promos = True, 0
        for j, l in info['chosen']:
            ok &= not seen[j, l:].any()                          # above every observed level
            promos += int(seen[j].any())
            seen[j, :l + 1] = True
        expect = _init_cost(C, init) + sum(C.costs[l] for _, l in info['chosen'])
        report_bool(f"{name}: {len(info['chosen'])} decisions, levels {np.bincount(info['levels'], minlength=nl).tolist()}, "
                    f"promotions {promos}; "
                    f"spent {info['spent']:g} = initial + sum of cost[level] ({expect:g}) <= {budget:g}; "
                    f"no repeated or lower pair; {info['n_fallback']} fallback(s)",
                    ok and np.isclose(info['spent'], expect) and info['spent'] <= budget + 1e-9
                    and info['n_fallback'] == 0 and np.isfinite(recs[-1]['regret']))

    perm = rng.permutation(n)
    init = {1: perm[:3], 0: perm[3:15]}
    budget = _init_cost(C, init) + 2 * 51 + 6 * 5
    mk = lambda: MF_RFF_bayes(d, linear=True, seed=0, n_jobs=1, m_min=50, bandwidth_prior='gamma',
                              **{**BAYES_BO, 'n_samples': 100, 'n_restarts': 2})
    recs, info = run_rff(C, init, budget, mk, dict(kind='log', cap=1.0), seed=0)
    accounting("Q2 MF-RFF MF-LogEI", info, init, recs, budget)

    # ---- Q7. L = 3 (stage P5): epochs {5, 17, 51}, prefix records, restart costs, alpha_1^2 arm
    C3 = Curves(U, val, test, [5, 17, 51])
    seen3, told3 = np.zeros((n, 3), dtype=bool), []

    def tell3(j, k, y, cost):
        told3.append((j, k, y, cost))
        seen3[j, k] = True
    _prefix_observe(i, 1, seen3, C3, tell3)                      # epoch 17: levels 0, 1 at cost 17 once
    _prefix_observe(i, 2, seen3, C3, tell3)                      # promotion 17 -> 51: restarts, charged 51
    report_bool(f"Q7 L = 3 prefix observations: an epoch-17 run records levels 0, 1 at cost 17; its promotion "
                f"records level 2 only at cost 51 ({[(j, k, float(c)) for j, k, _, c in told3]})",
                told3 == [(i, 0, val[i, 5], 0.0), (i, 1, val[i, 17], 17.0), (i, 2, val[i, 51], 51.0)])
    from bo_experiments.lcbench_bo import design, N_FULL, N_MID3, N_LOW3, N_LOW, N_SF
    d2, sf2 = design(3, 1, 2000)
    d3, sf3 = design(3, 1, 2000, L=3)
    all3 = np.concatenate([d3[2], d3[1], d3[0]])
    report_bool(f"Q7 L = 3 design: the L = 2 design's {N_FULL} full curves, then {N_MID3} at epoch 17 and "
                f"{N_LOW3} at epoch 5, disjoint; cost {_init_cost(C3, d3):g} vs L = 2 {_init_cost(C, d2):g}",
                np.array_equal(d3[2], d2[1]) and np.array_equal(sf3, sf2) and len(d3[1]) == N_MID3
                and len(d3[0]) == N_LOW3 and len(np.unique(all3)) == len(all3)
                and len(d2[0]) == N_LOW and len(sf2) == N_SF)
    init3 = {2: perm[:3], 1: perm[3:7], 0: perm[7:15]}
    budget3 = _init_cost(C3, init3) + 2 * 51 + 2 * 17 + 4 * 5
    mk3 = lambda: MF_RFF_bayes(d, linear=True, seed=0, n_jobs=1, m_min=50, bandwidth_prior='gamma',
                               **{**BAYES_BO, 'n_samples': 100, 'n_restarts': 2})
    recs, info = run_rff(C3, init3, budget3, mk3, dict(kind='log', cap=1.0), seed=0,
                         select_kw={'alpha1_power': 2.0})
    accounting("Q7 MF-RFF MF-LogEI, L = 3, alpha_1^2", info, init3, recs, budget3, C=C3)

    # ---- Q8. TaskSet (stage P6, harness/taskset.py) on synthetic arrays: unit coordinates, capping,
    # eligibility, load(), and an alpha_1^2 loop on capped loss curves with levels {5, 50}
    import tempfile
    from harness import taskset as ts
    hp = {f"c{k}": [dict(learning_rate=10.0 ** -k, beta1=1 - 10.0 ** -(k + 1), beta2=1 - 10.0 ** -(k + 2),
                         epsilon=10.0 ** (k - 8), l1=10.0 ** -(2 * k), l2=10.0 ** -k, linear_decay=1e-7 * (k + 1),
                         exponential_decay=1e-6 * (k + 1)), 'adam8p_wide_grid'] for k in range(4)}
    Uts = ts.unit_coords(hp, [f"c{k}" for k in (2, 0, 3, 1)])
    report_bool("Q8 TaskSet unit coordinates: log10 (1 - beta for the betas), min-max scaled per column",
                np.allclose(Uts[:, 0], [1 / 3, 1, 0, 2 / 3]) and np.allclose(Uts[:, 1], [1 / 3, 1, 0, 2 / 3])
                and np.allclose(Uts[:, 3], [2 / 3, 0, 1, 1 / 3]) and Uts.min() == 0 and Uts.max() == 1)
    cap_in = np.array([[3.0, np.nan, np.inf, 7.0, -np.inf, 4.9]])
    report_bool("Q8 TaskSet capping: NaN, +-inf and losses above the initial loss -> the initial loss",
                np.array_equal(ts.capped(cap_in, 5.0), [[3.0, 5.0, 5.0, 5.0, 5.0, 4.9]]))
    m_ts, T = 200, ts.FINAL + 1
    good = np.full((m_ts, T), 2.0)
    good[:, 0] = 2.0 + 0.01 * rng.standard_normal(m_ts)
    good[:, ts.FINAL] = 2.5                                    # diverged above the initial loss: capped
    good[:12, ts.FINAL] = 1.7                                  # 12 / 200 = 0.06 below 0.9 x initial
    few = good.copy()
    few[10:12, ts.FINAL] = 1.9                                 # 10 / 200 = 0.05 ... and 9 / 200 below
    few[9, ts.FINAL] = np.nan
    neg = good.copy()
    neg[3, 20] = -0.1
    e_ok, e_few, e_neg = ts.eligible(good, good), ts.eligible(few, few), ts.eligible(good, neg)
    report_bool(f"Q8 TaskSet eligibility: share 0.06 passes ({e_ok[2]:.3f}), 0.045 fails ({e_few[2]:.3f}), a "
                f"negative test loss fails ({e_neg[1]})",
                e_ok[0] and np.isclose(e_ok[2], 0.06) and not e_few[0] and np.isclose(e_few[2], 0.045)
                and not e_neg[0] and 'non-positive' in e_neg[1])
    with tempfile.TemporaryDirectory() as tmp:
        V = np.stack([good + 0.01 * s for s in range(5)], axis=1)          # (m, 5 seeds, T)
        V[0, 1, ts.FINAL] = np.nan
        np.savez_compressed(pathlib.Path(tmp) / "toy.npz", U=rng.random((m_ts, 8)),
                            val=V.astype(np.float32), test=(V + 0.1).astype(np.float32))
        z = ts.load("toy", out=tmp)
        V32 = V.astype(np.float32).astype(float)
        iv = float(np.nanmedian(V32[:, 0, 0]))
        report_bool("Q8 TaskSet load: seed 0 capped at its initial loss, best = min final, seed means capped",
                    np.array_equal(z['val'], ts.capped(V32[:, 0], iv)) and z['init'] == iv
                    and z['best'] == ts.capped(V32[:, 0], iv)[:, ts.FINAL].min()
                    and np.allclose(z['val_mean'], ts.capped(V32, iv).mean(axis=1))
                    and np.isclose(z['val_mean'][0, ts.FINAL], np.mean([1.7, iv, 1.72, 1.73, 1.74]), atol=1e-6))
    # capped loss curves with blow-ups, levels {5, 50} as in P6
    final_l = 0.5 + 2.0 * np.sum((U - 0.4) ** 2, axis=1)
    curve = final_l[:, None] + (3.0 - final_l[:, None]) * np.exp(-np.arange(T)[None, :] / tau[:, None])
    curve[U[:, 1] > 0.85, 10:] = np.inf                                   # diverged runs
    curve = ts.capped(curve, 3.0)
    Cts = Curves(U, curve, curve + 0.05, [ts.LOW, ts.FINAL])
    init_ts = {1: perm[:3], 0: perm[3:15]}
    budget_ts = _init_cost(Cts, init_ts) + 2 * 50 + 6 * 5
    recs, info = run_rff(Cts, init_ts, budget_ts, mk, dict(kind='log', cap=3.0), seed=0,
                         select_kw={'alpha1_power': 2.0})
    accounting("Q8 TaskSet-like capped curves, levels {5, 50}, alpha_1^2", info, init_ts, recs, budget_ts, C=Cts)

    recs, info = random_search(C, perm[:4], 10 * 51, np.random.default_rng(1))
    reg = [r['regret'] for r in recs]
    idx = [r['index'] for r in recs]
    report_bool(f"Q3 random search: {len(recs)} target evaluations, spent {info['spent']:g}, regret non-increasing",
                len(recs) == 10 and info['spent'] == 510 and all(a >= b for a, b in zip(reg, reg[1:]))
                and recs[0]['index'] == perm[0])

    recs, info = hyperband(C, 500, np.random.default_rng(2), [5, 51])
    lv = [r['level'] for r in recs]
    cost = sum([5, 51][l] for l in lv)
    report_bool(f"Q4 Hyperband {{5, 51}}: first brackets levels {lv[:6]} (3 at 5 epochs, best 1 promoted; "
                f"then 2 at 51), spent {info['spent']:g} = sum of rungs ({cost}) <= 500",
                lv[:6] == [0, 0, 0, 1, 1, 1] and info['spent'] == cost <= 500)
    recs, info = hyperband(C, 1530, np.random.default_rng(2), [2, 6, 17, 51])
    lv = [r['level'] for r in recs]
    report_bool(f"Q4 Hyperband {{2, 6, 17, 51}}: first bracket 27 -> 9 -> 3 -> 1, spent {info['spent']:g} <= 1530",
                lv[:40] == [0] * 27 + [1] * 9 + [2] * 3 + [3] and info['spent'] <= 1530
                and info['spent'] == sum([2, 6, 17, 51][l] for l in lv))

    # ---- Q5. pool MFKG
    from harness.replay import discrete_kg, rff_kg_inputs, run_rff_mfkg, bohb, _f
    kr = np.random.default_rng(3)
    Zmc = kr.standard_normal(400_000)
    errs = []
    for t in range(6):
        m = int(kr.integers(2, 30))
        a = kr.normal(size=m) * [0.01, 1.0][t % 2]
        Bk = kr.normal(size=(m, 2)) * [0.1, 1.0, 3.0][t % 3]
        if t % 3 == 0:
            Bk[:m // 2, 0] = Bk[0, 0]                        # tied slopes
        kg = discrete_kg(a, Bk)
        mc = np.array([np.mean(np.max(a[:, None] + Bk[:, j:j + 1] * Zmc[None, :], axis=0)) - a.max()
                       for j in range(2)])
        se = np.array([np.std(np.max(a[:, None] + Bk[:, j:j + 1] * Zmc[None, :], axis=0)) for j in range(2)])
        errs.append(np.max(np.abs(kg - mc) / (se / np.sqrt(len(Zmc)))))
    two = discrete_kg(np.array([0.0, -0.5]), np.array([[0.2], [1.0]]))[0]
    report_bool(f"Q5 discrete KG: closed form for two lines ({two:.12f}); vs 4e5-draw Monte Carlo within "
                f"{max(errs):.1f} standard errors (6 problems, tied slopes included)",
                abs(two - 0.8 * _f(-0.5 / 0.8)) < 1e-14 and max(errs) < 4.5)

    model, _ = fit_quiet(mk(), [U[init[0]], U[init[1]]],
                         [np.log(val[init[0], 5]), np.log(val[init[1], 51])])
    a, cov_var = rff_kg_inputs(model, U)
    mean_T = model.mean_var_grad(U, level=1)[0]
    Cv, vv = cov_var(1, np.arange(n))
    report_bool("Q5 MF-RFF KG inputs: a = -mean_T (mean_var_grad); Var y_T = diag Cov of the draws + noise",
                np.allclose(a, -mean_T, rtol=0, atol=1e-12)
                and np.allclose(vv, -np.diag(Cv) + np.mean(model.sig2_draws[1]), rtol=1e-12, atol=0))
    from harness.replay import rff_pool_mean
    m1, _ = fit_quiet(MF_RFF_bayes(d, seed=0, n_jobs=1, m_min=50, **{**BAYES_BO, 'n_samples': 100, 'n_restarts': 2}),
                      [U[init[1]]], [np.log(val[init[1], 51])])
    report_bool("Q5 pool-wide recommendation: rff_pool_mean = predict's target mean (L = 1 and L = 2)",
                np.allclose(rff_pool_mean(model, U), model.predict(U, level=1)[0].ravel(), rtol=0, atol=1e-12)
                and np.allclose(rff_pool_mean(m1, U), m1.predict(U, level=0)[0].ravel(), rtol=0, atol=1e-12))
    recs, info = run_rff_mfkg(C, init, budget, mk, dict(kind='log', cap=1.0), seed=0)
    accounting("Q5 MF-RFF MFKG", info, init, recs, budget)
    recs_ei, _ = run_rff(C, init, budget, mk, dict(kind='log', cap=1.0), seed=0)
    report_bool("Q5 model-arm records carry the pool-wide recommendation (regret_pool, test_pool, index_pool), "
                "finite once a model exists",
                all({'regret_pool', 'test_pool', 'index_pool'} <= set(r) for r in recs + recs_ei)
                and all(np.isfinite(r['regret_pool']) for r in recs + recs_ei))

    # ---- Q6. BOHB and DEHB
    def rung_check(name, recs, info, rungs, budget_):
        seen_r = np.zeros((n, len(rungs)), dtype=bool)
        ok = True
        for j, r in info['chosen']:
            ok &= not seen_r[j, r:].any()
            seen_r[j, r] = True
        lv = [r['level'] for r in recs]
        return ok, lv, np.isclose(info['spent'], sum(rungs[l] for l in lv)) and info['spent'] <= budget_ + 1e-9
    rungs4 = [2, 6, 17, 51]
    recs, info = bohb(C, 1530, np.random.default_rng(4), rungs4)
    ok, lv, cost_ok = rung_check("bohb", recs, info, rungs4, 1530)
    report_bool(f"Q6 BOHB: {len(recs)} evaluations, first bracket 27 -> 9 -> 3 -> 1, spent {info['spent']:g} = "
                f"sum of rungs <= 1530, no pair below an observed rung, {info['n_model']} model-based proposals",
                ok and cost_ok and lv[:40] == [0] * 27 + [1] * 9 + [2] * 3 + [3] and info['n_model'] > 0)
    try:
        from harness.replay import dehb
        import dehb as _dehb_pkg  # noqa: F401
    except ImportError:
        print("    SKIP  Q6 DEHB (dehb not installed)")
    else:
        recs, info = dehb(C, 1530, rungs4, seed=4)
        ok, lv, cost_ok = rung_check("dehb", recs, info, rungs4, 1530)
        report_bool(f"Q6 DEHB: {len(recs)} evaluations, rung counts {np.bincount(lv, minlength=4).tolist()}, "
                    f"spent {info['spent']:g} = sum of rungs <= 1530, no pair below an observed rung, "
                    f"mean mapping distance {info['mean_map_dist']:.3f}",
                    ok and cost_ok and lv[:27] == [0] * 27 and len(recs) > 40)

    try:
        import botorch  # noqa: F401
    except ImportError:
        print("    SKIP  Q5 GP MFKG (BoTorch not installed)")
        return
    # GP MFKG: the exact pool KG against BoTorch's own fantasies (Monte Carlo over fantasized models)
    import torch
    from botorch.models import SingleTaskMultiFidelityGP
    from botorch.models.transforms import Standardize
    from botorch.sampling import SobolQMCNormalSampler
    from harness.bo_gp import _fit
    dt = torch.double
    Xtr = np.vstack([np.column_stack([U[init[0]], np.full(len(init[0]), 5 / 51)]),
                     np.column_stack([U[init[1]], np.ones(len(init[1]))])])
    Ytr = -np.log(np.concatenate([val[init[0], 5], val[init[1], 51]]))
    torch.manual_seed(0)
    gp = SingleTaskMultiFidelityGP(torch.as_tensor(Xtr, dtype=dt), torch.as_tensor(Ytr, dtype=dt)[:, None],
                                   iteration_fidelity=d, outcome_transform=Standardize(m=1))
    _fit(gp)
    gp.eval()
    PT = torch.cat([torch.as_tensor(U, dtype=dt), torch.ones(n, 1, dtype=dt)], dim=1)
    noise = float(gp.likelihood.noise.mean()) * float(gp.outcome_transform.stdvs.squeeze()) ** 2
    worst = 0.0
    for j, s in [(int(perm[40]), 5 / 51), (int(perm[41]), 1.0), (int(perm[42]), 5 / 51)]:
        xc = torch.cat([torch.as_tensor(U[j:j + 1], dtype=dt), torch.full((1, 1), s, dtype=dt)], dim=1)
        with torch.no_grad():
            post = gp.posterior(torch.cat([PT, xc]))
            cov = post.distribution.covariance_matrix.numpy()
            a_gp = post.mean.ravel().numpy()[:n]
            kg = discrete_kg(a_gp, cov[:n, n:] / np.sqrt(cov[n, n] + noise))[0]
            fm = gp.fantasize(xc, SobolQMCNormalSampler(sample_shape=torch.Size([4096]), seed=0))
            mf = fm.posterior(PT).mean.squeeze(-1).numpy()           # (4096, n)
        mc = float(np.mean(mf.max(axis=1)) - a_gp.max())
        se = float(np.std(mf.max(axis=1)) / np.sqrt(len(mf)))
        worst = max(worst, abs(kg - mc) / max(se, 1e-12))
        print(f"      candidate {j} at s = {s:.3f}: exact KG {kg:.6f}, BoTorch fantasies {mc:.6f} (se {se:.1e})")
    report_bool(f"Q5 GP MFKG: exact pool KG = Monte Carlo KG from BoTorch's fantasize, within {worst:.1f} "
                "standard errors (3 candidates)", worst < 4.5)
    recs, info = run_gp('mfkg', C, init, budget, dict(kind='log', cap=1.0), seed=0)
    accounting("Q5 GP MFKG", info, init, recs, budget)


PHASES = {'1': phase1, '2': phase2, '3': phase3, '4': phase4, '5': phase5, '6': phase6, '7': phase7,
          '8': phase8}

if __name__ == "__main__":
    chosen = [a for a in sys.argv[1:] if a in PHASES] or list(PHASES)
    if {'6', '8'} & set(chosen):
        try:                     # Windows: torch's DLLs fail to load once the model's BLAS has run
            import torch  # noqa: F401
        except ImportError:
            pass
    for p in chosen:
        PHASES[p]()
        print()
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"Gate, phase(s) {', '.join(chosen)}: {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed"
          + ("" if n_fail == 0 else f"; FAILED: {[n for n, ok in RESULTS if not ok]}"))
    sys.exit(1 if n_fail else 0)
