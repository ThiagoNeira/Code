# lcbench_fidelity.py
"""
Stage P1 of the testing roadmap (bo/CLAUDE.md): fidelity choice on LCBench (harness/lcbench.py).
No model is fitted here.

The objective is the validation balanced error (1 - balanced accuracy) after the final epoch
(curve index 51). For each dataset and each candidate low-fidelity epoch e, it measures how well
the error after e epochs ranks the configurations by their final error:
  - rho_all : Spearman correlation over all 2000 configurations;
  - rho_top : Spearman correlation among the best 10% by final error (200 configurations), the
              region BO works in (the same statistic as the PD1 fidelity sweep);
  - overlap : the share of the final best 10% that are also in the best 10% at epoch e;
  - cost    : the median over configurations of time[e] / time[51], the cost ratio of a prefix.
It also reports per dataset what bears on the objective:
  - best final error, the 10% quantile and their gap (a tiny gap means the top is saturated);
  - the number of zero final errors (the log transform needs a floor there);
  - the share of configurations stuck near chance, 1 - 1/K.

Run from Python/:
    python -m bo_experiments.lcbench_fidelity [--convert]
--convert rebuilds Data/lcbench/*.npz from the raw JSON first (also done when none exist).
Output: a table on stdout, Data/lcbench/fidelity.json and plots/lcbench/fidelity.png.
fidelity.json also stores the dataset groups used by stages P2-P4: 'informative' (rho_top at
epoch 5 >= 0.3) and 'uninformative' (the rest).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/, so a plain `python <file>` also works
import argparse
import json

import numpy as np
from scipy.stats import spearmanr

from harness import lcbench as lc
from paths import DATA, PLOTS

EPOCHS = [1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 20, 25, 34, 51]
TOP = 0.10                         # the 'best configurations' share
NEAR_CHANCE = 0.01                 # final error within this of 1 - 1/K counts as stuck at chance
GROUP_EPOCH, GROUP_RHO = 5, 0.3    # 'informative' datasets: rho_top at epoch 5 >= 0.3


def _spearman(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def analyse(name):
    ds = lc.load(name)
    err = lc.balanced_error(ds, "val")
    y = err[:, lc.FINAL]
    n = len(y)
    k = int(round(TOP * n))
    top = np.argsort(y, kind="stable")[:k]
    t_final = ds["time"][:, lc.FINAL].astype(float)
    rows = {}
    for e in EPOCHS:
        x = err[:, e]
        top_e = np.argsort(x, kind="stable")[:k]
        rows[e] = dict(rho_all=_spearman(x, y), rho_top=_spearman(x[top], y[top]),
                       overlap=len(np.intersect1d(top, top_e)) / k,
                       cost=float(np.median(ds["time"][:, e] / t_final)))
    chance = 1.0 - 1.0 / ds["classes"]
    q10 = float(np.quantile(y, TOP))
    info = dict(classes=ds["classes"], instances=ds["instances"], best=float(y.min()), q10=q10,
                gap=q10 - float(y.min()), zeros=int(np.sum(y <= 0)),
                stuck=float(np.mean(y >= chance - NEAR_CHANCE)),
                median_full_time_s=float(np.median(t_final)))
    return rows, info


def summarize(res):
    names = list(res)
    print(f"\nMedian [25%, 75%] over {len(names)} datasets; top = best {TOP:.0%} by final validation balanced error")
    print("  epoch   cost      rho_all              rho_top              overlap")
    summary = {}
    for e in EPOCHS:
        s = {}
        for m in ("cost", "rho_all", "rho_top", "overlap"):
            v = np.array([res[nm]["rows"][e][m] for nm in names], float)
            s[m] = [float(np.nanquantile(v, q)) for q in (0.5, 0.25, 0.75)]
        summary[e] = s
        f = lambda m: f"{s[m][0]:5.2f} [{s[m][1]:4.2f}, {s[m][2]:4.2f}]"
        print(f"  {e:5d}  {s['cost'][0]:5.3f}   {f('rho_all')}   {f('rho_top')}   {f('overlap')}")
    show = [3, 5, 10, 17]
    print("\nPer dataset: rho_top at epochs " + ", ".join(map(str, show))
          + "; best and 10%-quantile final error, their gap, zero errors, share stuck at chance")
    print(f"  {'dataset':38s} {'K':>3s} " + " ".join(f"e={e:<3d}" for e in show)
          + "    best     q10      gap   zeros stuck")
    for nm in sorted(names, key=lambda s: res[s]["rows"][5]["rho_top"]):
        r, i = res[nm]["rows"], res[nm]["info"]
        print(f"  {nm[:38]:38s} {i['classes']:3d} " + " ".join(f"{r[e]['rho_top']:5.2f}" for e in show)
              + f"   {i['best']:.4f}  {i['q10']:.4f}  {i['gap']:.4f}  {i['zeros']:4d}  {i['stuck']:.2f}")
    return summary


def plot(res, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    accent, ref = "#2a6fdb", "#9aa0a6"
    panels = [("rho_all", "Spearman, all configurations"),
              ("rho_top", f"Spearman, best {TOP:.0%}"),
              ("overlap", f"Overlap of the best {TOP:.0%}")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, constrained_layout=True)
    for ax, (m, title) in zip(axes, panels):
        for nm in res:
            ax.plot(EPOCHS, [res[nm]["rows"][e][m] for e in EPOCHS], color=ref, lw=0.8, alpha=0.45)
        med = [summary[e][m][0] for e in EPOCHS]
        lo = [summary[e][m][1] for e in EPOCHS]
        hi = [summary[e][m][2] for e in EPOCHS]
        ax.fill_between(EPOCHS, lo, hi, color=accent, alpha=0.18, lw=0)
        ax.plot(EPOCHS, med, color=accent, lw=2, marker="o", ms=4, label="median, IQR over datasets")
        ax.axvline(5, color="#5f6368", lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 51])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "51"])
        ax.set_ylim(-0.3 if m != "overlap" else 0, 1.0)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("low-fidelity epoch e (target: 51)")
        ax.grid(True, color="#e8eaed", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("vs final validation balanced error")
    axes[0].text(5.3, -0.25, "e = 5: cost about 1/10", fontsize=8, color="#5f6368")
    axes[2].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle(f"LCBench, {len(res)} datasets: how well the error after e epochs ranks the final error "
                 "(grey: one dataset each)", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", action="store_true", help="rebuild Data/lcbench/*.npz from the raw JSON")
    args = ap.parse_args()
    if args.convert or not lc.names():
        print("converting", len(lc.convert()), "datasets")
    res = {}
    for nm in lc.names():
        rows, info = analyse(nm)
        res[nm] = dict(rows=rows, info=info)
    summary = summarize(res)
    # dataset groups for stages P2-P4, fixed before any BO run (bo/CLAUDE.md, stage P1 decision)
    informative = sorted((nm for nm in res if res[nm]["rows"][GROUP_EPOCH]["rho_top"] >= GROUP_RHO), key=str.lower)
    groups = dict(rule=f"rho_top at epoch {GROUP_EPOCH} >= {GROUP_RHO}", informative=informative,
                  uninformative=sorted((nm for nm in res if nm not in informative), key=str.lower))
    print(f"\ngroups ({groups['rule']}): {len(informative)} informative, {len(groups['uninformative'])} uninformative")
    out = DATA / "lcbench" / "fidelity.json"
    out.write_text(json.dumps(dict(epochs=EPOCHS, top=TOP, groups=groups, summary=summary, datasets=res), indent=1))
    png = PLOTS / "lcbench" / "fidelity.png"
    plot(res, summary, png)
    print(f"\nsaved {out}\nsaved {png}")


if __name__ == "__main__":
    main()
