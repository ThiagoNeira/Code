# taskset.py
"""
TaskSet (Metz et al. 2020) for stage P6 of the testing roadmap (bo/CLAUDE.md): the held-out
confirmation of P5's arm. Each task is one training problem (model, data, loss, batch size); the same
1000 Adam8p configurations were trained on every task for 10,000 steps with 5 seeds, and the losses
on 4 splits (train, valid1, valid2, test) recorded every 200 steps: 51 points, steps 0..10,000.

Source: the public bucket `gresearch`, one file per task and optimizer family,
  task_set_data/<task>/adam8p_wide_grid_1k_10000_replica5.npz   ys (1000, 5, 51, 4), xs (51,), optimizers (1000,)
and the hyperparameters from the google-research repo (task_set/optimizers/configs/adam8p_wide_grid.json).

`select()` applies P6's protocol (fixed before any screening): the tasks of FAMILIES, sorted by name,
shuffled with default_rng(SEED), EXCLUDED removed; each is downloaded and screened in that order
(`eligible`) until N_TASKS pass. It writes, per screened task, Data/taskset/<task>.npz:

  U          (1000, 8)      unit coordinates: log10 of PARAMS (1 - beta for the betas), min-max scaled
                            over the 1000 configurations
  val, test  (1000, 5, 51)  valid1 and test losses, all seeds, raw (float32; NaN / inf kept)

and Data/taskset/tasks.json (the order, every screening result with its reason, the selected tasks,
their initial and best losses, and the P1-style fidelity groups). `load()` returns seed 0 with NaN,
inf and values above the initial loss replaced by the initial loss, per split (the protocol's
objective), plus the seed means for the secondary analysis. The initial loss is the median step-0
loss over the 1000 configurations (`initial_loss`), a constant of the pool, not each run's own
starting loss.

    python -m harness.taskset            # screen and convert (resumable)
"""
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from paths import DATA

OUT = DATA / "taskset"
FAMILIES = ('mlp_family', 'conv_pooling_family', 'conv_fc_family', 'char_rnn_language_model_family',
            'word_rnn_language_model_family', 'rnn_text_classification_family')
EXCLUDED = ('conv_fc_family_seed0',)          # opened on 7 Dec 2026 to check the data format
SEED, N_TASKS = 0, 100
MIN_SHARE, IMPROVE = 0.05, 0.9                # eligibility: >= 5% of configurations end below 0.9 x initial loss
LOW, FINAL = 5, 50                            # curve indices of steps 1,000 and 10,000
VALID1, TEST = 1, 3                           # split indices in ys
PARAMS = ('learning_rate', 'beta1', 'beta2', 'epsilon', 'l1', 'l2', 'linear_decay', 'exponential_decay')
LIST_URL = "https://storage.googleapis.com/storage/v1/b/gresearch/o?"
CURVE_URL = "https://storage.googleapis.com/gresearch/task_set_data/{task}/adam8p_wide_grid_1k_10000_replica5.npz"
HP_URL = ("https://raw.githubusercontent.com/google-research/google-research/master/"
          "task_set/optimizers/configs/adam8p_wide_grid.json")


def _fetch(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def list_tasks():
    """Every task folder in the bucket, sorted."""
    out, tok = [], None
    while True:
        q = {"prefix": "task_set_data/", "delimiter": "/", "maxResults": 1000}
        if tok:
            q["pageToken"] = tok
        d = json.loads(_fetch(LIST_URL + urllib.parse.urlencode(q)))
        out += [p.split("/")[1] for p in d.get("prefixes", [])]
        tok = d.get("nextPageToken")
        if not tok:
            return sorted(t for t in out if t)


def task_order(all_tasks):
    """The protocol's screening order: FAMILIES' tasks sorted by name, shuffled with default_rng(SEED)."""
    fam = sorted(t for t in all_tasks if t.rsplit('_seed', 1)[0] in FAMILIES and t not in EXCLUDED)
    return [fam[i] for i in np.random.default_rng(SEED).permutation(len(fam))]


def unit_coords(hp, names):
    """(1000, 8) unit coordinates for configuration names, from the hyperparameter dict of the repo."""
    rows = []
    for n in names:
        c = hp[n][0]
        rows.append([c['learning_rate'], 1 - c['beta1'], 1 - c['beta2'], c['epsilon'], c['l1'], c['l2'],
                     c['linear_decay'], c['exponential_decay']])
    L = np.log10(np.array(rows, float))
    return (L - L.min(0)) / (L.max(0) - L.min(0))


def initial_loss(curves):
    """
    The cap ("initial loss") of a task: the median step-0 loss over all 1000 configurations (seed 0),
    computed from the whole pool, including configurations an arm never evaluates. Step-0 losses
    are not equal across configurations (over the 100 P6 tasks the median (max - min) / median is
    0.41), so runs that start above the median are capped at levels where they have not diverged.
    """
    return float(np.nanmedian(curves[:, 0]))


def capped(curves, init):
    """NaN, inf and losses above the initial loss replaced by the initial loss."""
    c = np.asarray(curves, float)
    return np.where(np.isfinite(c) & (c <= init), c, init)


def eligible(val0, test0):
    """
    Eligibility on seed 0 (protocol): (1) every finite valid1 and test loss is positive; (2) at least
    MIN_SHARE of the configurations end below IMPROVE x the initial valid1 loss. Returns (ok, reason, share).
    """
    for name, c in (('valid1', val0), ('test', test0)):
        f = c[np.isfinite(c)]
        if f.size and f.min() <= 0:
            return False, f"non-positive {name} loss", np.nan
    init = initial_loss(val0)
    share = float(np.mean(capped(val0[:, FINAL], init) < IMPROVE * init))
    if share < MIN_SHARE:
        return False, f"only {share:.3f} of configurations improve by 10%", share
    return True, "ok", share


def rho_top(val, top=0.1):
    """Spearman of the loss at step 1,000 with step 10,000 among the best `top` fraction (P1-style)."""
    from scipy.stats import spearmanr
    f = val[:, FINAL]
    best = np.argsort(f, kind='stable')[:int(round(top * len(f)))]
    r = spearmanr(val[best, LOW], f[best]).correlation
    return float(r) if np.isfinite(r) else 0.0


def select(out=OUT, n_tasks=N_TASKS):
    """Screen tasks in the protocol's order until n_tasks are eligible; resumable (see the docstring)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "tasks.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if 'order' not in meta:
        meta = {'protocol': dict(families=FAMILIES, excluded=EXCLUDED, seed=SEED, n_tasks=n_tasks,
                                 min_share=MIN_SHARE, improve=IMPROVE, levels=[LOW, FINAL]),
                'order': task_order(list_tasks()), 'screened': {}, 'selected': []}
    hp = json.loads(_fetch(HP_URL))
    for task in meta['order']:
        if len(meta['selected']) >= n_tasks:
            break
        if task in meta['screened']:
            continue
        try:
            z = np.load(io.BytesIO(_fetch(CURVE_URL.format(task=task))), allow_pickle=False)
            ys, opt = z['ys'], [o.decode() for o in z['optimizers']]
        except Exception as e:                      # a task without Adam8p curves
            meta['screened'][task] = {'ok': False, 'reason': f"no data ({type(e).__name__})"}
        else:
            val, test = ys[..., VALID1], ys[..., TEST]
            ok, reason, share = eligible(val[:, 0], test[:, 0])
            rec = {'ok': ok, 'reason': reason, 'share': share}
            if ok:
                np.savez_compressed(out / f"{task}.npz", U=unit_coords(hp, opt),
                                    val=val.astype(np.float32), test=test.astype(np.float32))
                init = initial_loss(val[:, 0])
                v0 = capped(val[:, 0], init)
                rec.update(init=init, best=float(v0[:, FINAL].min()), rho_top=rho_top(v0))
                meta['selected'].append(task)
            meta['screened'][task] = rec
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{len(meta['screened']):4d} screened, {len(meta['selected']):3d} selected: {task}: "
              f"{meta['screened'][task]['reason']}", flush=True)
    sel = meta['selected']
    meta['groups'] = {'rule': f"rho_top at step 1,000 (index {LOW}) >= 0.3",
                      'informative': [t for t in sel if meta['screened'][t]['rho_top'] >= 0.3],
                      'uninformative': [t for t in sel if meta['screened'][t]['rho_top'] < 0.3]}
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def names(out=OUT):
    """The selected tasks, in the protocol's order."""
    p = Path(out) / "tasks.json"
    return json.loads(p.read_text())['selected'] if p.exists() else []


def groups(out=OUT):
    p = Path(out) / "tasks.json"
    return json.loads(p.read_text()).get('groups', {}) if p.exists() else {}


def load(name, out=OUT):
    """
    One task: U, val and test of seed 0 capped at their initial losses (the objective), init, best
    (the pool's best final valid1), and val_mean, test_mean (capped seed means; secondary analysis).
    """
    with np.load(Path(out) / f"{name}.npz", allow_pickle=False) as z:
        U, val, test = z['U'], z['val'].astype(float), z['test'].astype(float)
    iv, it = initial_loss(val[:, 0]), initial_loss(test[:, 0])
    v0, t0 = capped(val[:, 0], iv), capped(test[:, 0], it)
    vm = capped(val, iv).mean(axis=1)
    return dict(U=U, val=v0, test=t0, init=iv, init_test=it, best=float(v0[:, FINAL].min()),
                val_mean=vm, test_mean=capped(test, it).mean(axis=1))


if __name__ == "__main__":
    m = select()
    print(f"selected {len(m['selected'])} of {len(m['screened'])} screened; informative "
          f"{len(m['groups']['informative'])}, uninformative {len(m['groups']['uninformative'])}")
    sys.exit(0)
