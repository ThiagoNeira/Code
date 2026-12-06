# p4_task.py
"""
One Slurm array task of stage P4 (bo/CLAUDE.md): all arms of one (dataset, replicate) pair. The same
runner serves the P5 rerun: `--arms rff_ad2` (cluster/p5.sbatch).

Task t (0..349) runs dataset t // 10 (in lc.names() order, as the driver indexes them) and replicate
t % 10, calling bo_experiments.lcbench_bo.run_job for every arm. Results go to the driver's default
folder, Data/lcbench/bo/main/, one JSON per (dataset, replicate, arm), so
`python -m bo_experiments.lcbench_bo --summary` reads them as usual.

Arms run cheapest first, so a task that hits its time limit loses at most the slow ones. Finished
arms are skipped, so a resubmitted task picks up where it stopped; an unreadable JSON (a task killed
while writing) is deleted and rerun. One arm failing does not stop the others; the task then exits 1.

    python cluster/p4_task.py                       # uses $SLURM_ARRAY_TASK_ID
    python cluster/p4_task.py --task 17 [--arms random hb2] [--out NAME]
    python cluster/p4_task.py --list                # print the task -> (dataset, replicate) map
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # Python/
import argparse
import json
import os
import time
import traceback

from harness import lcbench as lc
from paths import DATA
from bo_experiments.lcbench_bo import run_job, ARMS

REPS = 10
P4_ARMS = ('random', 'hb2', 'hb4', 'bohb', 'dehb', 'rff_l1', 'gp_ei', 'rff_mfkg', 'rff_mf_ei', 'gp_mfkg')
P5_ARMS = ('rff_ad2',)                            # the stage P rerun (cluster/p5.sbatch passes --arms)
ORDER = P4_ARMS + P5_ARMS + ('rff_mf3', 'rff_ad3')  # the L = 3 arms: in the code, not in P5
assert sorted(ORDER) == sorted(ARMS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, default=None, help="default: $SLURM_ARRAY_TASK_ID")
    ap.add_argument('--arms', nargs='+', default=list(P4_ARMS), choices=list(ARMS),
                    help="default: the 10 P4 arms; P5: --arms rff_ad2")
    ap.add_argument('--out', default='main')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    names = lc.names()
    if len(names) != 35:
        raise SystemExit(f"expected 35 LCBench datasets in {DATA / 'lcbench'}, found {len(names)}")
    if a.list:
        for t in range(len(names) * REPS):
            print(t, names[t // REPS], t % REPS)
        return
    t = a.task if a.task is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    if not 0 <= t < len(names) * REPS:
        raise SystemExit(f"task {t} out of range 0..{len(names) * REPS - 1}")
    ds_idx, rep = divmod(t, REPS)
    name = names[ds_idx]
    out_dir = DATA / "lcbench" / "bo" / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"task {t}: {name} (dataset {ds_idx}) replicate {rep} -> {out_dir}", flush=True)

    failed = []
    for arm in [x for x in ORDER if x in a.arms]:
        path = out_dir / f"{name}_r{rep}_{arm}.json"
        if path.exists():
            try:
                json.loads(path.read_text())
                print(f"  {arm}: already saved", flush=True)
                continue
            except ValueError:
                print(f"  {arm}: unreadable JSON, rerunning", flush=True)
                path.unlink()
        t0 = time.perf_counter()
        try:
            res = run_job(name, ds_idx, rep, arm, str(out_dir))
            print(f"  {arm}: regret {res['regret'][-1]:.4f}, {time.perf_counter() - t0:.0f}s", flush=True)
        except Exception:
            failed.append(arm)
            print(f"  {arm}: FAILED after {time.perf_counter() - t0:.0f}s", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
    if failed:
        raise SystemExit(f"task {t}: failed arms {failed}")
    print(f"task {t}: done", flush=True)


if __name__ == "__main__":
    main()
