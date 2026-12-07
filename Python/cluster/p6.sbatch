#!/bin/bash
# Stage P6 on Unity (held-out confirmation on TaskSet, bo/CLAUDE.md): the 6 P6 arms (rff_ad2, rff_mf_ei,
# gp_ei, rff_l1, bohb, random) on 100 TaskSet tasks x 10 replicates = 1000 array tasks, one (task,
# replicate) pair per task on one core (cluster/p4_task.py --bench taskset). Needs Data/taskset/ (the
# 100 task files and tasks.json from `python -m harness.taskset`). Results go to Data/taskset/bo/main/;
# summary: `python -m bo_experiments.lcbench_bo --bench taskset --summary`. Submit from the Python/ folder:
#     sbatch cluster/p6.sbatch
# 4 h limit: the two MF-RFF arms took up to 1231 s (rff_mf_ei) and 814 s (rff_ad2) on the laptop with 6 jobs
# in parallel; the cluster has been ~2.7x slower (P4/P5). A cpu-preempt task can be killed after 2 h.
# Resubmitting is safe: finished arms are skipped. To rerun only some tasks: sbatch --array=3,17 cluster/p6.sbatch
#SBATCH --job-name=p6
#SBATCH --account=pi_lulukang_umass_edu
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --array=0-999
#SBATCH --output=logs/p6_%A_%a.out

set -euo pipefail
ENV=/work/pi_lulukang_umass_edu/$USER/envs/mfrff_cpu

# one thread per job: the model, BLAS and torch must not spread over cores Slurm did not give us
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

module load conda/latest
conda activate "$ENV"
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
python cluster/p4_task.py --bench taskset
echo "finished $(date)"
