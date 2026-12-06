#!/bin/bash
# Stage P5 on Unity (the stage P rerun after P4, bo/CLAUDE.md): the MF-RFF arm rff_ad2 (L = 2, alpha_1^2 in
# MF-LogEI) on 35 datasets x 10 replicates = 350 array tasks, one (dataset, replicate) pair per
# task on one core (cluster/p4_task.py --arms ...). Results go to Data/lcbench/bo/main/ next to P4's,
# so one `python -m bo_experiments.lcbench_bo --summary` compares all arms. Submit from the Python/ folder:
#     sbatch cluster/p5.sbatch
# Resubmitting is safe: finished arms are skipped. To rerun only some tasks: sbatch --array=3,17 cluster/p5.sbatch
#SBATCH --job-name=p5
#SBATCH --account=pi_lulukang_umass_edu
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --array=0-349
#SBATCH --output=logs/p5_%A_%a.out

set -euo pipefail
ENV=/work/pi_lulukang_umass_edu/$USER/envs/mfrff_cpu

# one thread per job: the model, BLAS and torch must not spread over cores Slurm did not give us
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

module load conda/latest
conda activate "$ENV"
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
python cluster/p4_task.py --arms rff_ad2
echo "finished $(date)"
