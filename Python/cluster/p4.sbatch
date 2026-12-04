#!/bin/bash
# Stage P4 on Unity: 35 datasets x 10 replicates = 350 array tasks, each running the 10 arms of one
# (dataset, replicate) pair on one core (cluster/p4_task.py). Submit from the Python/ folder:
#     sbatch cluster/p4.sbatch
# Resubmitting is safe: finished arms are skipped. To rerun only some tasks: sbatch --array=3,17,40-45 cluster/p4.sbatch
#SBATCH --job-name=p4
#SBATCH --account=pi_lulukang_umass_edu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --array=0-349
#SBATCH --output=logs/p4_%A_%a.out

set -euo pipefail
ENV=/work/pi_lulukang_umass_edu/$USER/envs/mfrff_cpu

# one thread per job: the model, BLAS and torch must not spread over cores Slurm did not give us
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

module load conda/latest
conda activate "$ENV"
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
python cluster/p4_task.py
echo "finished $(date)"
