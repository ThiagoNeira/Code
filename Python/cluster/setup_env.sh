#!/bin/bash
# Builds the CPU env for P4 on Unity in /work (home is only 100 GB). Run once, from any folder:
#     bash cluster/setup_env.sh
# Versions follow the laptop's mfrff_gpu env (Python/CLAUDE.md), with the CPU build of torch and
# without the GPU training stacks. Takes about 10-15 minutes.
set -euo pipefail
ENV=/work/pi_lulukang_umass_edu/$USER/envs/mfrff_cpu
export CONDA_PKGS_DIRS=/work/pi_lulukang_umass_edu/$USER/conda_pkgs    # keep conda's cache out of home
export PIP_CACHE_DIR=/work/pi_lulukang_umass_edu/$USER/pip_cache

module load conda/latest
mkdir -p "$(dirname "$ENV")"
if [ ! -d "$ENV" ]; then
    conda create -y --prefix "$ENV" -c conda-forge --override-channels \
        python=3.11 numpy=2.4.6 scipy=1.17.1 joblib=1.6.0 threadpoolctl=3.8.0 \
        scikit-learn=1.9.1 pandas matplotlib
fi
conda activate "$ENV"
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install botorch==0.18.1
pip install --no-deps dehb==0.1.2                       # DEHB pins numpy<2; it runs fine on numpy 2
pip install ConfigSpace==1.2.2 loguru==0.8.0 dask distributed pyarrow   # pyarrow: DEHB's history files (unused in replay)

python - <<'EOF'
import numpy, scipy, torch, botorch, dehb, ConfigSpace, joblib, threadpoolctl
print("numpy", numpy.__version__, "| scipy", scipy.__version__, "| torch", torch.__version__,
      "| botorch", botorch.__version__)
assert numpy.__version__.startswith("2."), "numpy 2 expected"
print("environment OK:", "$ENV")
EOF
