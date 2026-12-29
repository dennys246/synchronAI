#!/bin/bash
# Activate the synchronAI environment on Compute2. SOURCE this file:
#     source /storage1/fs1/perlmansusan/Active/moochie/github/synchronAI/scripts/compute2/synchronai_env.sh
# Every Slurm job script sources it, so batch and interactive runs are identical.
# Mirrors LCBDtools/scripts/compute2/lcbd_env.sh (same account, scratch, module
# versions) so the two repos cannot drift apart.

# ---- lab-wide constants ----------------------------------------------------
export SYN_ACCOUNT=${SYN_ACCOUNT:-compute2-perlmansusan}   # verify: sacctmgr show assoc user=$USER
export SYN_STORAGE=/storage1/fs1/perlmansusan/Active
export SYNCHRONAI_DIR=$SYN_STORAGE/moochie/github/synchronAI
export SYN_SCRATCH=/scratch2/fs1/perlmansusan/synchronai    # purged 28 days after creation
export SYN_LOGS=$SYN_STORAGE/moochie/logs/slurm/synchronai
# Logs are small text and live on Storage1 so they can be read off-cluster
# (scratch2 is not mounted outside Compute2); only bulk stores go to scratch.
export SYN_CONDA_ROOT=$SYN_STORAGE/moochie/resources/conda/compute2
# SYN_ENV_NAME=synchronai-tf-env selects the TensorFlow training env; every
# other job uses the default torch-only env.
export SYN_ENV_NAME=${SYN_ENV_NAME:-synchronai-env}
export SYN_ENV_PREFIX=$SYN_CONDA_ROOT/envs/$SYN_ENV_NAME
export CONDA_PKGS_DIRS=$SYN_CONDA_ROOT/pkgs

# Feature stores go to SCRATCH, not Storage1: each 60 s store is ~76 GB and
# Storage1 has already refused writes from Compute2 on user quota (the Errno 122
# that killed the first band run). Probes and scoring read them within days,
# well inside the 28-day purge; only the small run dirs live on Storage1.
export SYN_FEATURES=${SYN_FEATURES:-$SYN_SCRATCH/features}

export PYTHONPATH=$SYNCHRONAI_DIR/src:$SYNCHRONAI_DIR${PYTHONPATH:+:$PYTHONPATH}
export PYTHONNOUSERSITE=1

# ---- threads: never exceed what Slurm allocated ----------------------------
# Billing is elapsed x (cores + memory), and torch/BLAS otherwise grab all 64
# cores on the node, which oversubscribes a small allocation and makes it slower
# AND more expensive.
_n=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=$_n MKL_NUM_THREADS=$_n OPENBLAS_NUM_THREADS=$_n NUMEXPR_NUM_THREADS=$_n
unset _n

# MNE's filelock in a shared ~/.mne hangs parallel jobs on a quota-limited HOME.
export MNE_DATA=$SYN_STORAGE/moochie/resources/mne_data

# ---- conda -----------------------------------------------------------------
# SYN_PATHS_ONLY=1 stops here (submit drivers on the login node need only the
# constants above; the login node has a 6 GB cap, so never build or train there).
[ "${SYN_PATHS_ONLY:-0}" = "1" ] && return 0

if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/lmod.sh ]; then
    source /etc/profile.d/lmod.sh
fi
module load ris >/dev/null 2>&1
module load anaconda3/2023.09-0 >/dev/null 2>&1    # Lmod needs exact versions (since 2026-07)
source activate >/dev/null 2>&1 || eval "$(conda shell.bash hook)"
if [ -d "$SYN_ENV_PREFIX" ]; then
    conda activate "$SYN_ENV_PREFIX"
else
    echo "synchronai_env: $SYN_ENV_PREFIX not built yet -- sbatch -A $SYN_ACCOUNT scripts/compute2/build_synchronai_env.sh" >&2
fi
