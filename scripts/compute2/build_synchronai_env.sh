#!/bin/bash
#SBATCH --job-name=build-synchronai-env
#SBATCH --partition=general-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/storage1/fs1/perlmansusan/Active/moochie/logs/slurm/synchronai/%x-%j.out
# Submit with the account:
#   mkdir -p /storage1/fs1/perlmansusan/Active/moochie/logs/slurm/synchronai
#   sbatch -A compute2-perlmansusan scripts/compute2/build_synchronai_env.sh
#   sbatch -A compute2-perlmansusan --export=ALL,SYN_ENV_NAME=synchronai-tf-env \
#          scripts/compute2/build_synchronai_env.sh        # TensorFlow training env
#
# Build (or rebuild) synchronai-env on Storage1 from synchronai-env.yml. Run as a
# batch job, never on a login node (6 GB cap).
#
# Conda envs are NOT relocatable (bin/ shebangs hard-code the build path), so an
# env is never moved after it is built. Each build goes to its own dated dir and
# envs/synchronai-env is a symlink switched to it only after the import check
# passes, so a failed build leaves the working env untouched.
SCRIPT_VERSION="build_synchronai_env-v5"
set -eo pipefail      # no -u: conda activate scripts reference unset vars
echo "=== [$SCRIPT_VERSION] ==="
REPO=/storage1/fs1/perlmansusan/Active/moochie/github/synchronAI
source "$REPO/scripts/compute2/synchronai_env.sh" || true   # constants + conda; env may not exist yet

SPEC=$REPO/scripts/compute2/${SYN_ENV_NAME}.yml
[ -f "$SPEC" ] || { echo "FATAL: no spec $SPEC"; exit 1; }
ENVS=$(dirname "$SYN_ENV_PREFIX")
NEW=$ENVS/${SYN_ENV_NAME}-$(date +%Y%m%d-%H%M)
echo "building $SYN_ENV_NAME from $SPEC -> $NEW"
mkdir -p "$ENVS" "$CONDA_PKGS_DIRS" "$SYN_LOGS"

conda env create --prefix "$NEW" --file "$SPEC" --solver=libmamba

# Import check: every library the remaining jobs actually need, plus a real
# forward pass (a torch wheel that imports but cannot run is the failure mode).
# Run with the env's OWN interpreter, not `conda run ... python -`: conda run
# does not forward stdin, so a heredoc check silently runs nothing and exits 0
# (v1 and v2 of this script "passed" checks that never executed).
if [[ "$SYN_ENV_NAME" == *prosody* ]]; then   # small feature env: no mne/hrfunc/matplotlib
    "$NEW/bin/python" - <<'PY'
import numpy, scipy, sklearn, pandas, torch, torchaudio, librosa, opensmile, silero_vad, soundfile, imageio_ffmpeg
x = torch.nn.Conv1d(2, 4, 3)(torch.randn(1, 2, 64))
print("prosody check ok: torch", torch.__version__, "librosa", librosa.__version__,
      "opensmile", opensmile.__version__, "conv out", tuple(x.shape))
PY
else
"$NEW/bin/python" - <<'PY'
import numpy, scipy, sklearn, pandas, matplotlib, mne, hrfunc, torch
x = torch.nn.Conv1d(2, 4, 3)(torch.randn(1, 2, 64))
print("import check ok: numpy", numpy.__version__, "torch", torch.__version__,
      "mne", mne.__version__, "conv out", tuple(x.shape))
PY
fi
if [[ "$SYN_ENV_NAME" == *tf* ]]; then
    "$NEW/bin/python" - <<'PY'
import tensorflow as tf, keras, h5py
y = tf.keras.layers.Conv1D(4, 3)(tf.random.normal((1, 64, 2)))
print("TF check ok: tf", tf.__version__, "keras", keras.__version__,
      "h5py", h5py.__version__, "conv out", tuple(y.shape))
PY
fi
if [[ "$SYN_ENV_NAME" == *audio* ]]; then
    "$NEW/bin/python" - <<'PY'
import transformers, soundfile, imageio_ffmpeg
print("audio check ok: transformers", transformers.__version__,
      "ffmpeg", imageio_ffmpeg.get_ffmpeg_exe())
PY
fi
"$NEW/bin/pip" --version            # entry points resolve (shebang intact)

# synchronai itself is imported via PYTHONPATH, never pip-installed (concurrent
# installs into a shared env on NFS corrupt it).
PYTHONPATH=$REPO/src:$REPO conda run --prefix "$NEW" python -c \
    "import synchronai, synchronai.data.fnirs.feature_dataset as fd; print('synchronai importable')"

if [ -d "$SYN_ENV_PREFIX" ] && [ ! -L "$SYN_ENV_PREFIX" ]; then
    mv "$SYN_ENV_PREFIX" "$ENVS/${SYN_ENV_NAME}-legacy-$(date +%Y%m%d-%H%M)"
fi
ln -sfn "$NEW" "$SYN_ENV_PREFIX.tmp-link"
mv -Tf "$SYN_ENV_PREFIX.tmp-link" "$SYN_ENV_PREFIX"     # atomic switch
conda env export --prefix "$NEW" > "$SYN_CONDA_ROOT/${SYN_ENV_NAME}.lock.yml"
echo "$SYN_ENV_NAME -> $NEW (lock: $SYN_CONDA_ROOT/${SYN_ENV_NAME}.lock.yml)"
echo "=== [$SCRIPT_VERSION] DONE — right-size later jobs with: seff \$SLURM_JOB_ID ==="
