#!/bin/bash
#SBATCH --job-name=video-env-finalize
#SBATCH --partition=general-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/storage1/fs1/perlmansusan/Active/moochie/logs/slurm/synchronai/%x-%j.out
# Run ONCE after build_synchronai_env.sh built synchronai-video-env (never
# concurrently with another job using that env: it pip-installs into it).
#   sbatch -A compute2-perlmansusan scripts/slurm/video_env_finalize.sbatch
# ultralytics depends on opencv-python, which needs libGL; compute nodes may lack it.
# Force the headless build (as setup_pp_env_bsub.sh v3 did), then check that
# YOLO tracking actually runs and write VERIFIED into the env.
SCRIPT_VERSION="video_env_finalize-v1"
set -eo pipefail
export SYN_ENV_NAME=synchronai-video-env
source /storage1/fs1/perlmansusan/Active/moochie/github/synchronAI/scripts/compute2/synchronai_env.sh
cd "$SYNCHRONAI_DIR"
echo "=== [$SCRIPT_VERSION] env=$CONDA_PREFIX job=$SLURM_JOB_ID ==="
[ "$CONDA_PREFIX" = "$(readlink -f "$SYN_ENV_PREFIX")" ] || [ "$CONDA_PREFIX" = "$SYN_ENV_PREFIX" ] \
    || { echo "FATAL: synchronai-video-env not active (CONDA_PREFIX=$CONDA_PREFIX)"; exit 1; }
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export HOME=$SYN_STORAGE/moochie/.jobhome/video_env_finalize_$SLURM_JOB_ID
mkdir -p "$HOME"
export YOLO_CONFIG_DIR=$HOME/ultralytics YOLO_AUTOINSTALL=false

PY=$CONDA_PREFIX/bin/python
env -u PYTHONPATH $PY -m pip uninstall -y opencv-python >/dev/null 2>&1 || true
env -u PYTHONPATH $PY -m pip install --quiet --force-reinstall --no-deps opencv-python-headless
rm -f "$CONDA_PREFIX/VERIFIED"

# The env's own interpreter with a quoted heredoc (conda run drops stdin).
$PY - <<'PY'
import os, sys, numpy, torch, torchvision, cv2, ultralytics, transformers, lap
print("python", sys.version.split()[0], "torch", torch.__version__, "cv2", cv2.__version__,
      "ultralytics", ultralytics.__version__, "transformers", transformers.__version__,
      "lap", lap.__version__, "numpy", numpy.__version__)
assert ultralytics.__version__ == "8.4.163", ultralytics.__version__
torchvision.ops.nms(torch.rand(4, 4) * 10, torch.rand(4), 0.5)
from transformers import Dinov2Config, Dinov2Model
Dinov2Model(Dinov2Config(num_hidden_layers=1))(pixel_values=torch.zeros(1, 3, 224, 224))
from ultralytics import YOLO
YOLO("scripts/yolo26n-pose.pt").track(numpy.zeros((540, 960, 3), dtype=numpy.uint8),
                                     persist=True, tracker="bytetrack.yaml", verbose=False)
open(os.path.join(sys.prefix, "VERIFIED"), "w").write(
    f"ultralytics {ultralytics.__version__} torch {torch.__version__} "
    f"transformers {transformers.__version__} cv2 {cv2.__version__}\n")
print("video env ok")
PY
echo "=== [$SCRIPT_VERSION] DONE ==="
