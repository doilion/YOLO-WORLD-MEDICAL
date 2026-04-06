#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_TO_VALIDATE="configs/ours/yolo_world_l_tct_ngc_base.py"
WITH_DEMO=0
WITH_ONNX=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Initialize the YOLO-World Medical project in the current Python environment.

Options:
  --python PATH    Python executable to use. Default: \$PYTHON_BIN or python
  --config PATH    Config file used for the final validation step
  --with-demo      Install demo dependencies
  --with-onnx      Install ONNX export dependencies
  -h, --help       Show this help message

Examples:
  bash scripts/init_project.sh
  bash scripts/init_project.sh \\
    --python /home/25_liwenjie/anaconda3/envs/yolo-world/bin/python
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)
            PYTHON_BIN="${2:?Missing value for --python}"
            shift 2
            ;;
        --config)
            CONFIG_TO_VALIDATE="${2:?Missing value for --config}"
            shift 2
            ;;
        --with-demo)
            WITH_DEMO=1
            shift
            ;;
        --with-onnx)
            WITH_ONNX=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(cd "$(dirname "$PYTHON_BIN")" && pwd)/$(basename "$PYTHON_BIN")"
elif command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$PYTHON_BIN")"
else
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

run_pip() {
    "$PYTHON_BIN" -m pip "$@"
}

cd "$ROOT_DIR"

echo "Using Python: $PYTHON_BIN"
"$PYTHON_BIN" - <<'PY'
import sys

if sys.version_info < (3, 8):
    raise SystemExit(
        f"Python {sys.version.split()[0]} is not supported. "
        "Please use Python 3.8+ for the standard setup, "
        "or Python 3.9+ for Conch backbones."
    )

print(f"Detected Python {sys.version.split()[0]}")
PY

"$PYTHON_BIN" - <<'PY'
try:
    import torch
except Exception as exc:
    raise SystemExit(
        "PyTorch is not installed in the selected environment. "
        "Install a matching torch build first, then rerun this script."
    ) from exc

print(f"Detected torch {torch.__version__}")
PY

echo "[1/6] Upgrading packaging tools"
run_pip install --upgrade "pip<25.1" "setuptools~=60.2.0" wheel

echo "[2/6] Installing OpenMMLab package manager"
run_pip install --upgrade openmim

echo "[3/6] Installing OpenMMLab core dependencies"
"$PYTHON_BIN" -m mim install "mmengine==0.10.3"
"$PYTHON_BIN" -m mim install "mmcv==2.0.0"
"$PYTHON_BIN" -m mim install "mmdet==3.0.0"

echo "[4/6] Installing project runtime dependencies"
run_pip install \
    "opencv-python==4.9.0.80" \
    "opencv-python-headless==4.9.0.80" \
    "transformers>=4.36.2" \
    "timm>=0.6.13" \
    "albumentations>=1.4.0" \
    "supervision>=0.19.0" \
    tokenizers

if [[ "$WITH_DEMO" -eq 1 ]]; then
    echo "Installing demo dependencies"
    run_pip install -r requirements/demo_requirements.txt
fi

if [[ "$WITH_ONNX" -eq 1 ]]; then
    echo "Installing ONNX dependencies"
    run_pip install -r requirements/onnx_requirements.txt
fi

echo "[5/6] Installing editable packages"
run_pip install -e third_party/mmyolo --no-deps
run_pip install -e . --no-deps --no-build-isolation

echo "[6/6] Verifying imports and config parsing"
"$PYTHON_BIN" - <<PY
import inspect
from mmengine.config import Config

import mmyolo
import yolo_world

config_path = "${CONFIG_TO_VALIDATE}"
Config.fromfile(config_path)

print(f"mmyolo import OK: {inspect.getfile(mmyolo)}")
print(f"yolo_world import OK: {inspect.getfile(yolo_world)}")
print(f"Config parsed successfully: {config_path}")
print("Project initialization completed successfully.")
PY
