#!/bin/bash
# Freezes the Python worker with its libraries into one executable, so a host needs no Python installed (the CPU flavour).
#   OUT_DIR   where camos_worker_py is written (default ./dist)
# needs python3 with venv and pip, and network for the wheels (numpy, onnxruntime, opencv-python-headless, pyinstaller).
# The executable carries the Python of the machine that built it: build on the oldest glibc you support (ci/build.sh does it in manylinux_2_28, glibc 2.28).
set -e
here="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${OUT_DIR:-$here/dist}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
python3 -m venv "$work/venv"
. "$work/venv/bin/activate"
# ORT_PKG: onnxruntime (cpu flavour) or onnxruntime-gpu (cuda flavour; the CUDA runtime and cuDNN stay on the host)
# NUMPY_PIN / ORT_PIN: versions; Python 3.8 (Ubuntu 20.04, glibc 2.31) needs numpy 1.24.4 and onnxruntime 1.19.2 at most
pip install -q --disable-pip-version-check "numpy==${NUMPY_PIN:-1.26.4}" "${ORT_PKG:-onnxruntime}${ORT_PIN:+==$ORT_PIN}" opencv-python-headless==4.11.0.86 pyinstaller
cd "$work"
pyinstaller --onefile --name camos_worker_py --log-level WARN --distpath "$work/dist" --workpath "$work/build" --specpath "$work" "$here/camos_worker.py"
mkdir -p "$OUT_DIR"
cp "$work/dist/camos_worker_py" "$OUT_DIR/camos_worker_py"
cat > "$OUT_DIR/THIRD_PARTY_NOTICES_python.txt" <<'EOF'
camos_worker_py bundles: Python (PSF License), NumPy (BSD-3-Clause), ONNX Runtime (MIT), OpenCV (Apache-2.0, opencv-python-headless wheel),
PyInstaller bootloader (GPL-2.0 with the PyInstaller exception for the generated executable).
EOF
echo "built $OUT_DIR/camos_worker_py"
