#!/bin/bash
# Freezes the trainer (camos_trainer.py) with PyTorch (CPU) and transformers into a folder, so a host needs no Python, and puts the base model
# PekingU/rtdetr_r18vd (Apache-2.0) in it: the trainer then runs with no network.
#   OUT_DIR   the package folder (default ./dist-trainer): camos_trainer/camos_trainer (the executable), camos_trainer/_internal/, camos_trainer/base/rtdetr_r18vd/
# A folder (PyInstaller --onedir), not one file: PyTorch is some 700 MB, and a one-file executable unpacks all of it into /tmp on every run.
# needs python3 with venv and pip, and network (the wheels, the base model). Build on the oldest glibc you support (ci/build_trainer.sh: manylinux_2_28).
set -e
here="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${OUT_DIR:-$here/dist-trainer}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
python3 -m venv "$work/venv"
. "$work/venv/bin/activate"
pip install -q --disable-pip-version-check --upgrade pip
# PyTorch for the CPU (the wheels of download.pytorch.org/whl/cpu carry no CUDA libraries)
pip install -q --disable-pip-version-check "torch==${TORCH_PIN:-2.5.1}" --index-url https://download.pytorch.org/whl/cpu
pip install -q --disable-pip-version-check "numpy==${NUMPY_PIN:-1.26.4}" "transformers==${TRANSFORMERS_PIN:-4.46.3}" "onnx==1.17.0" \
  "onnxruntime==${ORT_PIN:-1.20.1}" opencv-python-headless==4.11.0.86 pyyaml==6.0.2 scipy==1.14.1 pillow==11.0.0 "huggingface_hub<1" pyinstaller==6.11.1
python - "$work/base" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("PekingU/rtdetr_r18vd", local_dir=sys.argv[1], allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json", "README.md"])
PY
cd "$work"
# transformers finds its models lazily and reads package versions through importlib.metadata: the RT-DETR model and those metadata go in
pyinstaller --onedir --noconfirm --name camos_trainer --log-level WARN --distpath "$work/dist" --workpath "$work/build" --specpath "$work" \
  --collect-submodules transformers.models.rt_detr --collect-data transformers \
  --copy-metadata torch --copy-metadata transformers --copy-metadata tokenizers --copy-metadata safetensors --copy-metadata huggingface_hub \
  --copy-metadata numpy --copy-metadata packaging --copy-metadata filelock --copy-metadata regex --copy-metadata requests --copy-metadata tqdm \
  --copy-metadata pyyaml --copy-metadata scipy --copy-metadata pillow \
  --exclude-module tkinter --exclude-module matplotlib --exclude-module IPython \
  "$here/camos_trainer.py"
rm -rf "$OUT_DIR"; mkdir -p "$OUT_DIR"
cp -a "$work/dist/camos_trainer" "$OUT_DIR/camos_trainer"
# the executable looks for base/rtdetr_r18vd beside itself (no links in the pack: hosts refuse them in archives)
mkdir -p "$OUT_DIR/camos_trainer/base"
cp -a "$work/base" "$OUT_DIR/camos_trainer/base/rtdetr_r18vd"
rm -rf "$OUT_DIR/camos_trainer/base/rtdetr_r18vd/.cache"
cat > "$OUT_DIR/THIRD_PARTY_NOTICES_trainer.txt" <<'NOTICE'
camos_trainer bundles: Python (PSF License), PyTorch (BSD-3-Clause), Hugging Face transformers, tokenizers, safetensors, huggingface_hub (Apache-2.0),
ONNX and ONNX Runtime (Apache-2.0, MIT), NumPy and SciPy (BSD-3-Clause), Pillow (MIT-CMU), OpenCV (Apache-2.0, opencv-python-headless wheel), PyYAML (MIT),
PyInstaller bootloader (GPL-2.0 with the PyInstaller exception for the generated executable).
camos_trainer/base/rtdetr_r18vd: the RT-DETR r18vd weights of PekingU/rtdetr_r18vd on the Hugging Face hub (Apache-2.0).
NOTICE
echo "built $OUT_DIR ($(du -sh "$OUT_DIR" | cut -f1))"
