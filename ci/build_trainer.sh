#!/bin/bash
# Builds the trainer pack of this machine's architecture inside a manylinux_2_28 container (glibc 2.28), like ci/build.sh does for the worker,
# then trains a tiny synthetic dataset with the frozen executable (no network: the base model of the pack). Writes:
#   dist/trainer/<platform>/cpu/{camos_trainer/,THIRD_PARTY_NOTICES_trainer.txt}    the package folder
#   dist/ai-engine-worker-trainer-<version>-<platform>-cpu.tar.gz                             the release asset
#   dist/trainer-smoke/                                                                       the dataset and script of ci/trainer-smoke.sh
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
PYVER="${PYVER:-3.12}"
case "$(uname -m)" in x86_64) platform=linux-x86_64 ;; aarch64) platform=linux-arm64 ;; *) echo "unsupported $(uname -m)" >&2; exit 1 ;; esac
version="$(sed -n 's/^TRAINER_VERSION = "\(.*\)"/\1/p' "$here/python/camos_trainer.py")"
echo "building the trainer $version for $platform on glibc $(ldd --version | awk 'NR==1{print $NF}')"
/opt/python/cp312-cp312/bin/python -m pip install -q --disable-pip-version-check uv
uv=/opt/python/cp312-cp312/bin/uv
"$uv" python install "$PYVER"
py="$("$uv" python find "$PYVER")"
pybin="$(dirname "$py")"
[ -x "$pybin/python3" ] || ln -s "$py" "$pybin/python3"
out="$here/dist/trainer/$platform/cpu"
PATH="$pybin:$PATH" OUT_DIR="$out" bash "$here/python/freeze_trainer.sh"
# the smoke dataset (numpy and opencv of a small venv)
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
"$py" -m venv "$work/t"
"$work/t/bin/pip" install -q --disable-pip-version-check "numpy==${NUMPY_PIN:-1.26.4}" opencv-python-headless==4.11.0.86
mkdir -p "$here/dist/trainer-smoke"
"$work/t/bin/python" "$here/ci/make_trainer_smoke.py" "$here/dist/trainer-smoke/dataset"
cp "$here/ci/trainer-smoke.sh" "$here/dist/trainer-smoke/"
bash "$here/ci/trainer-smoke.sh" "$out/camos_trainer/camos_trainer" "$here/dist/trainer-smoke/dataset"
tarball="ai-engine-worker-trainer-$version-$platform-cpu.tar.gz"
(cd "$here/dist/trainer" && tar czf "$here/dist/$tarball" "$platform")
ls -l "$here/dist"
