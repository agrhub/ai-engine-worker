#!/bin/bash
# Builds the CPU worker package of this machine's architecture inside a manylinux_2_28 container (glibc 2.28), the way the release CI does:
# the executable runs on every Linux with glibc 2.28 or later (Ubuntu 20.04+, Debian 10+, RHEL/Rocky/Alma 8+, Amazon Linux 2023).
#
#   docker run --rm -v "$PWD:/src" -w /src quay.io/pypa/manylinux_2_28_x86_64 bash ci/build.sh      (or manylinux_2_28_aarch64)
#
# The Python of the package is a python-build-standalone build (installed by uv), not the one of the container: PyInstaller needs a shared
# libpython, which the manylinux Pythons do not have. Writes:
#   dist/<platform>/cpu/camos_worker_py, THIRD_PARTY_NOTICES_python.txt      the package folder
#   dist/ai-engine-worker-<version>-<platform>-cpu.tar.gz                     the release asset
#   dist/smoke/                                                               the files of ci/smoke-test.sh (a tiny model, the requests)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
PYVER="${PYVER:-3.12}"
case "$(uname -m)" in x86_64) platform=linux-x86_64 ;; aarch64) platform=linux-arm64 ;; *) echo "unsupported $(uname -m)" >&2; exit 1 ;; esac
version="$(sed -n 's/^VERSION = "\(.*\)"/\1/p' "$here/python/camos_worker.py")"
glibc="$(ldd --version | awk 'NR==1{print $NF}')"
echo "building $version for $platform on glibc $glibc with Python $PYVER"

# 1. a standalone Python with a shared libpython
/opt/python/cp312-cp312/bin/python -m pip install -q --disable-pip-version-check uv
uv=/opt/python/cp312-cp312/bin/uv
"$uv" python install "$PYVER"
py="$("$uv" python find "$PYVER")"
pybin="$(dirname "$py")"
[ -x "$pybin/python3" ] || ln -s "$py" "$pybin/python3"
echo "python: $py"

# 2. the frozen worker
out="$here/dist/$platform/cpu"
rm -rf "$out"; mkdir -p "$out"
PATH="$pybin:$PATH" OUT_DIR="$out" bash "$here/python/freeze.sh"

# 3. the worker's own tests on the sources (the ones that need no private model run; the others skip)
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
"$py" -m venv "$work/t"
"$work/t/bin/pip" install -q --disable-pip-version-check "numpy==${NUMPY_PIN:-1.26.4}" "onnxruntime${ORT_PIN:+==$ORT_PIN}" opencv-python-headless==4.11.0.86 onnx
(cd "$here/python" && "$work/t/bin/python" -m unittest -v test_protocol_stdout test_frame_transport test_onnx_backend test_camos_models)

# 4. the smoke test files: a tiny model with the output of a YOLOv8/11 detector, a frame, the requests
mkdir -p "$here/dist/smoke"
"$work/t/bin/python" "$here/ci/make_smoke.py" "$here/dist/smoke"
cp "$here/ci/smoke-test.sh" "$here/dist/smoke/"
bash "$here/ci/smoke-test.sh" "$out/camos_worker_py" "$here/dist/smoke"   # on the build machine first

# 5. the release asset
tarball="ai-engine-worker-$version-$platform-cpu.tar.gz"
(cd "$here/dist" && tar czf "$tarball" "$platform")
echo "$glibc" > "$here/dist/glibc.txt"
ls -l "$here/dist"
