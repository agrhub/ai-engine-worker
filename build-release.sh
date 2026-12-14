#!/bin/bash
# Builds the linux-arm64 Python worker (camos_worker_py, frozen with numpy, onnxruntime and opencv) on an x86-64 Linux machine, inside an arm64 Ubuntu
# chroot run by qemu-user: no arm machine needed. The package carries the glibc of the chroot's Ubuntu (jammy = 2.35, the default: the Ubuntu 22.04
# and Amazon Linux 2023 ARM servers of the clouds, Graviton).
#
#   OUT_DIR       where the package folder is written (default ./package-arm64): camos_worker_py and its notices
#   ARCH          arm64 (default) or amd64: amd64 builds the x86-64 worker the same way (no qemu), on the same glibc base, for a release
#   UBUNTU        jammy (default) or focal (glibc 2.31; Python 3.8 there, so ONNX Runtime 1.19 at most)
#   TEST_MODELS   a CamOS models folder (CamOS/webapp/src/main/resources/models): runs test_camos_models.py (detector, vehicle, OCR) and
#                 test_onnx_backend.py in the chroot under qemu before the package is accepted; a failing test fails the build. Emulated, so slow.
#   ROOT          the chroot folder (default /var/tmp/ai-engine-worker-root); KEEP=1 leaves it for the next build, else it is removed
#
# Needs root, debootstrap, qemu-user-static with binfmt (apt install debootstrap qemu-user-static binfmt-support), and network.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
[ "$(id -u)" = 0 ] || { echo "run as root (chroot and mount)" >&2; exit 1; }
UBUNTU="${UBUNTU:-jammy}"
ARCH="${ARCH:-arm64}"
# focal has Python 3.8: the newest numpy and ONNX Runtime wheels for it
if [ "$UBUNTU" = focal ]; then NUMPY_PIN="${NUMPY_PIN:-1.24.4}"; ORT_PIN="${ORT_PIN:-1.19.2}"; else NUMPY_PIN="${NUMPY_PIN:-1.26.4}"; ORT_PIN="${ORT_PIN:-}"; fi
if [ "$ARCH" = arm64 ]; then MIRROR=http://ports.ubuntu.com/ubuntu-ports; else MIRROR=http://archive.ubuntu.com/ubuntu; fi
ROOT="${ROOT:-/var/tmp/ai-engine-worker-root}"
OUT_DIR="$(mkdir -p "${OUT_DIR:-$here/package-arm64}" && cd "${OUT_DIR:-$here/package-arm64}" && pwd)"
for t in debootstrap $([ "$ARCH" = arm64 ] && echo qemu-aarch64-static); do command -v $t >/dev/null || { echo "missing $t" >&2; exit 1; }; done

mounts=()
cleanup() {
  for ((i=${#mounts[@]}-1; i>=0; i--)); do umount -R "${mounts[$i]}" 2>/dev/null || true; done
  if grep -q " $ROOT" /proc/mounts; then echo "something is still mounted under $ROOT: not removing it" >&2; return; fi
  [ "${KEEP:-0}" = 1 ] || rm -rf "$ROOT"
}
trap cleanup EXIT

# 1. the arm64 root file system (two stages: the second one runs arm64 code through qemu)
if [ ! -x "$ROOT/usr/bin/python3" ]; then
  debootstrap --arch=$ARCH --foreign --variant=minbase "$UBUNTU" "$ROOT" $MIRROR
  [ "$ARCH" = arm64 ] && cp "$(command -v qemu-aarch64-static)" "$ROOT/usr/bin/"
  chroot "$ROOT" /debootstrap/debootstrap --second-stage
  echo "deb $MIRROR $UBUNTU main universe" > "$ROOT/etc/apt/sources.list"
  echo "deb $MIRROR $UBUNTU-updates main universe" >> "$ROOT/etc/apt/sources.list"
  chroot "$ROOT" apt-get update -q
  chroot "$ROOT" env DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3 python3-venv python3-pip ca-certificates binutils
fi
[ "$ARCH" = arm64 ] && cp "$(command -v qemu-aarch64-static)" "$ROOT/usr/bin/"
cp /etc/resolv.conf "$ROOT/etc/resolv.conf"

# 2. the sources and the output folder bind mounted; /proc and /sys because ONNX Runtime reads the CPU lists there (without them it aborts at start)
for d in src out proc sys; do mkdir -p "$ROOT/mnt/$d" 2>/dev/null; done
mkdir -p "$ROOT/proc" "$ROOT/sys"
mount --bind "$here" "$ROOT/mnt/src"; mounts+=("$ROOT/mnt/src")
mount --bind "$OUT_DIR" "$ROOT/mnt/out"; mounts+=("$ROOT/mnt/out")
mount -t proc proc "$ROOT/proc"; mounts+=("$ROOT/proc")
mount -t sysfs sysfs "$ROOT/sys"; mounts+=("$ROOT/sys")

# 3. the frozen Python worker
chroot "$ROOT" env OUT_DIR=/mnt/out NUMPY_PIN="$NUMPY_PIN" ORT_PIN="$ORT_PIN" bash /mnt/src/python/freeze.sh

# 4. the worker's own tests on arm64 (numpy, onnxruntime, opencv from the aarch64 wheels), on the models CamOS ships
if [ -n "${TEST_MODELS:-}" ]; then
  mkdir -p "$ROOT/mnt/models"
  mount --bind "$TEST_MODELS" "$ROOT/mnt/models"; mounts+=("$ROOT/mnt/models")
  chroot "$ROOT" env NUMPY_PIN="$NUMPY_PIN" ORT_PIN="$ORT_PIN" bash -c 'set -e; python3 -m venv /tmp/t; . /tmp/t/bin/activate; pip install -q "numpy==$NUMPY_PIN" "onnxruntime${ORT_PIN:+==$ORT_PIN}" opencv-python-headless==4.11.0.86   # the pins of python/freeze.sh: the OCR lines depend on the OpenCV version
    cd /mnt/src/python; CAMOS_MODELS_DIR=/mnt/models python -m unittest -v test_camos_models test_onnx_backend; rm -rf /tmp/t'
fi

# the bootloader of the executable needs little, but it unpacks the Python of this Ubuntu: run it on glibc of this Ubuntu or later
echo "camos_worker_py: needs the glibc of $UBUNTU ($(chroot "$ROOT" ldd --version | awk 'NR==1{v=$NF} END{print v}')) or later"
du -sh "$OUT_DIR"
