# ai-engine-worker

The inference worker of the AgrHub AI engine: a small process that runs ONNX models (detection, vehicle, OCR, ...) for a host application
such as CamOS. The host starts one worker per model and device and talks to it in JSON lines on stdin/stdout.

- Protocol: [docs/WORKER-PROTOCOL.md](docs/WORKER-PROTOCOL.md) (contract 1)
- Source: [python/camos_worker.py](python/camos_worker.py)
- Packages: frozen executables (no Python needed on the host) in the [Releases](../../releases) of this repository
- Licence: AGPL-3.0, see [LICENSE](LICENSE). Anybody may use, study, change and redistribute it under that licence.

## Packages

| Platform | Flavour | Notes |
|---|---|---|
| `linux-x86_64` | `cpu` | glibc 2.35 or later (built on Ubuntu 22.04) |
| `linux-arm64` | `cpu` | glibc 2.35 or later (Graviton, ARM servers, boards) |
| `linux-x86_64` | `cuda` | 1.2 GB or more; the host provides the NVIDIA driver (525+), CUDA 12 runtime, cuBLAS and cuDNN 9 |

Every release has a `manifest.json` (versions, platforms, flavours, sizes, SHA-256 of each package, the lowest and highest protocol contract it
speaks) and `manifest.json.sig`, an Ed25519 signature of it. The public key is [release-signing.pub](release-signing.pub). A host must check the
signature and the SHA-256 before it runs a downloaded package. See [RELEASING.md](RELEASING.md).

## Use it by hand

```
tar xzf ai-engine-worker-<version>-linux-x86_64-cpu.tar.gz
./linux-x86_64/cpu/camos_worker_py        # reads JSON lines on stdin, see the protocol
```

CamOS finds the worker in `camos.ai.workerRoot/<platform>/<flavour>/camos_worker_py`, and its AI settings can download and update the package.

## Build

```
ARCH=amd64 OUT_DIR=./release-x86 bash build-release.sh      # x86-64, needs root, debootstrap, network
ARCH=arm64 OUT_DIR=./release-arm64 bash build-release.sh    # arm64 under qemu-user-static (about 15 minutes)
ORT_PKG=onnxruntime-gpu python/freeze.sh                    # CUDA flavour, on a machine with the same glibc base
```

`TEST_MODELS=<folder of .onnx models>` runs the model tests inside the build. A failing test fails the build.
The numpy and OpenCV versions are pinned in `python/freeze.sh`: the OCR results depend on them.
