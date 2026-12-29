# ai-engine-worker

The inference worker of the AgrHub AI engine: a small process that runs ONNX models (detection, vehicle, OCR, ...) for a host application
such as CamOS. The host starts one worker per model and device and talks to it in JSON lines on stdin/stdout.

- Protocol: [docs/WORKER-PROTOCOL.md](docs/WORKER-PROTOCOL.md) (contract 1)
- Source: [python/camos_worker.py](python/camos_worker.py)
- Packages: frozen executables (no Python needed on the host) in the [Releases](../../releases) of this repository
- Licence: AGPL-3.0, see [LICENSE](LICENSE). Anybody may use, study, change and redistribute it under that licence.

## Backends and tools

- `onnx`: ONNX Runtime (YOLO, RT-DETR, attribute models) on CPU, DirectML or CUDA; `ocr`: PaddleOCR without Paddle.
- `openvocab`: open-vocabulary detection with OWL-ViT or OWLv2 (Apache-2.0): the queries are text prompts such as `a person wearing a helmet`. Runs
  on ONNX Runtime from a model folder of the open-vocabulary pack (`ci/make_openvocab_pack.py`, installed on request by the host), or with torch and
  transformers (not in the frozen packages) from a Hugging Face model. Options `queries`, `classOf` (-1 = negative query), `classes`, `conf`, `iou`, `threads`,
  `maxDetections`, `model`, `template`; see [the protocol](docs/WORKER-PROTOCOL.md#backends). About 5 s per frame on 4 CPU cores.
- [python/camos_trainer.py](python/camos_trainer.py): trains an RT-DETR detector on a YOLO-format dataset (CPU is enough for small datasets) and
  exports `model.onnx` + `model.json` for the `onnx` backend. See [docs/TRAINER.md](docs/TRAINER.md).

## Packages

| Platform | Flavour | Notes |
|---|---|---|
| `linux-x86_64` | `cpu` | glibc 2.28 or later: Ubuntu 20.04+, Debian 10+, RHEL/Rocky/Alma 8+, Amazon Linux 2023 |
| `linux-arm64` | `cpu` | glibc 2.28 or later, same distributions (Graviton, ARM servers, boards) |

Not supported: glibc older than 2.28 (CentOS 7, Amazon Linux 2) and musl (Alpine). Every CPU package is run by the CI on Ubuntu 20.04, 22.04,
24.04, Debian 11, 12, Rocky Linux 8, 9 and Amazon Linux 2023, on x86-64 and arm64, before it is released.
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

Release packages are built by the CI ([.github/workflows/build.yml](.github/workflows/build.yml)): `ci/build.sh` in a `manylinux_2_28`
container of each architecture (glibc 2.28, a python-build-standalone Python), then `ci/smoke-test.sh` runs the executable on every
distribution of the test matrix. The same build by hand, with Docker:

```
docker run --rm -v "$PWD:/src" -w /src quay.io/pypa/manylinux_2_28_x86_64 bash ci/build.sh     # or manylinux_2_28_aarch64
```

Older ways, kept for local work: `build-release.sh` (an Ubuntu chroot by debootstrap, `UBUNTU=jammy` or `focal`; the package then needs the
glibc of that Ubuntu) and `ORT_PKG=onnxruntime-gpu python/freeze.sh` for the CUDA flavour. `TEST_MODELS=<folder of .onnx models>` runs the
model tests inside `build-release.sh`.
The numpy and OpenCV versions are pinned in `python/freeze.sh`: the OCR results depend on them.
