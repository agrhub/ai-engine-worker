# Releasing

## Version and tag

`VERSION` in `python/camos_worker.py` is the worker version; the release tag is `v<VERSION>`. The protocol contract is `CONTRACT` in the same file.

## Assets of a release

```
ai-engine-worker-<version>-linux-x86_64-cpu.tar.gz      contains linux-x86_64/cpu/camos_worker_py + THIRD_PARTY_NOTICES_python.txt
ai-engine-worker-<version>-linux-arm64-cpu.tar.gz       contains linux-arm64/cpu/camos_worker_py + notices
ai-engine-worker-<version>-linux-x86_64-cuda.tar.gz     optional, 1.2 GB or more
manifest.json
manifest.json.sig
```

The folder inside the archive is the layout a host expects: `<workerRoot>/<platform>/<flavour>/camos_worker_py`.

## manifest.json

```json
{
  "schema": 1,
  "version": "0.1.0",
  "contract": { "min": 1, "max": 1 },
  "released": "2026-12-13",
  "packages": [
    {
      "platform": "linux-x86_64",
      "flavour": "cpu",
      "file": "ai-engine-worker-0.1.0-linux-x86_64-cpu.tar.gz",
      "size": 80000000,
      "sha256": "<hex>",
      "glibc": "2.28",
      "needs": []
    }
  ],
  "modelPack": {
    "version": "2026.12.1",
    "url": "https://store.agrhub.com/<path>/model-pack-2026.12.1.tar.gz",
    "size": 145443887,
    "sha256": "<hex>"
  },
  "openvocabPack": {
    "version": "2026.12.1",
    "url": "https://store.agrhub.com/<path>/openvocab-2026.12.1.tar.gz",
    "size": 969628684,
    "sha256": "<hex>",
    "default": "owlvit"
  },
  "facePack": {
    "version": "2027.01.1",
    "url": "https://store.agrhub.com/<path>/face-2027.01.1.tar.gz",
    "size": 144410099,
    "sha256": "<hex>"
  }
}
```

- `modelPack`: the built-in models this worker version goes with (see docs/WORKER-PROTOCOL.md, Built-in models). Some models are AgrHub's own,
  so the pack is not a GitHub asset: it is hosted on store.agrhub.com. It is covered by the same signature as the packages (its SHA-256 is in
  the signed manifest). The host installs the worker and the pack together and updates both with the worker.

- `openvocabPack`: the open-vocabulary pack (OWL-ViT, later OWLv2 or another family), hosted on store.agrhub.com like the model pack and
  covered by the same signature, but installed only on request (about 1 GB): custom models need it, cameras do not. Built by
  `ci/make_openvocab_pack.py` from an ONNX export as Hugging Face publishes it (it adds `onnx/class_head.onnx`, checked against the full model,
  and `manifest.json` with the SHA-256 of every file). The archive holds `manifest.json`, one folder per model and `vendor/` (the browser runtime
  of the CamOS draft model: transformers.js and the onnxruntime-web files, so no AI library is packed into the CamOS war); `default` names the model the
  host uses. A newer family is a new pack version: the worker and the host need no change while the family is one the worker knows (owlvit, owlv2).
- `facePack`: the face pack of CamOS FaceID (agrhub/CamOS#466): the SeetaFace SDK jar (Java classes and its native libraries) and the
  SeetaFace models, which used to be packed into the CamOS war. Hosted on store.agrhub.com and covered by the same signature; installed
  only on request (FaceID needs it, the worker does not use it) into `<workerRoot>/face`. Built by `ci/make_face_pack.py`: the archive holds
  `manifest.json` (`kind` "face", `version`, the SHA-256 and size of every file), `lib/<sdk>.jar` and `models/*.csta`.
- `extras`: packages that go with this worker version but are installed only on request, one entry per id, platform and flavour:
  `{"id": "trainer", "version": "0.4.0", "platform": "linux-x86_64", "flavour": "cpu", "file": "ai-engine-worker-trainer-0.4.0-linux-x86_64-cpu.tar.gz",
  "size": <bytes>, "sha256": "<hex>", "glibc": "2.28", "run": "camos_trainer/camos_trainer", "needs": []}`. The archive holds
  `<platform>/<flavour>/...` only (no links), `run` is the executable inside that folder; the host runs `run --version` before it swaps the package
  in. `trainer` is the trainer of custom models (docs/TRAINER.md, The trainer pack), built by `ci/build_trainer.sh` (`trainer-<arch>` artifacts).
- `platform`: `linux-x86_64`, `linux-arm64` (the same names `WorkerLocator` uses).
- `flavour`: `cpu`, `cuda`. A `cuda` package lists what the host must provide in `needs` (for example `nvidia-driver>=525`, `cuda12`, `cudnn9`).
- `contract`: the range of protocol contracts this worker speaks. A host refuses a package whose range does not contain the contract it speaks.
- `glibc`: the least glibc the package runs on.

## Signing

`manifest.json.sig` is the raw Ed25519 signature (base64) of the exact bytes of `manifest.json`. The public key is `release-signing.pub` in this
repository (PEM). The private key is never stored in this repository. Because the manifest carries the SHA-256 of every package, verifying
the manifest and then each file is enough.

```
openssl pkeyutl -sign -rawin -inkey release-signing.pem -in manifest.json | base64 -w0 > manifest.json.sig
openssl pkeyutl -verify -rawin -pubin -inkey release-signing.pub -in manifest.json -sigfile <(base64 -d manifest.json.sig)
```

## Steps

1. Set `VERSION`, push, and wait for the `build` workflow: it builds both CPU packages on glibc 2.28 and runs them on every distribution of
   the test matrix. Release only a run where every job passed. Take its archives with `gh run download <run id> -n worker-x86_64 -n worker-aarch64`;
   `glibc.txt` in each artifact is the glibc of the build (the `glibc` of the manifest).
2. Build the model pack when it changed (`python3 ci/make_model_pack.py <folder of the source models> <out>`, set `pack` in
   `ci/model-pack.json` first), upload it to store.agrhub.com, and put its version, URL, size and SHA-256 in `modelPack`.
   Build the open-vocabulary pack when it changed (`python3 ci/make_openvocab_pack.py --version <v> --out <out> --model owlvit=<folder>,source=<repo> --vendor <node_modules/@huggingface/transformers/dist of version 3.8.1>`),
   upload it next to the model pack and put its version, URL, size, SHA-256 and default model in `openvocabPack`.
   Build the face pack when it changed (`python3 ci/make_face_pack.py --version <v> --sdk seeta-sdk-platform-<v>.jar --models <folder of the .csta models> --out <out>`),
   upload it next to the model pack and put its version, URL, size and SHA-256 in `facePack`.
3. Write `manifest.json`, sign it on the maintainer's machine (the private key is never given to the CI), check the signature with the public key.
4. `gh release create v<VERSION> <assets...> --title "Worker <VERSION>" --notes-file <notes>`.
5. Download the assets of the release again and check every SHA-256 against the manifest.
