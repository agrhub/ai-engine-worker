#!/usr/bin/env python3
"""Builds the face pack of CamOS FaceID (agrhub/CamOS#466 step 3): the SeetaFace SDK jar (Java classes and its native libraries) and the
SeetaFace models, which used to be packed into the CamOS war. The host installs the pack from Settings > AI worker into <workerRoot>/face
and adds lib/*.jar to its app; the worker itself does not use it.

    make_face_pack.py --version 2027.01.1 --sdk seeta-sdk-platform-1.2.3.jar --models DIR --out OUT

DIR holds the .csta models (face_detector.csta, face_landmarker_pts5.csta, face_recognizer_light.csta, ...). The archive face-<version>.tar.gz
holds manifest.json (kind "face", the version, the SHA-256 and size of every file), lib/<sdk jar> and models/*.csta.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile

# the models the host opens (FacePack.requiredModels in agrhub-engine-core); the others of DIR are packed too
REQUIRED = ["face_detector.csta", "face_landmarker_pts5.csta", "face_recognizer_light.csta", "gender_predictor.csta", "age_predictor.csta",
            "mask_detector.csta", "fas_first.csta", "fas_second.csta"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", required=True)
    p.add_argument("--sdk", required=True, help="the SeetaFace SDK jar (seeta-sdk-platform-<v>.jar)")
    p.add_argument("--models", required=True, help="the folder of the .csta models")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    models = sorted(f for f in os.listdir(a.models) if f.endswith(".csta"))
    missing = [m for m in REQUIRED if m not in models]
    if missing:
        sys.exit("the models folder lacks %s" % missing)
    if not os.path.basename(a.sdk).endswith(".jar"):
        sys.exit("--sdk is not a jar")

    root = os.path.join(a.out, "face")
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(os.path.join(root, "lib"))
    os.makedirs(os.path.join(root, "models"))
    files = {}
    jar = os.path.basename(a.sdk)
    shutil.copyfile(a.sdk, os.path.join(root, "lib", jar))
    files["lib/" + jar] = None
    for m in models:
        shutil.copyfile(os.path.join(a.models, m), os.path.join(root, "models", m))
        files["models/" + m] = None
    for f in files:
        path = os.path.join(root, f)
        files[f] = {"sha256": sha256(path), "bytes": os.path.getsize(path)}

    manifest = {
        "kind": "face",
        "version": a.version,
        "sdk": jar[:-4],
        "license": "SeetaFace6 (SeetaFace6Open, BSD-2-Clause) and its Java binding",
        "files": files,
    }
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    archive = os.path.join(a.out, "face-%s.tar.gz" % a.version)

    def plain(info):
        # regular files and folders only, no owner names: the host refuses links and does not need the build machine's users
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = 0o755 if info.isdir() else 0o644
        return info

    with tarfile.open(archive, "w:gz", compresslevel=6) as t:
        for n in sorted(os.listdir(root)):
            t.add(os.path.join(root, n), arcname=n, filter=plain)
    print(json.dumps({"file": os.path.basename(archive), "size": os.path.getsize(archive), "sha256": sha256(archive), "version": a.version,
                      "files": len(files)}))


if __name__ == "__main__":
    main()
