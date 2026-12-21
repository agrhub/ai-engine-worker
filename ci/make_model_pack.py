#!/usr/bin/env python3
"""Builds the model pack of the AI worker: model-pack-<pack>.tar.gz holding manifest.json and the model files, from ci/model-pack.json and a folder
with the source files (the models are not in this repository). Prints the size and SHA-256 that go into the release manifest (modelPack), which
is the signed part: the pack itself is checked against it.

    python3 ci/make_model_pack.py <source folder> <output folder>
"""
import hashlib
import io
import json
import os
import sys
import tarfile


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(src, out):
    spec = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model-pack.json"), encoding="utf-8"))
    files = []   # (source path, name in the pack)
    models = []
    for m in spec["models"]:
        entry = {k: m[k] for k in ("id", "backend", "about", "options") if k in m}
        if "classesFrom" in m:   # the class names of a source file (e.g. coco.names) go into the options of the manifest
            names = [x.strip() for x in open(os.path.join(src, m["classesFrom"]), encoding="utf-8").read().splitlines() if x.strip()]
            entry["options"] = dict(entry.get("options") or {}, classes=names)
        entry["sha256"] = {}
        if "file" in m:
            files.append((os.path.join(src, m["from"]), m["file"]))
            entry["file"] = m["file"]
        for k, name in (m.get("files") or {}).items():
            files.append((os.path.join(src, m["from"][k]), name))
        if "files" in m:
            entry["files"] = m["files"]
        for path, name in files[len(files) - (1 if "file" in m else 0) - len(m.get("files") or {}):]:
            if not os.path.isfile(path):
                sys.exit("missing %s" % path)
            entry["sha256"][name] = sha256(path)
        models.append(entry)
    manifest = json.dumps({"schema": 1, "pack": spec["pack"], "models": models}, indent=2).encode()
    os.makedirs(out, exist_ok=True)
    target = os.path.join(out, "model-pack-%s.tar.gz" % spec["pack"])
    with tarfile.open(target, "w:gz") as tar:
        info = tarfile.TarInfo("manifest.json")
        info.size = len(manifest)
        info.mtime = 1767225600
        tar.addfile(info, io.BytesIO(manifest))
        for path, name in files:
            tar.add(path, arcname=name)
    print(json.dumps({"version": spec["pack"], "file": os.path.basename(target), "size": os.path.getsize(target), "sha256": sha256(target)}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
