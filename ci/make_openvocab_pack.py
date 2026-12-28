#!/usr/bin/env python3
"""Builds the open-vocabulary pack of the worker: one folder per model (the files of an ONNX export of OWL-ViT or OWLv2 as Hugging Face
publishes them, plus onnx/class_head.onnx built here from the export's own weights), a manifest.json with the SHA-256 of every file, and
openvocab-<version>.tar.gz. The worker's openvocab backend runs a model folder with ONNX Runtime (no torch); the CamOS browser loads the
same files for its draft model.

    make_openvocab_pack.py --version 2026.12.1 --out OUT --model owlvit=DIR[,source=Xenova/owlvit-base-patch32] [--model owlv2=DIR...]
                           [--default owlvit] [--vendor DIST]

DIR holds config.json, preprocessor_config.json, the tokenizer files, onnx/model.onnx (fp32, used to build and check the class head),
and optionally onnx/model_fp16.onnx and onnx/model_quantized.onnx (the worker runs model_quantized.onnx on the CPU by default).
DIST is the dist folder of the npm package @huggingface/transformers (the version CamOS's draft engine is written for, 3.8.1): its
transformers.min.js and the onnxruntime-web WebGPU/wasm files go to vendor/ of the pack, so the browser runtime of the draft model is
installed with the pack and is not part of the CamOS war.
Needs numpy, onnx and onnxruntime.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile

FILES = ["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
         "merges.txt", "onnx/model.onnx", "onnx/model_fp16.onnx", "onnx/model_quantized.onnx"]
REQUIRED = ["config.json", "vocab.json", "merges.txt", "onnx/model.onnx", "onnx/model_quantized.onnx"]
VENDOR_FILES = ["transformers.min.js", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"]
HEAD_BIASES = ["class_head.dense0.bias", "class_head.logit_shift.bias", "class_head.logit_scale.bias"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def head_weights(model_path):
    """the (W, B) of dense0, logit_shift and logit_scale of the class head, found in the export by the names of the biases: each bias is added
    to the output of a MatMul whose other input is the weight"""
    import onnx
    from onnx import numpy_helper as nh
    import numpy as np
    m = onnx.load(model_path, load_external_data=True)
    init = {i.name: i for i in m.graph.initializer}
    made_by = {o: n for n in m.graph.node for o in n.output}
    out = []
    for bias in HEAD_BIASES:
        if bias not in init:
            raise SystemExit("%s: no initializer %s (not an OWL-ViT/OWLv2 export?)" % (model_path, bias))
        add = next((n for n in m.graph.node if n.op_type == "Add" and bias in n.input), None)
        mm = add and made_by.get(next(x for x in add.input if x != bias))
        w = mm is not None and mm.op_type == "MatMul" and next((x for x in mm.input if x in init), None)
        if not w:
            raise SystemExit("%s: cannot find the weight of %s" % (model_path, bias))
        out.append((nh.to_array(init[w]).astype(np.float32), nh.to_array(init[bias]).astype(np.float32)))
    return out


def build_head(model_path, head_path):
    """onnx/class_head.onnx: feats [1, N, 768] and query_embeds [1, Q, 512] -> class_embeds [1, N, 512] (normalised) and logits [1, N, Q]
    = (class_embeds . normalise(query) + shift(feats)) * (elu(scale(feats)) + 1), as the class head of OWL-ViT and OWLv2"""
    import numpy as np
    import onnx
    from onnx import helper, TensorProto as T, numpy_helper as nh
    (w0, b0), (w1, b1), (w2, b2) = head_weights(model_path)
    dim_in, dim_q = w0.shape[0], w0.shape[1]
    ini = [nh.from_array(a, n) for a, n in [(w0, "W0"), (w1, "W1"), (w2, "W2"), (b0, "B0"), (b1, "B1"), (b2, "B2"),
                                             (np.array([1e-6], np.float32), "eps"), (np.array([1.0], np.float32), "one")]]
    ini.append(nh.from_array(np.array([-1], np.int64), "ax"))
    N = helper.make_node
    nodes = [
        N("MatMul", ["feats", "W0"], ["d0m"]), N("Add", ["d0m", "B0"], ["d0"]),
        N("MatMul", ["feats", "W1"], ["shm"]), N("Add", ["shm", "B1"], ["shift"]),
        N("MatMul", ["feats", "W2"], ["scm"]), N("Add", ["scm", "B2"], ["scl"]),
        N("ReduceL2", ["d0", "ax"], ["n0"], keepdims=1), N("Add", ["n0", "eps"], ["n0e"]), N("Div", ["d0", "n0e"], ["class_embeds"]),
        N("Elu", ["scl"], ["elu"]), N("Add", ["elu", "one"], ["scale"]),
        N("ReduceL2", ["query_embeds", "ax"], ["nq"], keepdims=1), N("Add", ["nq", "eps"], ["nqe"]), N("Div", ["query_embeds", "nqe"], ["qn"]),
        N("Transpose", ["qn"], ["qt"], perm=[0, 2, 1]),
        N("MatMul", ["class_embeds", "qt"], ["sim"]), N("Add", ["sim", "shift"], ["sh"]), N("Mul", ["sh", "scale"], ["logits"]),
    ]
    g = helper.make_graph(nodes, "owl_class_head",
                          [helper.make_tensor_value_info("feats", T.FLOAT, [1, "N", dim_in]),
                           helper.make_tensor_value_info("query_embeds", T.FLOAT, [1, "Q", dim_q])],
                          [helper.make_tensor_value_info("class_embeds", T.FLOAT, [1, "N", dim_q]),
                           helper.make_tensor_value_info("logits", T.FLOAT, [1, "N", "Q"])], ini)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, head_path)


def check_head(folder):
    """the logits of the full fp32 model and of model features + class head agree (a random picture, two prompts); the largest difference"""
    import numpy as np
    import onnxruntime as ort
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
    import camos_worker as cw
    cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
    size = cw.OPENVOCAB_PROFILES[cfg["model_type"]]["size"]
    full = ort.InferenceSession(os.path.join(folder, "onnx", "model.onnx"), providers=["CPUExecutionProvider"])
    head = ort.InferenceSession(os.path.join(folder, "onnx", "class_head.onnx"), providers=["CPUExecutionProvider"])
    ids, mask = cw.ClipTokenizer(folder).batch(["a photo of a person", "a red car"])
    px = np.random.default_rng(7).standard_normal((1, 3, size, size)).astype(np.float32)
    out = dict(zip([o.name for o in full.get_outputs()], full.run(None, {"input_ids": ids, "attention_mask": mask, "pixel_values": px})))
    feats = out["image_embeds"].reshape(1, -1, out["image_embeds"].shape[-1]).astype(np.float32)
    _, logits = head.run(["class_embeds", "logits"], {"feats": feats, "query_embeds": out["text_embeds"].reshape(1, 2, -1).astype(np.float32)})
    return float(np.abs(logits[0] - out["logits"][0]).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=DIR[,source=REPO]")
    ap.add_argument("--default")
    ap.add_argument("--vendor", help="dist folder of @huggingface/transformers: the browser runtime of the draft model")
    a = ap.parse_args()
    if not a.version.replace(".", "").replace("-", "").isalnum():
        raise SystemExit("bad version %s" % a.version)
    root = os.path.join(a.out, "openvocab")
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root)
    manifest = {"pack": a.version, "kind": "openvocab", "models": {}}
    for spec in a.model:
        name, _, rest = spec.partition("=")
        parts = rest.split(",")
        src, opts = parts[0], dict(p.split("=", 1) for p in parts[1:])
        if not name.replace("-", "").isalnum() or not name.islower():
            raise SystemExit("bad model name %s" % name)
        missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(src, f))]
        if missing:
            raise SystemExit("%s lacks %s" % (src, ", ".join(missing)))
        family = json.load(open(os.path.join(src, "config.json"), encoding="utf-8")).get("model_type")
        if family not in ("owlvit", "owlv2"):
            raise SystemExit("%s is a %s, not owlvit or owlv2" % (src, family))
        dst = os.path.join(root, name)
        os.makedirs(os.path.join(dst, "onnx"))
        for f in FILES:
            if os.path.isfile(os.path.join(src, f)):
                shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
        build_head(os.path.join(dst, "onnx", "model.onnx"), os.path.join(dst, "onnx", "class_head.onnx"))
        diff = check_head(dst)
        print("%s: class head checked against the full model, largest logit difference %.5f" % (name, diff))
        if diff > 0.05:
            raise SystemExit("%s: the class head does not match the model (%.4f)" % (name, diff))
        files = {}
        for d, _, fs in os.walk(dst):
            for f in sorted(fs):
                p = os.path.join(d, f)
                files[os.path.relpath(p, dst).replace(os.sep, "/")] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
        manifest["models"][name] = {"family": family, "license": opts.get("license", "Apache-2.0"), "source": opts.get("source"), "files": files}
    manifest["default"] = a.default or sorted(manifest["models"])[0]
    if manifest["default"] not in manifest["models"]:
        raise SystemExit("the default model %s is not in the pack" % manifest["default"])
    if a.vendor:
        pkg = os.path.join(a.vendor, "..", "package.json")
        missing = [f for f in VENDOR_FILES if not os.path.isfile(os.path.join(a.vendor, f))]
        if missing:
            raise SystemExit("%s lacks %s" % (a.vendor, ", ".join(missing)))
        os.makedirs(os.path.join(root, "vendor"))
        files = {}
        for f in VENDOR_FILES:
            dst = os.path.join(root, "vendor", f)
            shutil.copyfile(os.path.join(a.vendor, f), dst)
            files[f] = {"sha256": sha256(dst), "bytes": os.path.getsize(dst)}
        version = json.load(open(pkg, encoding="utf-8")).get("version") if os.path.isfile(pkg) else None
        manifest["vendor"] = {"package": "@huggingface/transformers", "version": version, "license": "Apache-2.0", "files": files}
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    archive = os.path.join(a.out, "openvocab-%s.tar.gz" % a.version)
    with tarfile.open(archive, "w:gz", compresslevel=6) as t:
        for n in sorted(os.listdir(root)):
            t.add(os.path.join(root, n), arcname=n)
    print(json.dumps({"file": os.path.basename(archive), "size": os.path.getsize(archive), "sha256": sha256(archive), "version": a.version,
                      "default": manifest["default"], "models": sorted(manifest["models"])}))


if __name__ == "__main__":
    main()
