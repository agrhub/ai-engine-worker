"""Writes the files of ci/smoke-test.sh into a folder: tiny.onnx (a 64x64 detector whose output has the shape of an Ultralytics YOLOv8/11 one,
[1, 84, 4096]: the onnx backend reads it as a COCO detector), and requests.jsonl, the requests the smoke test sends (@DIR@ stands for the folder,
replaced by the test). The model's numbers mean nothing: the test checks that the executable loads numpy, ONNX Runtime and OpenCV on the host
and answers every request, not what it finds.

    python make_smoke.py <folder>
"""
import base64
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def tiny_model(path):
    rng = np.random.default_rng(7)
    w = numpy_helper.from_array(rng.normal(0, 0.1, (84, 3, 1, 1)).astype(np.float32), "w")
    shape = numpy_helper.from_array(np.array([1, 84, 64 * 64], dtype=np.int64), "shape")
    graph = helper.make_graph(
        [helper.make_node("Conv", ["images", "w"], ["c"]), helper.make_node("Reshape", ["c", "shape"], ["output0"])],
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 84, 64 * 64])],
        [w, shape])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main(folder):
    os.makedirs(folder, exist_ok=True)
    tiny_model(os.path.join(folder, "tiny.onnx"))
    frame = np.random.default_rng(3).integers(0, 255, (48, 64, 3), dtype=np.uint8)   # a 64x48 bgr24 frame: the letterbox resizes it
    b64 = base64.b64encode(frame.tobytes()).decode("ascii")
    reqs = [
        {"id": 1, "op": "hello"},
        {"id": 2, "op": "load", "model": "n", "backend": "null", "device": "cpu", "options": {"fixed": []}},
        {"id": 3, "op": "infer", "model": "n", "ts": 1, "frame": {"format": "bgr24", "width": 64, "height": 48, "b64": b64}},
        {"id": 4, "op": "load", "model": "t", "backend": "onnx", "device": "cpu", "path": "@DIR@/tiny.onnx", "options": {"threads": 1}},
        {"id": 5, "op": "infer", "model": "t", "ts": 2, "frame": {"format": "bgr24", "width": 64, "height": 48, "b64": b64}},
        {"id": 6, "op": "stats"},
        {"id": 7, "op": "shutdown"},
    ]
    with open(os.path.join(folder, "requests.jsonl"), "w") as f:
        for r in reqs:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
