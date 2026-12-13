"""Tests of the onnx backend of camos_worker.py. They need numpy, onnxruntime and opencv, and the benchmark files of CamOS/docs/bench
(models and frames): set CAMOS_BENCH_DIR to the folder that holds yolo11n_640.onnx, yolo11n_640_o17.onnx, frames50.bgr (1280x720 BGR frames)
det_ort_cpu_yolo640.json, rtdetr_r18_640.onnx and det_ort_cpu_rtdetr.json (the detections of the benchmark, frame i of the file is frame i + 10 of frames50.bgr). Without them the tests
are skipped.

    CAMOS_BENCH_DIR=... python -m unittest test_onnx_backend
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402

BENCH = os.environ.get("CAMOS_BENCH_DIR")
W, H = 1280, 720


def _iou(a, c):
    x1, y1, x2, y2 = max(a[0], c[0]), max(a[1], c[1]), min(a[2], c[2]), min(a[3], c[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (c[2] - c[0]) * (c[3] - c[1]) - i + 1e-9)


@unittest.skipUnless(BENCH and "onnx" in cw.BACKENDS and os.path.isfile(os.path.join(BENCH or "", "frames50.bgr")),
                     "no onnx backend or no CAMOS_BENCH_DIR with the benchmark files")
class OnnxBackendTest(unittest.TestCase):

    def frame(self, i):
        with open(os.path.join(BENCH, "frames50.bgr"), "rb") as f:
            f.seek(i * W * H * 3)
            return {"format": "bgr24", "width": W, "height": H, "data": f.read(W * H * 3)}

    def model(self, name, **options):
        o = {"path": os.path.join(BENCH, name), "device": "cpu"}
        o.update(options)
        return cw.OnnxBackend(o)

    def test_the_opset_is_read_from_the_file(self):
        self.assertEqual(18, cw.onnx_opset(os.path.join(BENCH, "yolo11n_640.onnx")))
        self.assertEqual(17, cw.onnx_opset(os.path.join(BENCH, "yolo11n_640_o17.onnx")))

    def test_yolo_finds_what_the_benchmark_found(self):
        b = self.model("yolo11n_640.onnx")
        self.assertEqual(640, b.size)
        self.assertEqual("yolo", b.decoder)
        with open(os.path.join(BENCH, "det_ort_cpu_yolo640.json")) as f:
            ref = json.load(f)
        for k in (0, 1):
            got = b.infer(self.frame(10 + k))
            px = [(d["classId"], [d["box"][0] * W, d["box"][1] * H, (d["box"][0] + d["box"][2]) * W, (d["box"][1] + d["box"][3]) * H]) for d in got]
            self.assertEqual(len(ref[k]), len(got))
            for det in ref[k]:
                self.assertTrue(any(c == det[0] and _iou(box, det[2:]) > 0.9 for c, box in px), "missing %s" % (det,))
            for d in got:   # the shape of the answer: fractions of the frame, a label, a class id
                self.assertTrue(all(0.0 <= v <= 1.0 for v in d["box"]))
                self.assertEqual("person", d["label"]) if d["classId"] == 0 else None

    def test_rtdetr_finds_what_the_benchmark_found(self):
        b = self.model("rtdetr_r18_640.onnx")
        self.assertEqual("rtdetr", b.decoder)
        with open(os.path.join(BENCH, "det_ort_cpu_rtdetr.json")) as f:
            ref = json.load(f)
        for k in (0, 1):
            got = b.infer(self.frame(10 + k))
            px = [(d["classId"], [d["box"][0] * W, d["box"][1] * H, (d["box"][0] + d["box"][2]) * W, (d["box"][1] + d["box"][3]) * H]) for d in got]
            self.assertEqual(len(ref[k]), len(got))
            for det in ref[k]:
                self.assertTrue(any(c == det[0] and _iou(box, det[2:]) > 0.9 for c, box in px), "missing %s" % (det,))

    def test_the_frame_formats_give_the_same_answer(self):
        import cv2
        import numpy as np
        b = self.model("yolo11n_640.onnx")
        f = self.frame(10)
        bgr = b.infer(f)
        img = np.frombuffer(f["data"], dtype=np.uint8).reshape(H, W, 3)
        rgb = dict(f, format="rgb24", data=np.ascontiguousarray(img[:, :, ::-1]).tobytes())
        self.assertEqual(bgr, b.infer(rgb))
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.assertTrue(ok)
        jpeg = b.infer({"format": "jpeg", "data": jpg.tobytes()})
        self.assertAlmostEqual(len(bgr), len(jpeg), delta=2)   # JPEG changes pixels a little
        with self.assertRaises(cw.WorkerError) as e:
            b.infer({"format": "bgr24", "width": 10, "height": 10, "data": b"\0" * 5})
        self.assertEqual("BAD_FRAME", e.exception.code)

    def test_the_worker_loads_and_infers_through_the_protocol(self):
        w = cw.Worker()
        ans = w.handle({"id": 1, "op": "load", "model": "y", "backend": "onnx", "device": "cpu", "path": os.path.join(BENCH, "yolo11n_640.onnx")})
        self.assertTrue(ans["ok"], ans)
        import base64
        ans = w.handle({"id": 2, "op": "infer", "model": "y", "ts": 77,
                        "frame": {"format": "bgr24", "width": W, "height": H, "b64": base64.b64encode(self.frame(10)["data"]).decode()}})
        self.assertTrue(ans["ok"], ans)
        json.dumps(ans)   # the answer goes out as JSON: numpy numbers in it would fail here, as they did in a real run
        self.assertEqual(77, ans["ts"])
        self.assertGreater(len(ans["detections"]), 5)
        self.assertEqual(1, w.handle({"id": 3, "op": "stats"})["frames"])

    def test_the_worker_process_answers_a_frame_on_stdout(self):
        import base64
        import subprocess
        lines = [json.dumps({"id": 1, "op": "load", "model": "y", "backend": "onnx", "device": "cpu", "path": os.path.join(BENCH, "yolo11n_640.onnx")}),
                 json.dumps({"id": 2, "op": "infer", "model": "y", "ts": 5,
                             "frame": {"format": "bgr24", "width": W, "height": H, "b64": base64.b64encode(self.frame(10)["data"]).decode()}}),
                 json.dumps({"id": 3, "op": "shutdown"})]
        p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "camos_worker.py")],
                           input=("\n".join(lines) + "\n").encode(), capture_output=True, timeout=300)
        answers = [json.loads(x) for x in p.stdout.decode().splitlines()]
        self.assertEqual(3, len(answers), p.stderr.decode()[-500:])
        self.assertTrue(answers[1]["ok"], answers[1])
        self.assertEqual(15, len(answers[1]["detections"]))

    def test_an_answer_that_is_not_json_is_an_error_not_the_end_of_the_worker(self):
        import io
        import numpy as np
        class Bad(object):
            def infer(self, frame):
                return [{"label": "x", "confidence": np.float32(0.5), "box": [0, 0, 1, 1]}]
        w = cw.Worker()
        w.models["bad"] = Bad()
        old_in, old_out = sys.stdin, sys.stdout
        sys.stdin = io.StringIO(json.dumps({"id": 1, "op": "infer", "model": "bad", "frame": {"format": "bgr24", "width": 1, "height": 1, "b64": "AAAA"}}) + "\n"
                                + json.dumps({"id": 2, "op": "ping"}) + "\n")
        sys.stdout = io.StringIO()
        try:
            orig = cw.Worker
            cw.Worker = lambda: w
            cw.main()
            out = sys.stdout.getvalue().splitlines()
        finally:
            cw.Worker = orig
            sys.stdin, sys.stdout = old_in, old_out
        first, second = json.loads(out[0]), json.loads(out[1])
        self.assertFalse(first["ok"])
        self.assertEqual("INTERNAL", first["error"])
        self.assertTrue(second["ok"], "the worker went on")

    def test_a_missing_file_and_a_device_it_does_not_know_are_refused(self):
        with self.assertRaises(cw.WorkerError) as e:
            cw.OnnxBackend({"path": os.path.join(BENCH, "none.onnx"), "device": "cpu"})
        self.assertEqual("BAD_MODEL", e.exception.code)
        with self.assertRaises(cw.WorkerError) as e:
            cw.OnnxBackend({"path": os.path.join(BENCH, "yolo11n_640.onnx"), "device": "tpu"})
        self.assertEqual("NO_DEVICE", e.exception.code)

    def test_a_model_newer_than_the_device_takes_is_refused_with_the_way_out(self):
        # DirectML takes up to opset 17: the opset 18 export of YOLO11 is refused before the runtime fails on it
        with self.assertRaises(cw.WorkerError) as e:
            cw.OnnxBackend({"path": os.path.join(BENCH, "yolo11n_640.onnx"), "device": "dml", "maxOpset": 17})
        self.assertEqual("BAD_MODEL", e.exception.code)
        self.assertIn("opset 17", e.exception.message)

    @unittest.skipUnless("onnx" in cw.BACKENDS and cw._has("DmlExecutionProvider"), "no DirectML here")
    def test_directml_takes_the_opset_17_export_and_agrees_with_the_cpu(self):
        gpu = self.model("yolo11n_640_o17.onnx", device="dml")
        cpu = self.model("yolo11n_640_o17.onnx")
        f = self.frame(10)
        a, b = gpu.infer(f), cpu.infer(f)
        self.assertAlmostEqual(len(a), len(b), delta=2)


class OpsetOfTheRuntimeTest(unittest.TestCase):
    """no files needed: the opset an old ONNX Runtime (the last one for Python 3.8 is 1.19, boards often have 1.16) takes"""

    def test_the_opset_follows_the_version(self):
        self.assertEqual(21, cw.ort_opset_max("1.20.0"))
        self.assertEqual(21, cw.ort_opset_max("1.18.1"))
        self.assertEqual(20, cw.ort_opset_max("1.17.3"))
        self.assertEqual(19, cw.ort_opset_max("1.16.3"))
        self.assertEqual(19, cw.ort_opset_max("1.15.0"))
        self.assertEqual(18, cw.ort_opset_max("1.14.1"))
        self.assertEqual(16, cw.ort_opset_max("1.10.0"))
        self.assertEqual(21, cw.ort_opset_max("dev"), "an unknown version string is not a reason to refuse models")

    def test_the_worker_source_is_python_3_8(self):
        import ast
        here = os.path.dirname(os.path.abspath(__file__))
        for name in ("camos_worker.py", "test_onnx_backend.py"):
            with open(os.path.join(here, name), encoding="utf-8") as f:
                ast.parse(f.read(), filename=name, feature_version=(3, 8))


if __name__ == "__main__":
    unittest.main()
