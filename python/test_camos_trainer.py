"""Tests of camos_trainer.py. The metric tests need numpy only; the training tests need torch, transformers, onnxruntime and opencv, and
the base model PekingU/rtdetr_r18vd from the Hugging Face hub (or its cache): they are skipped when the model cannot be fetched. A tiny
synthetic dataset (coloured rectangles on noise) is trained for 2 epochs on the CPU at size 160: about a minute.

    python -m unittest test_camos_trainer
"""
import base64
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camos_trainer as ct  # noqa: E402

try:
    import numpy as np
    import cv2
    import onnxruntime as ort
    import torch  # noqa: F401
    import transformers  # noqa: F401
    import yaml  # noqa: F401
    READY = True
except ImportError:
    READY = False

COLORS = [(0, 0, 220), (220, 60, 0)]   # BGR: red, blue


def make_dataset(d, train=24, val=8, test=0, size=160, seed=1):
    rnd, rng = random.Random(seed), np.random.RandomState(seed)
    with open(os.path.join(d, "data.yaml"), "w") as f:
        f.write("names:\n  0: red\n  1: blue\n")
    for split, n in (("train", train), ("val", val), ("test", test)):
        if not n:
            continue
        os.makedirs(os.path.join(d, "images", split))
        os.makedirs(os.path.join(d, "labels", split))
        for i in range(n):
            img = rng.randint(60, 140, (size, size, 3)).astype(np.uint8)
            rows = []
            for _ in range(rnd.randint(1, 2)):
                c, w, h = rnd.randint(0, 1), rnd.randint(size // 5, size // 2), rnd.randint(size // 5, size // 2)
                x, y = rnd.randint(0, size - w), rnd.randint(0, size - h)
                cv2.rectangle(img, (x, y), (x + w, y + h), COLORS[c], -1)
                rows.append("%d %.5f %.5f %.5f %.5f" % (c, (x + w / 2.0) / size, (y + h / 2.0) / size, w / float(size), h / float(size)))
            cv2.imwrite(os.path.join(d, "images", split, "%s%03d.jpg" % (split, i)), img)
            with open(os.path.join(d, "labels", split, "%s%03d.txt" % (split, i)), "w") as f:
                f.write("\n".join(rows) + "\n")


def events(text):
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def run(*args):
    return subprocess.run([sys.executable, os.path.join(HERE, "camos_trainer.py")] + list(args), capture_output=True, text=True, timeout=600)


class MetricsTest(unittest.TestCase):

    def test_decode_is_the_worker_rtdetr_decode(self):
        logits = [[5.0, -5.0], [-5.0, 0.0], [-9.0, -9.0]]
        boxes = [[0.5, 0.5, 0.2, 0.2], [0.95, 0.5, 0.3, 0.2], [0.5, 0.5, 0.1, 0.1]]
        out = ct.decode_rtdetr(logits, boxes, 0.25)
        self.assertEqual([0, 1], [o[0] for o in out])
        self.assertAlmostEqual(0.4, out[0][2])   # cx - w / 2
        self.assertAlmostEqual(1.0, out[1][4])   # clipped to the image

    def test_perfect_predictions(self):
        gts = [[(0, 0.1, 0.1, 0.5, 0.5)], [(1, 0.2, 0.2, 0.9, 0.9)]]
        preds = [[(0, 0.9, 0.1, 0.1, 0.5, 0.5)], [(1, 0.8, 0.2, 0.2, 0.9, 0.9)]]
        mp, m50, ap = ct.coco_map(preds, gts, 2)
        self.assertAlmostEqual(1.0, mp)
        self.assertAlmostEqual(1.0, m50)

    def test_nothing_found(self):
        mp, m50, ap = ct.coco_map([[]], [[(0, 0.1, 0.1, 0.5, 0.5)]], 1)
        self.assertEqual((0.0, 0.0), (mp, m50))

    def test_a_loose_box_counts_at_50_not_at_95(self):
        mp, m50, _ = ct.coco_map([[(0, 0.9, 0.1, 0.1, 0.5, 0.45)]], [[(0, 0.1, 0.1, 0.5, 0.5)]], 1)   # IoU 0.875
        self.assertAlmostEqual(1.0, m50)
        self.assertTrue(0.4 < mp < 0.9)

    def test_misses_say_why(self):
        gts = [[(0, 0.0, 0.0, 0.2, 0.2), (0, 0.3, 0.3, 0.5, 0.5), (0, 0.6, 0.6, 0.8, 0.8), (0, 0.8, 0.0, 1.0, 0.1)]]
        preds = [[(0, 0.9, 0.0, 0.0, 0.2, 0.2),        # found
                  (0, 0.1, 0.3, 0.3, 0.5, 0.5),        # right class, under conf
                  (1, 0.7, 0.6, 0.6, 0.8, 0.8),        # another class
                  (1, 0.6, 0.0, 0.5, 0.1, 0.9)]]       # a false positive elsewhere
        m = ct.build_metrics("val", ["a.jpg"], preds, gts, ["x", "y"], 0.25)
        self.assertEqual(["missed", "wrong_class", "low_confidence"], [x["kind"] for x in m["misses"]])   # worst first
        self.assertEqual(["x", "x", "x"], [x["label"] for x in m["misses"]])
        c = m["perClass"][0]
        self.assertEqual((4, 1, 0, 3), (c["gt"], c["tp"], c["fp"], c["fn"]))
        self.assertEqual({"a.jpg"}, {f["image"] for f in m["falsePositives"]})
        self.assertEqual(2, len(m["falsePositives"]))
        for k in ("split", "images", "conf", "iou", "map", "map50", "perClass", "misses", "falsePositives", "suggested", "curve"):
            self.assertIn(k, m)

    def test_suggested_threshold_is_the_best_f1(self):
        # class x: 3 real boxes found with low scores (0.12-0.18), one false positive at 0.10; class y: one box at 0.6, a false positive at 0.3
        gts = [[(0, 0.0, 0.0, 0.2, 0.2), (0, 0.3, 0.3, 0.5, 0.5), (0, 0.6, 0.6, 0.8, 0.8), (1, 0.0, 0.6, 0.2, 0.8)]]
        preds = [[(0, 0.18, 0.0, 0.0, 0.2, 0.2), (0, 0.15, 0.3, 0.3, 0.5, 0.5), (0, 0.12, 0.6, 0.6, 0.8, 0.8), (0, 0.10, 0.8, 0.0, 1.0, 0.1),
                  (1, 0.6, 0.0, 0.6, 0.2, 0.8), (1, 0.3, 0.5, 0.0, 0.7, 0.1)]]
        s = ct.threshold_sweep(preds, gts, ["x", "y"])[1]
        x, y = s["perClass"]
        self.assertEqual(("x", 0.12, 1.0, 1.0), (x["name"], x["threshold"], x["precision"], x["recall"]))   # above 0.10, at or under 0.12
        self.assertEqual(0.6, y["threshold"])   # the highest of the thresholds that drop the false positive at 0.3 and keep the box at 0.6
        self.assertEqual(0.12, s["threshold"])   # all classes: 4 of 4 boxes, one false positive left (0.3) — better F1 than at 0.31
        self.assertEqual(1.0, s["overall"]["recall"])

    def test_sweep_points(self):
        gts = [[(0, 0.0, 0.0, 0.2, 0.2), (0, 0.3, 0.3, 0.5, 0.5)]]
        preds = [[(0, 0.5, 0.0, 0.0, 0.2, 0.2), (0, 0.2, 0.3, 0.3, 0.5, 0.5)]]
        curve, s = ct.threshold_sweep(preds, gts, ["x"])
        ts = curve["thresholds"]
        self.assertEqual((0.05, 0.95, 91), (ts[0], ts[-1], len(ts)))
        r = curve["perClass"][0]["recall"]
        self.assertEqual((1.0, 1.0, 0.5, 0.5, 0.0), (r[ts.index(0.05)], r[ts.index(0.2)], r[ts.index(0.21)], r[ts.index(0.5)], r[ts.index(0.51)]))
        self.assertEqual(0.2, s["threshold"])   # both boxes, nothing wrong: the highest threshold keeping both
        p = curve["perClass"][0]["precision"]
        self.assertEqual((1.0, 1.0), (p[ts.index(0.2)], p[ts.index(0.5)]))
        self.assertIsNone(p[ts.index(0.51)])   # no box at all above 0.5: undefined, not 0

    def test_no_box_of_a_class_gives_no_suggestion(self):
        s = ct.threshold_sweep([[(0, 0.5, 0.0, 0.0, 0.2, 0.2)]], [[]], ["x"])[1]
        self.assertIsNone(s["threshold"])
        self.assertIsNone(s["perClass"][0]["threshold"])


@unittest.skipUnless(READY, "needs torch, transformers, onnxruntime, opencv, pyyaml")
class TrainerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="camos_trainer_test")
        cls.ds = os.path.join(cls.tmp, "ds")
        os.makedirs(cls.ds)
        make_dataset(cls.ds, test=4)
        cls.out = os.path.join(cls.tmp, "out")
        t0 = time.time()
        cls.p = run("train", "--dataset", cls.ds, "--out", cls.out, "--epochs", "2", "--size", "160", "--batch", "4", "--threads", "4")
        cls.seconds = time.time() - t0
        err = cls.p.stderr.lower()
        if cls.p.returncode != 0 and ("connectionerror" in err or "offline" in err or "couldn't connect" in err or "can't load" in err):
            raise unittest.SkipTest("the base model cannot be fetched: %s" % cls.p.stderr[-300:])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_train_events(self):
        self.assertEqual(0, self.p.returncode, self.p.stderr[-2000:])
        ev = events(self.p.stdout)   # stdout is events only
        self.assertEqual(["start", "estimate", "epoch", "epoch", "done"], [e["event"] for e in ev])
        s = ev[0]
        self.assertEqual((["red", "blue"], 24, 8, 2, 4, 160, "cpu", ct.BASE), (s["classes"], s["trainImages"], s["valImages"], s["epochs"], s["batch"], s["size"], s["device"], s["base"]))
        self.assertGreater(ev[1]["secPerStep"], 0)
        self.assertGreater(ev[1]["totalSec"], 0)
        for i, e in enumerate(ev[2:4], 1):
            for k in ("epoch", "epochs", "loss", "valLoss", "map", "map50", "elapsedSec", "etaSec"):
                self.assertIn(k, e)
            self.assertEqual((i, 2), (e["epoch"], e["epochs"]))
        d = ev[4]
        self.assertEqual(os.path.join(self.out, "model.onnx"), d["onnx"])
        self.assertEqual(os.path.join(self.out, "model.json"), d["modelJson"])
        for k in ("map", "map50", "elapsedSec"):
            self.assertIn(k, d)

    def test_progress_json(self):
        with open(os.path.join(self.out, "progress.json")) as f:
            p = json.load(f)
        self.assertEqual("done", p["last"]["event"])
        self.assertEqual([1, 2], [e["epoch"] for e in p["history"]])
        self.assertFalse(os.path.exists(os.path.join(self.out, "progress.json.tmp")))

    def test_model_json_and_onnx(self):
        with open(os.path.join(self.out, "model.json")) as f:
            m = json.load(f)
        for k in ("classes", "decoder", "input", "conf", "base", "epochs", "map", "map50", "trainedAt"):
            self.assertIn(k, m)
        self.assertEqual(("rtdetr", 160, ["red", "blue"], 2), (m["decoder"], m["input"], m["classes"], m["epochs"]))
        sess = ort.InferenceSession(os.path.join(self.out, "model.onnx"), providers=["CPUExecutionProvider"])
        self.assertEqual("pixel_values", sess.get_inputs()[0].name)
        self.assertEqual(["logits", "pred_boxes"], [o.name for o in sess.get_outputs()])
        logits, boxes = sess.run(None, {"pixel_values": np.zeros((1, 3, 160, 160), np.float32)})
        self.assertEqual(2, logits.shape[-1])
        self.assertEqual(4, boxes.shape[-1])
        self.assertEqual(17, __import__("camos_worker").onnx_opset(os.path.join(self.out, "model.onnx")))

    def test_metrics_json(self):
        with open(os.path.join(self.out, "metrics.json")) as f:
            m = json.load(f)
        self.assertEqual(("val", 8, 0.25, 0.5), (m["split"], m["images"], m["conf"], m["iou"]))
        self.assertEqual(["red", "blue"], [c["name"] for c in m["perClass"]])
        for c in m["perClass"]:
            for k in ("gt", "tp", "fp", "fn", "precision", "recall", "ap50"):
                self.assertIn(k, c)
            self.assertEqual(c["gt"], c["tp"] + c["fn"])
        for x in m["misses"]:
            self.assertIn(x["kind"], ("missed", "wrong_class", "low_confidence"))
            self.assertEqual(4, len(x["box"]))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "metrics.test.json")))   # a test split: its own file

    def test_eval_command(self):
        out = os.path.join(self.tmp, "ev")
        p = run("eval", "--model", os.path.join(self.out, "model.onnx"), "--model-json", os.path.join(self.out, "model.json"), "--dataset", self.ds,
                "--split", "test", "--out", out)
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        ev = events(p.stdout)
        self.assertEqual(1, len(ev))
        self.assertEqual(("metrics", "test", 4), (ev[0]["event"], ev[0]["split"], ev[0]["images"]))
        with open(os.path.join(out, "metrics.json")) as f:
            self.assertEqual("test", json.load(f)["split"])

    def test_the_worker_loads_the_exported_model(self):
        import camos_worker as cw
        if "onnx" not in cw.BACKENDS:
            self.skipTest("no onnx backend")
        with open(os.path.join(self.out, "model.json")) as f:
            meta = json.load(f)
        w = cw.Worker()
        ans = w.handle({"op": "load", "model": "m", "backend": "onnx", "device": "cpu", "path": os.path.join(self.out, "model.onnx"),
                        "options": {"decoder": meta["decoder"], "classes": meta["classes"], "input": meta["input"], "conf": 0.01}})
        self.assertTrue(ans["ok"], ans)
        ok, jpg = cv2.imencode(".jpg", np.full((120, 200, 3), 100, np.uint8))
        ans = w.handle({"op": "infer", "model": "m", "frame": {"format": "jpeg", "b64": base64.b64encode(jpg.tobytes()).decode()}})
        self.assertTrue(ans["ok"], ans)
        self.assertIsInstance(ans["detections"], list)

    def test_estimate_command(self):
        p = run("estimate", "--dataset", self.ds, "--epochs", "3", "--size", "160", "--batch", "4")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        ev = events(p.stdout)
        self.assertEqual(1, len(ev))
        e = ev[0]
        self.assertEqual("estimate", e["event"])
        self.assertEqual((6 * 3, 24, 8), (e["steps"], e["trainImages"], e["valImages"]))
        self.assertGreater(e["secPerStep"], 0)
        self.assertGreater(e["totalSec"], e["secPerStep"] * e["steps"] * 0.99)

    def test_sigterm_cancels(self):
        out = os.path.join(self.tmp, "cancel")
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "camos_trainer.py"), "train", "--dataset", self.ds, "--out", out, "--epochs", "30",
                              "--size", "160"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            lines = []
            for line in p.stdout:   # the first epoch is over: the signal comes in the middle of the second
                lines.append(line)
                if '"event":"epoch"' in line:
                    p.send_signal(signal.SIGTERM)
                    break
            rest, _ = p.communicate(timeout=120)
        finally:
            if p.poll() is None:
                p.kill()
        self.assertEqual(3, p.returncode)
        ev = events("".join(lines) + rest)
        self.assertEqual("cancelled", ev[-1]["event"])
        self.assertGreaterEqual(ev[-1]["epoch"], 1)
        with open(os.path.join(out, "progress.json")) as f:
            self.assertEqual("cancelled", json.load(f)["last"]["event"])
        self.assertFalse(os.path.exists(os.path.join(out, "model.onnx")))
        self.assertFalse(os.path.exists(os.path.join(out, "model.onnx.tmp")))

    def test_a_dataset_without_pictures_is_an_error(self):
        d = os.path.join(self.tmp, "empty")
        os.makedirs(d)
        with open(os.path.join(d, "data.yaml"), "w") as f:
            f.write("names: [a]\n")
        p = run("train", "--dataset", d, "--out", os.path.join(self.tmp, "o2"))
        self.assertEqual(1, p.returncode)
        self.assertEqual("error", events(p.stdout)[-1]["event"])


if __name__ == "__main__":
    unittest.main()
