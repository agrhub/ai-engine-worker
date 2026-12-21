"""Tests of the openvocab backend (OWLv2) of camos_worker.py. The unit tests need numpy only (no model); the integration test needs torch,
transformers and the model (google/owlv2-base-patch16-ensemble from the Hugging Face hub, or a local directory in CAMOS_OWLV2_DIR) and is
skipped when the model cannot be fetched.

    python -m unittest test_openvocab_backend
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None


class Fake(object):
    """an OpenVocabBackend without a model: _predict gives what a model would"""

    def __init__(self, scores, boxes, **kw):
        b = cw.OpenVocabBackend.__new__(cw.OpenVocabBackend)
        o = cw.parse_openvocab_options(dict({"queries": ["a", "b", "c"]}, **kw))
        b.queries, b.class_of, b.names = o["queries"], o["classOf"], o["classes"]
        b.conf, b.iou, b.max_det = o["conf"], o["iou"], o["maxDetections"]
        b.np = np
        b._predict = lambda img: (np.array(scores, dtype=float), np.array(boxes, dtype=float))
        b._image = lambda frame: frame["img"]
        self.b = b

    def infer(self, w, h):
        return self.b.infer({"img": np.zeros((h, w, 3), np.uint8)})


class OptionsTest(unittest.TestCase):

    def test_defaults(self):
        o = cw.parse_openvocab_options({"queries": ["a person wearing a helmet", " helmet "]})
        self.assertEqual(["a person wearing a helmet", "helmet"], o["queries"])
        self.assertEqual([0, 1], o["classOf"])
        self.assertEqual(o["queries"], o["classes"])
        self.assertEqual((0.2, 0.5, 4, 100, cw.OWLV2_DEFAULT, None), (o["conf"], o["iou"], o["threads"], o["maxDetections"], o["model"], o["template"]))

    def test_given(self):
        o = cw.parse_openvocab_options({"queries": ["a", "b", "c"], "classOf": [0, 0, -1], "classes": ["x"], "conf": 0.4, "iou": 0.3, "threads": 2,
                                        "maxDetections": 5, "model": "/m", "template": "a photo of {}"})
        self.assertEqual(([0, 0, -1], ["x"], 0.4, 0.3, 2, 5, "/m"), (o["classOf"], o["classes"], o["conf"], o["iou"], o["threads"], o["maxDetections"], o["model"]))

    def test_bad(self):
        for bad in ({}, {"queries": []}, {"queries": [1]}, {"queries": ["a", "b"], "classOf": [0]}, {"queries": ["a"], "classOf": [-2]},
                    {"queries": ["a"], "classOf": [1], "classes": ["x"]}, {"queries": ["a"], "classes": [1]}, {"queries": ["a"], "template": "no braces"},
                    {"queries": ["a"], "conf": "x"}):
            with self.assertRaises(cw.WorkerError, msg=bad) as c:
                cw.parse_openvocab_options(bad)
            self.assertEqual("BAD_MODEL", c.exception.code)

    def test_a_missing_model_directory_is_bad_model(self):
        if "openvocab" not in cw.BACKENDS:
            self.skipTest("no torch")
        with self.assertRaises(cw.WorkerError) as c:
            cw.OpenVocabBackend({"queries": ["a"], "path": "/nonexistent/owl"})
        self.assertEqual("BAD_MODEL", c.exception.code)


@unittest.skipIf(np is None, "no numpy")
class MathTest(unittest.TestCase):

    def test_unpad_wide_frame(self):
        # 200 x 100 frame: the model saw a 200 x 200 square, padded at the bottom. A box on the frame's right half, full height of the frame
        b = cw.unpad_boxes([[0.75, 0.25, 0.5, 0.5]], 200, 100)[0]
        self.assertTrue(np.allclose([0.5, 0.0, 1.0, 1.0], b))

    def test_unpad_tall_frame(self):
        # 100 x 200: padded at the right; a box in the bottom half, full width of the frame (square fractions: width 0.5)
        b = cw.unpad_boxes([[0.25, 0.75, 0.5, 0.5]], 100, 200)[0]
        self.assertTrue(np.allclose([0.0, 0.5, 1.0, 1.0], b))

    def test_unpad_clips_to_the_frame(self):
        b = cw.unpad_boxes([[0.5, 0.9, 0.4, 0.4]], 200, 100)[0]   # reaches into the padding (y > 0.5 of the square = below the frame)
        self.assertAlmostEqual(1.0, b[3])
        self.assertTrue(np.all((b >= 0) & (b <= 1)))

    def test_merge_takes_the_best_query_and_nms_per_class(self):
        boxes = [[0, 0, .5, .5], [0.02, 0, .5, .5], [.6, .6, .9, .9]]
        scores = [[0.9, 0.1, 0.0],   # box 0: query 0 (class 0)
                  [0.3, 0.8, 0.0],   # box 1: same place, query 1 (class 0) better than 0.3 -> 0.8, but box 0 (0.9) suppresses it
                  [0.0, 0.0, 0.5]]   # box 2: class 1
        out = cw.merge_queries(scores, boxes, [0, 0, 1], 0.2, 0.5, 100)
        self.assertEqual([(0, 0.9), (1, 0.5)], [(c, s) for c, s, _, _ in out])
        self.assertEqual(0, out[0][3])

    def test_best_query_wins_inside_a_class(self):
        out = cw.merge_queries([[0.3, 0.6]], [[0, 0, 1, 1]], [0, 0], 0.2, 0.5, 100)
        self.assertEqual([(0, 0.6, 1)], [(c, s, q) for c, s, _, q in out])

    def test_different_classes_are_not_suppressed(self):
        out = cw.merge_queries([[0.9, 0.8]], [[0, 0, 1, 1]], [0, 1], 0.2, 0.5, 100)
        self.assertEqual([0, 1], [c for c, _, _, _ in out])

    def test_conf_and_max_detections(self):
        scores = [[0.9], [0.5], [0.1]]
        boxes = [[0, 0, .1, .1], [.3, .3, .4, .4], [.6, .6, .7, .7]]
        self.assertEqual(2, len(cw.merge_queries(scores, boxes, [0], 0.2, 0.5, 100)))
        self.assertEqual(1, len(cw.merge_queries(scores, boxes, [0], 0.2, 0.5, 1)))

    def test_negative_queries_are_their_own_groups(self):
        scores = [[0.9, 0.7, 0.6]]
        out = cw.merge_queries(scores, [[0, 0, 1, 1]], [0, -1, -1], 0.2, 0.5, 100)
        self.assertEqual([(0, 0), (-1, 1), (-1, 2)], [(c, q) for c, _, _, q in out])


@unittest.skipIf(np is None, "no numpy")
class InferTest(unittest.TestCase):

    def test_answer_shape_labels_and_order(self):
        f = Fake([[0.5, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 0.7, 0.0]],
                 [[0.25, 0.25, 0.4, 0.4], [0.75, 0.25, 0.5, 0.5], [0.5, 0.25, 0.2, 0.2]], classOf=[0, -1, 1], classes=["helmet", "person"])
        out = f.infer(200, 100)
        self.assertEqual([0.9, 0.7, 0.5], [d["confidence"] for d in out])
        self.assertEqual(["helmet", "b", "helmet"], [d["label"] for d in out])   # the negative is labelled with its query text
        self.assertEqual([0, -1, 0], [d["classId"] for d in out])
        self.assertEqual([0.5, 0.0, 0.5, 1.0], out[0]["box"])
        for d in out:
            self.assertTrue(all(0.0 <= v <= 1.0 for v in d["box"]))
            self.assertLessEqual(d["box"][0] + d["box"][2], 1.0001)
            self.assertLessEqual(d["box"][1] + d["box"][3], 1.0001)

    def test_a_degenerate_box_is_dropped(self):
        f = Fake([[0.9, 0, 0]], [[0.5, 0.9, 0.1, 0.1]])   # entirely in the padding of a wide frame
        self.assertEqual([], f.infer(200, 100))


@unittest.skipIf(np is None, "no numpy")
class TilesAndExtraTest(unittest.TestCase):

    def _backend(self, predict, **kw):
        b = Fake([[0]], [[0, 0, 0, 0]], **kw).b
        b._predict = predict
        b.processor = None
        return b

    def test_tile_rects_cover_the_frame_with_overlap(self):
        b = self._backend(lambda img: None)
        r = b._tile_rects(1000, 500, 2)
        self.assertEqual(4, len(r))
        self.assertEqual((0, 0), r[0][:2])
        x, y, w, h = r[3]
        self.assertLessEqual(abs(x + w - 1000), 1)
        self.assertLessEqual(abs(y + h - 500), 1)
        self.assertGreater(r[0][0] + r[0][2], r[1][0])   # the tiles overlap
        self.assertEqual([(0, 0, 640, 480)], b._tile_rects(640, 480, 1))

    def test_a_small_object_found_only_in_a_tile_is_mapped_back_to_the_frame(self):
        calls = []

        def predict(img):
            calls.append(img.shape[:2])
            h, w = img.shape[:2]
            # an object only the bottom-right tile of a 2x2 split sees: the centre of that tile
            if w < 800 and img[-1, -1, 0] == 7:   # a tile (not the whole frame) whose last pixel is the marked one
                return np.array([[0.9, 0, 0]]), np.array([[0.5 * (w / max(w, h)), 0.5 * (h / max(w, h)), 0.1, 0.1]])
            return np.array([[0.0, 0, 0]]), np.array([[0.5, 0.5, 0.1, 0.1]])

        b = self._backend(predict, classes=["a", "b", "c"], conf=0.2)
        img = np.zeros((400, 800, 3), np.uint8)
        img[300:, 600:] = 7   # only the last pixel of the bottom-right tile is marked
        found = b._found_text(img, 1)
        self.assertEqual([], found)
        found = b._found_text(img, 2)
        self.assertTrue(len(found) >= 1)
        c, s, (x1, y1, x2, y2), q = found[0]
        self.assertAlmostEqual(0.9, s)
        self.assertTrue(0.5 < (x1 + x2) / 2 < 1.0 and 0.5 < (y1 + y2) / 2 < 1.0, (x1, y1, x2, y2))
        self.assertEqual(1 + 1 + 4, len(calls))   # the whole frame (1x1 call, then again with tiles), plus 4 tiles

    def test_tiles_are_validated_and_exemplars_too(self):
        f = Fake([[0.9, 0, 0]], [[0.5, 0.5, 0.2, 0.2]])
        with self.assertRaises(cw.WorkerError) as c:
            f.b.infer({"img": np.zeros((100, 200, 3), np.uint8)}, {"tiles": 9})
        self.assertEqual("BAD_REQUEST", c.exception.code)
        with self.assertRaises(cw.WorkerError) as c:
            f.b.infer({"img": np.zeros((100, 200, 3), np.uint8)}, {"exemplars": [[0, 0, 1]]})
        self.assertEqual("BAD_REQUEST", c.exception.code)

    def test_extra_is_refused_by_backends_that_do_not_take_it(self):
        w = cw.Worker()
        w.models["n"] = cw.BACKENDS["onnx"].__new__(cw.BACKENDS["onnx"]) if "onnx" in cw.BACKENDS else object()
        ans = w.handle({"op": "infer", "model": "n", "frame": {"format": "bgr24", "width": 1, "height": 1, "b64": "AAAA"}, "extra": {"tiles": 2}})
        self.assertFalse(ans["ok"])
        self.assertEqual("BAD_REQUEST", ans["error"])
        ans = w.handle({"op": "infer", "model": "n", "frame": {"format": "bgr24", "width": 1, "height": 1, "b64": "AAAA"}, "extra": 5})
        self.assertEqual("BAD_REQUEST", ans["error"])


def _model_source():
    d = os.environ.get("CAMOS_OWLV2_DIR")
    return {"path": d} if d else {"model": cw.OWLV2_DEFAULT}


@unittest.skipUnless("openvocab" in cw.BACKENDS, "no torch + transformers")
class OpenVocabIntegrationTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            cls.b = cw.OpenVocabBackend(dict(_model_source(), queries=["a red square", "a blue circle"], classes=["red", "blue"], device="cpu", conf=0.05))
        except cw.WorkerError as e:
            raise unittest.SkipTest("the model cannot be fetched: %s" % e.message)

    def test_finds_a_shape_in_a_non_square_frame(self):
        import cv2
        img = np.full((240, 400, 3), 200, np.uint8)
        cv2.rectangle(img, (250, 120), (350, 220), (0, 0, 220), -1)   # a red square, right of centre, low
        found = self.b.infer({"format": "bgr24", "width": 400, "height": 240, "data": img.tobytes()})
        reds = [d for d in found if d["label"] == "red"]
        self.assertTrue(reds, found)
        x, y, w, h = reds[0]["box"]
        self.assertAlmostEqual(300 / 400.0, x + w / 2, delta=0.08)
        self.assertAlmostEqual(170 / 240.0, y + h / 2, delta=0.08)

    def test_finds_similar_objects_from_one_example_and_with_tiles(self):
        import cv2
        img = np.full((300, 600, 3), 190, np.uint8)
        for x in (60, 260, 440):
            cv2.circle(img, (x, 150), 40, (200, 40, 40), -1)   # three blue discs (BGR)
        cv2.rectangle(img, (500, 40), (560, 100), (30, 160, 30), -1)   # a green square, not like the discs
        ex = [[(60 - 40) / 600.0, (150 - 40) / 300.0, 80 / 600.0, 80 / 300.0]]
        data = {"format": "bgr24", "width": 600, "height": 300, "data": img.tobytes()}
        found = self.b.infer(data, {"exemplars": ex, "threshold": 0.2, "classId": 0, "label": "disc"})
        self.assertTrue(found, "no similar object at all")
        self.assertTrue(all(d["label"] == "disc" for d in found))
        centres = sorted(round((d["box"][0] + d["box"][2] / 2) * 600) for d in found if d["confidence"] >= 0.2)
        self.assertTrue(any(abs(c - 260) < 40 for c in centres) or any(abs(c - 440) < 40 for c in centres), centres)
        tiled = self.b.infer(data, {"tiles": 2})
        self.assertIsInstance(tiled, list)

    def test_through_the_worker_protocol(self):
        import base64
        import cv2
        w = cw.Worker()
        ans = w.handle(dict({"op": "load", "model": "ov", "backend": "openvocab", "device": "cpu",
                             "options": {"queries": ["a red square"], "conf": 0.05}}, **({"path": os.environ["CAMOS_OWLV2_DIR"]} if os.environ.get("CAMOS_OWLV2_DIR") else {})))
        self.assertTrue(ans["ok"], ans)
        ok, jpg = cv2.imencode(".jpg", np.full((90, 160, 3), 128, np.uint8))
        ans = w.handle({"op": "infer", "model": "ov", "frame": {"format": "jpeg", "b64": base64.b64encode(jpg.tobytes()).decode()}})
        self.assertTrue(ans["ok"], ans)
        self.assertIsInstance(ans["detections"], list)


if __name__ == "__main__":
    unittest.main()
