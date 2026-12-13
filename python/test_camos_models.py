"""Tests of the Python worker on the models CamOS ships (CamOS/webapp/src/main/resources/models): the general detector, the vessel detector,
the vehicle attribute classifier and PaddleOCR. Set CAMOS_MODELS_DIR to that folder (it holds dnn/ and ocr/); without it the tests are skipped.
They need numpy, onnxruntime and opencv.

    CAMOS_MODELS_DIR=.../models python -m unittest test_camos_models
"""
import base64
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402

MODELS = os.environ.get("CAMOS_MODELS_DIR")
READY = bool(MODELS) and "onnx" in cw.BACKENDS and os.path.isdir(os.path.join(MODELS or "", "dnn"))

COLORS = ["yellow", "orange", "green", "gray", "red", "blue", "white", "golden", "brown", "black"]
TYPES = ["sedan", "suv", "van", "hatchback", "mpv", "pickup", "bus", "truck", "estate"]


def frame_of(img):
    h, w = img.shape[:2]
    return {"format": "bgr24", "width": w, "height": h, "data": img.tobytes()}


@unittest.skipUnless(READY, "no CAMOS_MODELS_DIR or no onnx backend")
class CamosModelsTest(unittest.TestCase):

    def dnn(self, name):
        return os.path.join(MODELS, "dnn", name)

    def test_the_production_yolo_is_read_as_the_engine_did(self):
        import cv2
        import numpy as np
        b = cw.OnnxBackend({"path": self.dnn("yolo-gpu.onnx"), "device": "cpu", "conf": 0.01, "iou": 0.1, "pad": 0})
        self.assertEqual((256, 256), (b.in_w, b.in_h))
        self.assertEqual("yolo", b.decoder)
        img = np.full((360, 640, 3), 200, np.uint8)
        cv2.rectangle(img, (100, 100), (300, 300), (30, 60, 200), -1)
        found = b.infer(frame_of(img))
        for d in found:   # whatever it finds, the answer has the shape the host reads
            self.assertTrue(all(0.0 <= v <= 1.0 for v in d["box"]), d)
            json.dumps(d)

    def test_the_vessel_model_has_one_class(self):
        import numpy as np
        b = cw.OnnxBackend({"path": self.dnn("semirigid.onnx"), "device": "cpu", "conf": 0.1, "classes": ["semirigid"], "pad": 0})
        self.assertEqual((416, 416), (b.in_w, b.in_h))
        found = b.infer(frame_of(np.full((480, 640, 3), 90, np.uint8)))
        for d in found:
            self.assertEqual("semirigid", d["label"])

    def test_the_vehicle_attributes_come_as_a_colour_and_a_type(self):
        import cv2
        import numpy as np
        b = cw.OnnxBackend({"path": self.dnn("vehicle_attribute_model.onnx"), "device": "cpu", "decoder": "attr", "conf": 0.1,
                            "classes": COLORS + TYPES, "split": 10, "pad": 0})
        self.assertEqual((256, 192), (b.in_w, b.in_h))
        # the answer must be what the scores say, checked against the model run by hand with the engine's own preprocessing (black letterbox)
        img = np.zeros((300, 400, 3), np.uint8)
        img[:] = (40, 40, 220)   # red in BGR
        got = b.infer(frame_of(img))
        self.assertEqual(1, len(got))
        self.assertIn(got[0]["label"], COLORS + ["other"])
        self.assertIn(got[0]["attributes"]["type"], TYPES + ["other"])
        r = min(256 / 400.0, 192 / 300.0)
        nw, nh = int(round(400 * r)), int(round(300 * r))
        res = cv2.resize(img, (nw, nh))
        top, left = (192 - nh) // 2, (256 - nw) // 2
        pad = cv2.copyMakeBorder(res, top, 192 - nh - top, left, 256 - nw - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        x = (pad[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
        s = b.sess.run(None, {b.in_name: x})[0][0]
        self.assertEqual(COLORS[int(s[:10].argmax())] if s[:10].max() > 0.1 else "other", got[0]["label"])
        self.assertEqual(TYPES[int(s[10:].argmax())] if s[10:].max() > 0.1 else "other", got[0]["attributes"]["type"])

    def test_the_vehicle_model_agrees_with_opencv_dnn_which_is_the_cpu_path_of_the_engine(self):
        import cv2
        import numpy as np
        b = cw.OnnxBackend({"path": self.dnn("vehicle_attribute_model.onnx"), "device": "cpu", "decoder": "attr", "classes": COLORS + TYPES, "pad": 0})
        net = cv2.dnn.readNetFromONNX(self.dnn("vehicle_attribute_model.onnx"))
        for colour in ((40, 40, 220), (230, 230, 230), (20, 20, 20)):
            img = np.zeros((192, 256, 3), np.uint8)
            img[:] = colour
            net.setInput(cv2.dnn.blobFromImage(img, 1 / 255.0, (256, 192), swapRB=True))
            ref = net.forward().flatten()
            mine = b.infer(frame_of(img))[0]
            self.assertEqual(COLORS[int(ref[:10].argmax())], mine["label"])
            self.assertAlmostEqual(float(ref[:10].max()), mine["confidence"], delta=0.01)


@unittest.skipUnless(READY and os.path.isfile(os.path.join(MODELS or "", "ocr", "ppocr_keys_v1.txt")), "no OCR models")
class OcrBackendTest(unittest.TestCase):

    def backend(self):
        return cw.OcrBackend({"det": os.path.join(MODELS, "ocr", "ch_PP-OCRv4_det_infer.onnx"), "rec": os.path.join(MODELS, "ocr", "ch_PP-OCRv4_rec_infer.onnx"),
                              "keys": os.path.join(MODELS, "ocr", "ppocr_keys_v1.txt"), "device": "cpu"})

    def text_image(self, lines, size=(240, 960)):
        import cv2
        import numpy as np
        img = np.full((size[0], size[1], 3), 255, np.uint8)
        y = 90
        for t in lines:
            cv2.putText(img, t, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 4, cv2.LINE_AA)
            y += 110
        return img

    def test_it_reads_printed_lines_in_order(self):
        b = self.backend()
        found = b.infer(frame_of(self.text_image(["HELLO 12345", "AB-9876"])))
        texts = [d["attributes"]["text"].replace(" ", "").upper() for d in found]
        # the detector cuts a line at a wide gap, as PaddleOCR does: the order is by rows, then left to right
        self.assertEqual(["HELLO", "12345", "AB-9876"], texts)
        d = found[0]
        self.assertEqual("text", d["label"])
        self.assertEqual(4, len(d["attributes"]["points"].split(";")))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in d["box"]), d)
        json.dumps(found)

    def test_a_blank_picture_has_no_text(self):
        import numpy as np
        self.assertEqual([], self.backend().infer(frame_of(np.full((200, 400, 3), 255, np.uint8))))

    def test_it_loads_through_the_protocol(self):
        w = cw.Worker()
        ans = w.handle({"id": 1, "op": "load", "model": "ocr", "backend": "ocr", "device": "cpu",
                        "options": {"det": os.path.join(MODELS, "ocr", "ch_PP-OCRv4_det_infer.onnx"), "rec": os.path.join(MODELS, "ocr", "ch_PP-OCRv4_rec_infer.onnx"),
                                    "keys": os.path.join(MODELS, "ocr", "ppocr_keys_v1.txt")}})
        self.assertTrue(ans["ok"], ans)
        img = self.text_image(["PLATE 4421"])
        ans = w.handle({"id": 2, "op": "infer", "model": "ocr", "frame": {"format": "bgr24", "width": 960, "height": 240, "b64": base64.b64encode(img.tobytes()).decode()}})
        self.assertTrue(ans["ok"], ans)
        self.assertEqual(["PLATE", "4421"], [d["attributes"]["text"].replace(" ", "").upper() for d in ans["detections"]])

    def test_a_missing_file_is_refused(self):
        with self.assertRaises(cw.WorkerError) as e:
            cw.OcrBackend({"det": "none", "rec": "none", "keys": "none", "device": "cpu"})
        self.assertEqual("BAD_MODEL", e.exception.code)


if __name__ == "__main__":
    unittest.main()
