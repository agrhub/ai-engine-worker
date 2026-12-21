"""Built-in models: a load whose path is builtin:<id> takes the file and the default options from the model pack (CAMOS_WORKER_MODELS).
No model and no onnxruntime needed.

    python -m unittest test_model_pack
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402


class ModelPackTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="camos-pack-test-")
        os.makedirs(os.path.join(self.dir, "ocr"))
        for f in ("coco.onnx", "ocr/det.onnx", "ocr/rec.onnx", "ocr/keys.txt"):
            open(os.path.join(self.dir, f), "wb").close()
        with open(os.path.join(self.dir, "manifest.json"), "w") as f:
            json.dump({"schema": 1, "pack": "2026.12.1", "models": [
                {"id": "coco", "backend": "onnx", "file": "coco.onnx", "options": {"conf": 0.3, "decoder": "yolo"}},
                {"id": "ocr", "backend": "ocr", "files": {"det": "ocr/det.onnx", "rec": "ocr/rec.onnx", "keys": "ocr/keys.txt"}}]}, f)
        self.old = os.environ.get("CAMOS_WORKER_MODELS")
        os.environ["CAMOS_WORKER_MODELS"] = self.dir

    def tearDown(self):
        shutil.rmtree(self.dir)
        if self.old is None:
            os.environ.pop("CAMOS_WORKER_MODELS", None)
        else:
            os.environ["CAMOS_WORKER_MODELS"] = self.old

    def test_hello_lists_the_pack(self):
        hello = cw.Worker().op_hello({})
        self.assertEqual("2026.12.1", hello["modelPack"])
        self.assertEqual(["coco", "ocr"], hello["builtin"])

    def test_a_builtin_model_is_a_file_of_the_pack_with_its_defaults_and_the_host_options_win(self):
        path, options = cw.resolve_builtin("builtin:coco", {"conf": 0.5, "classes": ["person"]})
        self.assertEqual(os.path.join(self.dir, "coco.onnx"), path)
        self.assertEqual({"conf": 0.5, "decoder": "yolo", "classes": ["person"]}, options)

    def test_a_model_of_several_files_gets_them_as_options(self):
        path, options = cw.resolve_builtin("builtin:ocr", {})
        self.assertIsNone(path)
        self.assertEqual(os.path.join(self.dir, "ocr/rec.onnx"), options["rec"])

    def test_an_unknown_model_or_no_pack_is_an_error(self):
        with self.assertRaises(cw.WorkerError) as e:
            cw.resolve_builtin("builtin:nope", {})
        self.assertEqual("BAD_MODEL", e.exception.code)
        os.environ["CAMOS_WORKER_MODELS"] = os.path.join(self.dir, "missing")
        with self.assertRaises(cw.WorkerError) as e:
            cw.resolve_builtin("builtin:coco", {})
        self.assertEqual("NO_MODEL_PACK", e.exception.code)

    def test_a_plain_path_is_unchanged(self):
        self.assertEqual(("/m/x.onnx", {"a": 1}), cw.resolve_builtin("/m/x.onnx", {"a": 1}))


if __name__ == "__main__":
    unittest.main()
