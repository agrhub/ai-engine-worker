"""Tests of the openvocab backend on ONNX Runtime (the open-vocabulary pack). The tokenizer test compares with the Hugging Face CLIPTokenizer
when transformers is there; the model tests need a model folder of the pack in CAMOS_OPENVOCAB_DIR (e.g. <pack>/owlvit) and are skipped
without it.

    CAMOS_OPENVOCAB_DIR=/path/openvocab/owlvit python -m unittest test_openvocab_onnx
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402

FOLDER = os.environ.get("CAMOS_OPENVOCAB_DIR")
PROMPTS = ["a person", "a photo of a yellow hard hat", "hi-vis vest!", "wow!! a cat!", "forklift", "a dog's tail", "3 boxes on a conveyor belt",
           "UPPER case   and  spaces", "a very long prompt that has far more than sixteen tokens in it so the end is cut off here"]

try:
    import numpy as np
    import cv2
    import onnxruntime  # noqa: F401
except ImportError:
    np = None


def scene():
    """a 640x480 picture: grey floor, a red rectangle at the left, a blue circle at the right"""
    img = np.full((480, 640, 3), 128, np.uint8)
    cv2.rectangle(img, (60, 160), (220, 360), (0, 0, 220), -1)
    cv2.circle(img, (470, 260), 90, (220, 60, 0), -1)
    return img


@unittest.skipUnless(FOLDER and np is not None, "needs CAMOS_OPENVOCAB_DIR, numpy, opencv and onnxruntime")
class TokenizerTest(unittest.TestCase):
    def test_same_ids_as_hugging_face(self):
        try:
            from transformers import CLIPTokenizer
        except ImportError:
            self.skipTest("no transformers to compare with")
        ref = CLIPTokenizer.from_pretrained(FOLDER)
        mine = cw.ClipTokenizer(FOLDER)
        enc = ref(PROMPTS, padding="max_length", max_length=16, truncation=True, return_tensors="np")
        ids, mask = mine.batch(PROMPTS)
        self.assertEqual(enc["input_ids"].tolist(), ids.tolist())
        self.assertEqual(enc["attention_mask"].tolist(), mask.tolist())


@unittest.skipUnless(FOLDER and np is not None, "needs CAMOS_OPENVOCAB_DIR, numpy, opencv and onnxruntime")
class OnnxBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = cw.open_vocab({"path": FOLDER, "queries": ["a red square", "a blue circle"], "classes": ["red", "blue"], "conf": 0.05,
                               "device": "cpu"})

    def test_a_pack_folder_loads_on_onnx_runtime(self):
        self.assertIsInstance(self.b, cw.OpenVocabOnnxBackend)
        self.assertIn(self.b.decoder, ("owlvit", "owlv2"))

    def test_text_queries_find_the_shapes_where_they_are(self):
        out = self.b._found_text(scene())
        best = {}
        for c, s, box, q in out:
            best.setdefault(c, (s, box))
        self.assertIn(0, best)
        self.assertIn(1, best)
        (x1, y1, x2, y2) = best[0][1]
        self.assertLess((x1 + x2) / 2, 0.5, "the red square is at the left")
        (x1, y1, x2, y2) = best[1][1]
        self.assertGreater((x1 + x2) / 2, 0.5, "the blue circle is at the right")

    def test_an_example_box_finds_the_same_object(self):
        found = self.b._similar(scene(), [[60 / 640., 160 / 480., 160 / 640., 200 / 480.]], 0.1)
        self.assertTrue(found)
        s, (x1, y1, x2, y2) = found[0]
        self.assertLess((x1 + x2) / 2, 0.5)

    def test_the_text_of_the_prompts_is_embedded_once(self):
        t = self.b.text
        self.b._found_text(scene())
        self.assertIs(t, self.b.text)

    def test_wrong_folders_and_options_are_refused(self):
        with self.assertRaises(cw.WorkerError):
            cw.OpenVocabOnnxBackend({"path": "/nonexistent", "queries": ["a"]})
        with self.assertRaises(cw.WorkerError) as e:
            cw.OpenVocabOnnxBackend({"path": FOLDER, "queries": ["a"], "dtype": "int3"})
        self.assertEqual("BAD_MODEL", e.exception.code)


@unittest.skipUnless(np is not None, "needs numpy, opencv and onnxruntime")
class DispatchTest(unittest.TestCase):
    def test_without_the_pack_nor_torch_the_answer_says_to_install_the_pack(self):
        if cw._OPENVOCAB_TORCH:
            self.skipTest("torch is here: a non-pack path goes to the torch backend")
        with self.assertRaises(cw.WorkerError) as e:
            cw.open_vocab({"queries": ["a"]})
        self.assertEqual("NO_BACKEND", e.exception.code)
        self.assertIn("open-vocabulary pack", str(e.exception))

    def test_a_pack_folder_is_recognised(self):
        self.assertFalse(cw.openvocab_onnx_folder(None))
        self.assertFalse(cw.openvocab_onnx_folder("/nonexistent"))


if __name__ == "__main__":
    unittest.main()
