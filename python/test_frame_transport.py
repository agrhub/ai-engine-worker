"""How a frame reaches the worker: inline (b64) or in a file (path), and the file may be one the host reuses for every frame (then `bytes`
says how much of it is this frame). No model and no onnxruntime needed.

    python -m unittest test_frame_transport
"""
import base64
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402


class FrameTransportTest(unittest.TestCase):

    def setUp(self):
        fd, self.path = tempfile.mkstemp(prefix="camos-frame-test-")
        os.close(fd)

    def tearDown(self):
        os.remove(self.path)

    def put(self, data):
        with open(self.path, "wb") as f:
            f.write(data)

    def test_hello_says_which_transports_the_worker_reads(self):
        hello = cw.Worker().op_hello({})
        self.assertEqual(["b64", "path"], hello["frameTransports"])

    def test_a_frame_is_inline_or_in_a_file(self):
        self.put(b"\x01\x02\x03\x04")
        self.assertEqual(b"\x01\x02\x03\x04", cw.frame_bytes({"format": "bgr24", "path": self.path}))
        self.assertEqual(b"\x09\x09", cw.frame_bytes({"format": "bgr24", "b64": base64.b64encode(b"\x09\x09").decode()}))

    def test_bytes_says_how_much_of_a_reused_file_is_the_frame(self):
        self.put(b"abcdefgh")
        self.assertEqual(b"abcd", cw.frame_bytes({"path": self.path, "bytes": 4}))
        self.assertEqual(b"abcdefgh", cw.frame_bytes({"path": self.path, "bytes": 8}))
        self.assertEqual(b"", cw.frame_bytes({"path": self.path, "bytes": 0}))

    def test_a_file_shorter_than_its_frame_is_refused(self):
        self.put(b"abc")
        with self.assertRaises(cw.WorkerError) as e:
            cw.frame_bytes({"path": self.path, "bytes": 8})
        self.assertEqual("BAD_FRAME", e.exception.code)

    def test_bytes_must_be_a_count(self):
        self.put(b"abc")
        for bad in (-1, "3", 2.5, True, [3]):
            with self.assertRaises(cw.WorkerError) as e:
                cw.frame_bytes({"path": self.path, "bytes": bad})
            self.assertEqual("BAD_FRAME", e.exception.code)

    def test_a_missing_file_is_refused_and_the_worker_goes_on(self):
        w = cw.Worker()
        w.models["m"] = cw.NullBackend({"fixed": [{"label": "x", "box": [0, 0, 1, 1]}]})
        gone = {"id": 1, "op": "infer", "model": "m", "frame": {"format": "bgr24", "width": 1, "height": 1, "path": self.path + ".none", "bytes": 3}}
        self.assertEqual("BAD_FRAME", w.handle(gone)["error"])
        self.put(b"abc")
        ok = {"id": 2, "op": "infer", "model": "m", "ts": 5, "frame": {"format": "bgr24", "width": 1, "height": 1, "path": self.path, "bytes": 3}}
        self.assertTrue(w.handle(ok)["ok"])


if __name__ == "__main__":
    unittest.main()
