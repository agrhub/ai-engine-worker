"""The answers of the worker are JSON lines and nothing else on its stdout: a library that prints (onnxruntime prints "EP Error ...
Falling back to ['CPUExecutionProvider'] and retrying." with print() when a provider does not take a model) must not put a line there.
No model and no onnxruntime needed.

    python -m unittest test_protocol_stdout
"""
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402


class Chatty(object):
    """A backend that prints on stdout while it works, as onnxruntime does."""

    def infer(self, frame):
        print("*************** EP Error ***************")
        print("Falling back to ['CPUExecutionProvider'] and retrying.")
        return []


class StdoutTest(unittest.TestCase):

    def test_what_a_library_prints_does_not_reach_the_host(self):
        w = cw.Worker()
        w.models["chatty"] = Chatty()
        old_in, old_out, old_err = sys.stdin, sys.stdout, sys.stderr
        sys.stdin = io.StringIO(json.dumps({"id": 1, "op": "infer", "model": "chatty", "frame": {"format": "bgr24", "width": 1, "height": 1, "b64": "AAAA"}}) + "\n"
                                + json.dumps({"id": 2, "op": "ping"}) + "\n")
        sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
        try:
            orig = cw.Worker
            cw.Worker = lambda: w
            cw.main()
            out = sys.stdout.getvalue().splitlines()
            err = sys.stderr.getvalue()
        finally:
            cw.Worker = orig
            sys.stdin, sys.stdout, sys.stderr = old_in, old_out, old_err
        self.assertEqual(2, len(out), out)
        for line in out:
            json.loads(line)   # every line of stdout is JSON
        self.assertIn("EP Error", err)   # what was printed went to stderr: nothing is lost


if __name__ == "__main__":
    unittest.main()
