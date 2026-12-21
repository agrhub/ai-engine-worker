"""The pose decoder (YOLOv8-pose [56, N]): one person per detection with 17 keypoints as fractions of the frame. numpy only; skipped without it.

    python -m unittest test_pose_decoder
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camos_worker as cw  # noqa: E402

try:
    import numpy as np
except ImportError:   # pragma: no cover
    np = None


@unittest.skipIf(np is None, "numpy is not installed")
class PoseDecoderTest(unittest.TestCase):

    def backend(self):
        b = cw.OnnxBackend.__new__(cw.OnnxBackend)
        b.np, b.conf, b.iou = np, 0.4, 0.45
        return b

    def test_a_person_and_its_keypoints_in_frame_fractions(self):
        # a 640x640 input for a 1280x640 frame: r = 0.5, letterbox top 160; one strong person, one weak (dropped), one duplicate (NMS)
        p = np.zeros((56, 3), dtype=np.float32)
        for j, (cx, cy, w, h, s) in enumerate([(320, 320, 100, 200, 0.9), (100, 300, 50, 50, 0.1), (322, 321, 100, 200, 0.8)]):
            p[0:5, j] = [cx, cy, w, h, s]
            p[5::3, j] = cx
            p[6::3, j] = cy - 80
            p[7::3, j] = 0.7
        out = self.backend()._pose(p, 0.5, 0, 160, 1280, 640)
        self.assertEqual(1, len(out))
        d = out[0]
        self.assertEqual("person", d["label"])
        self.assertAlmostEqual(0.9, d["confidence"], places=4)
        self.assertEqual([0.42188, 0.1875, 0.15625, 0.625], d["box"])   # x 540..940 of 1280 (/ r), y (220 - 160) / r = 120 .. 520 of 640
        kps = d["attributes"]["keypoints"]
        self.assertEqual(len(cw.KEYPOINTS), len(kps))
        self.assertEqual([0.5, 0.25, 0.7], [round(v, 4) for v in kps[0]])   # (320 / r) / 1280, ((240 - 160) / r) / 640

    def test_nobody_above_the_threshold_is_no_detection(self):
        p = np.zeros((56, 2), dtype=np.float32)
        p[4, :] = 0.2
        self.assertEqual([], self.backend()._pose(p, 1.0, 0, 0, 640, 640))


if __name__ == "__main__":
    unittest.main()
