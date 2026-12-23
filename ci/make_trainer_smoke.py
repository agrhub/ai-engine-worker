"""Writes the tiny dataset of ci/trainer-smoke.sh: coloured rectangles on noise, YOLO layout (the one of test_camos_trainer.py)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import random  # noqa: E402
import numpy as np  # noqa: E402
import cv2  # noqa: E402

COLORS = [(0, 0, 220), (220, 60, 0)]


def main(d, train=12, val=4, size=160, seed=1):
    rnd, rng = random.Random(seed), np.random.RandomState(seed)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "data.yaml"), "w") as f:
        f.write("names:\n  0: red\n  1: blue\n")
    for split, n in (("train", train), ("val", val)):
        os.makedirs(os.path.join(d, "images", split), exist_ok=True)
        os.makedirs(os.path.join(d, "labels", split), exist_ok=True)
        for i in range(n):
            img = rng.randint(0, 80, (size, size, 3)).astype(np.uint8)
            rows = []
            for _ in range(rnd.randint(1, 2)):
                c = rnd.randint(0, 1)
                w, h = rnd.randint(24, 60), rnd.randint(24, 60)
                x, y = rnd.randint(0, size - w), rnd.randint(0, size - h)
                cv2.rectangle(img, (x, y), (x + w, y + h), COLORS[c], -1)
                rows.append("%d %.5f %.5f %.5f %.5f" % (c, (x + w / 2) / size, (y + h / 2) / size, w / size, h / size))
            cv2.imwrite(os.path.join(d, "images", split, "%s%02d.jpg" % (split, i)), img)
            with open(os.path.join(d, "labels", split, "%s%02d.txt" % (split, i)), "w") as f:
                f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
