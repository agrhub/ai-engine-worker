#!/usr/bin/env python3
"""
Trains an RT-DETR detector (PekingU/rtdetr_r18vd, Apache-2.0, Hugging Face transformers) on a YOLO-format dataset exported by CamOS and writes
model.onnx + model.json, the files the `onnx` backend of camos_worker.py loads (decoder "rtdetr"). A separate process, stand-alone: no
Ultralytics. See docs/TRAINER.md.

    camos_trainer.py train    --dataset D --out O [--epochs 12] [--batch 4] [--size 480] [--base PekingU/rtdetr_r18vd] [--threads 4] [--device cpu|cuda]
    camos_trainer.py estimate --dataset D [--epochs E] [--batch B] [--size S] [--threads T]
    camos_trainer.py eval     --model M.onnx --model-json M/model.json --dataset D --split val|test|train --out O [--conf 0.05]

stdout is one JSON object per line (events), flushed; logs and tracebacks go to stderr. Exit codes: 0 done, 1 error, 3 cancelled.
"""
import argparse
import datetime
import glob
import json
import os
import random
import signal
import sys
import time

BASE = "PekingU/rtdetr_r18vd"
TRAINER_VERSION = "0.4.0"


def base_name(args):
    """the base as a model id for the events and model.json (the folder of the pack is the same model as BASE)"""
    return BASE if args.base == bundled_base() else args.base


def bundled_base():
    """The base model shipped in the trainer pack (base/rtdetr_r18vd beside the frozen executable, or CAMOS_TRAINER_BASE), or None.
    With it the trainer needs no network: the Hugging Face hub is set offline."""
    given = os.environ.get("CAMOS_TRAINER_BASE")
    roots = [given] if given else []
    if getattr(sys, "frozen", False):
        roots.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "base", "rtdetr_r18vd"))
    for r in roots:
        if r and os.path.isfile(os.path.join(r, "config.json")):
            return r
    return None
IMG_EXT = (".jpg", ".jpeg", ".png")
EXIT_CANCELLED = 3

_OUT = sys.stdout


def emit(obj):
    _OUT.write(json.dumps(obj, separators=(",", ":")) + "\n")
    _OUT.flush()


def log(msg):
    sys.stderr.write("camos_trainer: %s\n" % msg)
    sys.stderr.flush()


class Cancelled(Exception):
    pass


class Stop(object):
    """set by SIGTERM / SIGINT; checked after every step"""
    flag = False


def _on_signal(signum, frame):
    Stop.flag = True


def check_stop():
    if Stop.flag:
        raise Cancelled()


# ---------------------------------------------------------------------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------------------------------------------------------------------

def read_classes(dataset):
    import yaml
    with open(os.path.join(dataset, "data.yaml")) as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    return [str(names[i]) for i in sorted(names)] if isinstance(names, dict) else [str(n) for n in names]


def split_files(dataset, split):
    out = []
    for ext in IMG_EXT:
        out += glob.glob(os.path.join(dataset, "images", split, "*" + ext))
    return sorted(out)


def read_labels(dataset, split, image_path):
    """([class ids], [[cx, cy, w, h] fractions]) of an image"""
    name = os.path.splitext(os.path.basename(image_path))[0]
    path = os.path.join(dataset, "labels", split, name + ".txt")
    cls, boxes = [], []
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) >= 5:
                    cls.append(int(float(p[0])))
                    boxes.append([float(v) for v in p[1:5]])
    return cls, boxes


def round32(n):
    return max(32, int(round(int(n) / 32.0)) * 32)


class Split(object):
    """the images of one split, stretched to size x size (as CamOS stretches a frame for the model), kept in memory as uint8 RGB"""

    def __init__(self, dataset, split, size):
        import cv2
        import numpy as np
        self.split, self.names, self.images, self.cls, self.boxes = split, [], [], [], []
        for path in split_files(dataset, split):
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                log("cannot read %s, skipped" % path)
                continue
            self.images.append(np.ascontiguousarray(cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]))
            c, b = read_labels(dataset, split, path)
            self.names.append(os.path.basename(path))
            self.cls.append(np.array(c, dtype=np.int64))
            self.boxes.append(np.array(b, dtype=np.float32).reshape(-1, 4))

    def __len__(self):
        return len(self.images)

    def batch(self, idx, augment):
        import numpy as np
        import torch
        xs, labels = [], []
        for i in idx:
            x = self.images[i].astype(np.float32) / 255.0
            boxes = self.boxes[i].copy()
            if augment:
                if random.random() < 0.5:
                    x = x[:, ::-1]
                    boxes[:, 0] = 1.0 - boxes[:, 0]
                x = np.clip(x * random.uniform(0.75, 1.25) + random.uniform(-0.05, 0.05), 0.0, 1.0)
            xs.append(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))))
            labels.append({"class_labels": torch.from_numpy(self.cls[i]), "boxes": torch.from_numpy(boxes)})
        return torch.stack(xs), labels


# ---------------------------------------------------------------------------------------------------------------------------------------
# decoding and metrics (numpy). The decoder is the worker's `rtdetr`: sigmoid on the logits, the best class of each query, boxes cx, cy, w, h as
# fractions, no NMS.
# ---------------------------------------------------------------------------------------------------------------------------------------

def decode_rtdetr(logits, boxes, conf):
    """[(classId, score, x1, y1, x2, y2)] with the box as fractions of the image, clipped"""
    import numpy as np
    s = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    cid = s.argmax(1)
    sc = s[np.arange(len(s)), cid]
    out = []
    for i in np.nonzero(sc >= conf)[0]:
        cx, cy, w, h = [float(v) for v in boxes[i]]
        x1, y1, x2, y2 = max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if x2 > x1 and y2 > y1:
            out.append((int(cid[i]), float(sc[i]), x1, y1, x2, y2))
    return out


def gt_boxes(cls, boxes):
    """[(classId, x1, y1, x2, y2)] of a label file's rows"""
    return [(int(c), b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2) for c, b in zip(cls, boxes)]


def iou_matrix(preds, gts):
    import numpy as np
    m = np.zeros((len(preds), len(gts)))
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            x1, y1, x2, y2 = max(p[0], g[0]), max(p[1], g[1]), min(p[2], g[2]), min(p[3], g[3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            u = (p[2] - p[0]) * (p[3] - p[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
            m[i, j] = inter / u if u > 0 else 0.0
    return m


def greedy_match(scores, ious, thr):
    """for predictions (any order) and an IoU matrix [pred, gt]: the gt each prediction takes (-1 for none), best score first, each gt once"""
    import numpy as np
    taken = [-1] * len(scores)
    used = set()
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        best, bi = thr, -1
        for j in range(ious.shape[1]):
            if j not in used and ious[i, j] >= best:
                best, bi = ious[i, j], j
        if bi >= 0:
            taken[i] = bi
            used.add(bi)
    return taken


def average_precision(tp_flags, n_gt):
    """COCO 101-point interpolated AP of predictions sorted by score (tp_flags in that order)"""
    import numpy as np
    if n_gt == 0:
        return None
    if not len(tp_flags):
        return 0.0
    tp = np.cumsum(np.array(tp_flags, dtype=np.float64))
    fp = np.cumsum(1.0 - np.array(tp_flags, dtype=np.float64))
    rec = tp / n_gt
    prec = tp / (tp + fp)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(rec, r, side="left")
        ap += prec[k] if k < len(prec) else 0.0
    return ap / 101.0


def coco_map(preds, gts, n_classes):
    """preds: per image [(c, score, x1, y1, x2, y2)], gts: per image [(c, x1, y1, x2, y2)] -> (mAP@[.5:.95], mAP@.5, [AP@.5 per class, None without gt])"""
    thrs = [0.5 + 0.05 * k for k in range(10)]
    per_class_ap = [[] for _ in range(n_classes)]
    for c in range(n_classes):
        n_gt = sum(1 for g in gts for x in g if x[0] == c)
        if n_gt == 0:
            continue
        items = []   # (score, image, iou row over this image's gts of the class)
        mats = []
        for k, (p, g) in enumerate(zip(preds, gts)):
            pc = [x for x in p if x[0] == c]
            gc = [x for x in g if x[0] == c]
            mats.append((pc, iou_matrix([x[2:] for x in pc], [x[1:] for x in gc]) if pc else None))
        for t in thrs:
            flags = []
            for pc, m in mats:
                if not pc:
                    continue
                if m.shape[1] == 0:
                    taken = [-1] * len(pc)
                else:
                    taken = greedy_match([x[1] for x in pc], m, t)
                flags += [(x[1], 1 if tk >= 0 else 0) for x, tk in zip(pc, taken)]
            flags.sort(key=lambda f: -f[0])
            per_class_ap[c].append(average_precision([f[1] for f in flags], n_gt))
    aps = [sum(a) / len(a) if a else None for a in per_class_ap]
    ap50 = [a[0] if a else None for a in per_class_ap]
    have = [a for a in aps if a is not None]
    h50 = [a for a in ap50 if a is not None]
    return (sum(have) / len(have) if have else 0.0), (sum(h50) / len(h50) if h50 else 0.0), ap50


SWEEP_LOW, SWEEP_HIGH, SWEEP_STEP = 0.05, 0.95, 0.01


def threshold_sweep(preds, gts, classes, iou=0.5):
    """precision, recall and F1 of every class (and of all classes together) at each threshold from 0.05 to 0.95, and the suggested threshold: the one
    with the best F1 (the higher one on a tie). The best score first matching does not depend on the threshold (a box never takes a gt from a box with a
    higher score), so one matching at the low threshold gives every point: at threshold t the true positives are the matched boxes scoring at least t."""
    import numpy as np
    n_c = len(classes)
    steps = int(round((SWEEP_HIGH - SWEEP_LOW) / SWEEP_STEP)) + 1
    ts = [round(SWEEP_LOW + k * SWEEP_STEP, 2) for k in range(steps)]
    tp_scores = [[] for _ in range(n_c)]
    fp_scores = [[] for _ in range(n_c)]
    n_gt = [0] * n_c
    for p, g in zip(preds, gts):
        for c in range(n_c):
            pi = [x for x in p if x[0] == c]
            gi = [x for x in g if x[0] == c]
            n_gt[c] += len(gi)
            if not pi:
                continue
            taken = greedy_match([x[1] for x in pi], iou_matrix([x[2:] for x in pi], [x[1:] for x in gi]), iou) if gi else [-1] * len(pi)
            for x, tk in zip(pi, taken):
                (tp_scores if tk >= 0 else fp_scores)[c].append(x[1])

    def curve(tps, fps, gt):
        tps, fps = np.sort(np.asarray(tps, dtype=np.float64)), np.sort(np.asarray(fps, dtype=np.float64))
        pr, rc, f1 = [], [], []
        for t in ts:
            tp = len(tps) - int(np.searchsorted(tps, t - 1e-9, side="left"))
            fp = len(fps) - int(np.searchsorted(fps, t - 1e-9, side="left"))
            # no box at all at this threshold: precision is undefined (null), not 0 (a chart would show a cliff)
            p = tp / (tp + fp) if tp + fp else None
            r = tp / gt if gt else 0.0
            pr.append(round(p, 4) if p is not None else None)
            rc.append(round(r, 4))
            f1.append(round(2 * p * r / (p + r), 4) if p and p + r else 0.0)
        return pr, rc, f1

    def best(pr, rc, f1, gt):
        if not gt or max(f1) <= 0:
            return None
        k = max(range(len(ts)), key=lambda i: (f1[i], i))
        return {"threshold": ts[k], "precision": pr[k], "recall": rc[k], "f1": f1[k]}

    per_class, sug_class = [], []
    for c in range(n_c):
        pr, rc, f1 = curve(tp_scores[c], fp_scores[c], n_gt[c])
        per_class.append({"name": classes[c], "precision": pr, "recall": rc, "f1": f1})
        b = best(pr, rc, f1, n_gt[c])
        sug_class.append(dict({"name": classes[c]}, **b) if b else {"name": classes[c], "threshold": None})
    all_tp = [s for c in range(n_c) for s in tp_scores[c]]
    all_fp = [s for c in range(n_c) for s in fp_scores[c]]
    pr, rc, f1 = curve(all_tp, all_fp, sum(n_gt))
    overall = best(pr, rc, f1, sum(n_gt))
    return ({"thresholds": ts, "overall": {"precision": pr, "recall": rc, "f1": f1}, "perClass": per_class},
            {"threshold": overall["threshold"] if overall else None, "overall": overall, "perClass": sug_class})


def build_metrics(split, names, preds, gts, classes, conf, iou=0.5):
    """the metrics.json of a split: preds per image are the predictions at a low threshold (at most the `conf` given), gts per image"""
    n_c = len(classes)
    mp, m50, ap50 = coco_map(preds, gts, n_c)
    stats = [{"gt": 0, "tp": 0, "fp": 0} for _ in range(n_c)]
    misses, fps = [], []
    for name, p, g in zip(names, preds, gts):
        hi = [x for x in p if x[1] >= conf]
        taken_by = {}   # pred index (in hi) -> gt index
        for c in range(n_c):
            pi = [i for i, x in enumerate(hi) if x[0] == c]
            gi = [j for j, x in enumerate(g) if x[0] == c]
            stats[c]["gt"] += len(gi)
            if not pi:
                continue
            m = iou_matrix([hi[i][2:] for i in pi], [g[j][1:] for j in gi]) if gi else None
            taken = greedy_match([hi[i][1] for i in pi], m, iou) if gi else [-1] * len(pi)
            for i, tk in zip(pi, taken):
                if tk >= 0:
                    stats[c]["tp"] += 1
                    taken_by[i] = gi[tk]
                else:
                    stats[c]["fp"] += 1
                    fps.append({"image": name, "label": classes[c] if c < n_c else str(c), "score": round(hi[i][1], 4),
                                "box": box_xywh(hi[i][2:])})
        matched = set(taken_by.values())
        allm = iou_matrix([x[2:] for x in p], [x[1:] for x in g]) if p and g else None
        for j, gg in enumerate(g):
            if j in matched:
                continue
            best_iou, best_score, same, other = 0.0, 0.0, False, False
            for i, x in enumerate(p):
                v = allm[i, j]
                if v >= iou:
                    if x[0] == gg[0]:
                        same = True   # a prediction of its class, below conf (or taken by another box of the picture)
                    else:
                        other = True
                if v > best_iou:
                    best_iou, best_score = v, x[1]
            kind = "low_confidence" if same else "wrong_class" if other else "missed"
            misses.append({"image": name, "split": split, "classId": gg[0], "label": classes[gg[0]] if gg[0] < n_c else str(gg[0]), "kind": kind,
                           "box": box_xywh(gg[1:]), "bestScore": round(best_score, 4), "bestIoU": round(best_iou, 4)})
    rank = {"missed": 0, "wrong_class": 1, "low_confidence": 2}
    misses.sort(key=lambda m: (rank[m["kind"]], m["bestScore"], m["bestIoU"]))
    fps.sort(key=lambda f: -f["score"])
    per_class = []
    for c, s in enumerate(stats):
        tp, fp, gt = s["tp"], s["fp"], s["gt"]
        per_class.append({"name": classes[c], "gt": gt, "tp": tp, "fp": fp, "fn": gt - tp, "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                          "recall": round(tp / gt, 4) if gt else 0.0, "ap50": round(ap50[c], 4) if ap50[c] is not None else 0.0})
    curve, suggested = threshold_sweep(preds, gts, classes, iou)
    return {"split": split, "images": len(names), "conf": conf, "iou": iou, "map": round(mp, 4), "map50": round(m50, 4), "perClass": per_class,
            "misses": misses[:200], "falsePositives": fps[:200], "suggested": suggested, "curve": curve}


def box_xywh(b):
    return [round(b[0], 5), round(b[1], 5), round(b[2] - b[0], 5), round(b[3] - b[1], 5)]


# ---------------------------------------------------------------------------------------------------------------------------------------
# the ONNX model: the decode of the worker
# ---------------------------------------------------------------------------------------------------------------------------------------

def eval_onnx(model_path, model_json, dataset, split, out, conf=0.05, report_conf=0.25, threads=2):
    import cv2
    import numpy as np
    import onnxruntime as ort
    with open(model_json) as f:
        meta = json.load(f)
    classes, size = meta["classes"], int(meta["input"])
    if meta.get("decoder", "rtdetr") != "rtdetr":
        raise SystemExit("eval supports the rtdetr decoder only")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    names, preds, gts = [], [], []
    for path in split_files(dataset, split):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(res[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
        logits, boxes = sess.run(None, {name: blob})[:2]
        names.append(os.path.basename(path))
        preds.append(decode_rtdetr(logits[0], boxes[0], conf))
        gts.append(gt_boxes(*read_labels(dataset, split, path)))
    m = build_metrics(split, names, preds, gts, classes, report_conf)
    if out:
        write_json(os.path.join(out, "metrics.json"), m)
    return m


def write_json(path, obj):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------------------------------

def make_model(base, classes, device):
    from transformers import RTDetrForObjectDetection
    m = RTDetrForObjectDetection.from_pretrained(
        base, num_labels=len(classes), id2label={i: c for i, c in enumerate(classes)}, label2id={c: i for i, c in enumerate(classes)},
        ignore_mismatched_sizes=True)
    return m.to(device)


def set_frozen(model, frozen):
    for n, p in model.named_parameters():
        if "backbone" in n:
            p.requires_grad = not frozen


def to_dev(labels, device):
    return [{k: v.to(device) for k, v in l.items()} for l in labels]


def steps_per_epoch(n, batch):
    return max(1, -(-n // batch))


def epoch_batches(n, batch):
    idx = list(range(n))
    random.shuffle(idx)
    return [idx[i:i + batch] for i in range(0, n, batch)]


def time_steps(model, train, batch, device, optimizer=None, warm=1, timed=2):
    """seconds per training step (forward, backward, and the optimiser step when there is one), after `warm` steps that are not counted"""
    model.train()
    ts = []
    for k in range(warm + timed):
        idx = random.sample(range(len(train)), min(batch, len(train)))
        x, labels = train.batch(idx, True)
        t0 = time.time()
        loss = model(pixel_values=x.to(device), labels=to_dev(labels, device)).loss
        if optimizer is not None:
            optimizer.zero_grad()
        else:
            model.zero_grad()
        loss.backward()
        if optimizer is not None:
            optimizer.step()
        model.zero_grad()
        if k >= warm:
            ts.append(time.time() - t0)
    return sum(ts) / len(ts)


def time_val(model, val, batch, device):
    """seconds per validation image (forward only)"""
    import torch
    model.eval()
    idx = list(range(min(batch, len(val))))
    x, labels = val.batch(idx, False)
    with torch.no_grad():
        model(pixel_values=x.to(device), labels=to_dev(labels, device))   # warm
        t0 = time.time()
        model(pixel_values=x.to(device), labels=to_dev(labels, device))
    return (time.time() - t0) / len(idx)


def estimate_totals(sec_step, sec_val_img, train_n, val_n, epochs, batch):
    steps = steps_per_epoch(train_n, batch) * epochs
    return steps, sec_step * steps + sec_val_img * val_n * epochs


def validate(model, val, batch, device, n_classes, conf=0.01):
    """(val loss, mAP, mAP50) of the model on the split (the PyTorch model, the same decode as the worker)"""
    import torch
    model.eval()
    loss_sum, preds, gts = 0.0, [], []
    with torch.no_grad():
        for i in range(0, len(val), batch):
            idx = list(range(i, min(len(val), i + batch)))
            x, labels = val.batch(idx, False)
            out = model(pixel_values=x.to(device), labels=to_dev(labels, device))
            loss_sum += float(out.loss) * len(idx)
            lg, bx = out.logits.float().cpu().numpy(), out.pred_boxes.float().cpu().numpy()
            for k, j in enumerate(idx):
                preds.append(decode_rtdetr(lg[k], bx[k], conf))
                gts.append(gt_boxes(val.cls[j], val.boxes[j]))
            check_stop()
    mp, m50, _ = coco_map(preds, gts, n_classes)
    return loss_sum / max(1, len(val)), mp, m50


def export_onnx(model, size, path):
    import torch

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            out = self.m(pixel_values=pixel_values)
            return out.logits, out.pred_boxes

    model = model.eval().cpu()
    tmp = path + ".tmp"
    try:
        with torch.no_grad():
            torch.onnx.export(Wrap(model), torch.zeros(1, 3, size, size), tmp, input_names=["pixel_values"], output_names=["logits", "pred_boxes"],
                              opset_version=17, do_constant_folding=True, dynamo=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


STATE = {"progress": None}


class Progress(object):
    def __init__(self, out):
        self.path = os.path.join(out, "progress.json")
        self.history, self.last = [], None

    def write(self, event):
        self.last = event
        write_json(self.path, {"last": event, "history": self.history})


def setup_torch(args):
    import torch
    torch.set_num_threads(args.threads)
    random.seed(0)
    torch.manual_seed(0)
    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: torch has no CUDA here")
    return dev


def load_data(args, need_val=True):
    size = round32(args.size)
    classes = read_classes(args.dataset)
    train = Split(args.dataset, "train", size)
    val = Split(args.dataset, "val", size)
    if not len(train):
        raise SystemExit("the dataset has no training pictures (images/train/*.jpg)")
    return size, classes, train, val


def cmd_estimate(args):
    import torch
    dev = setup_torch(args)
    size, classes, train, val = load_data(args)
    model = make_model(args.base, classes, dev)
    set_frozen(model, False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    sec = time_steps(model, train, args.batch, dev, opt)
    n_val = len(val) or len(train)
    sec_v = time_val(model, val if len(val) else train, args.batch, dev)
    steps, total = estimate_totals(sec, sec_v, len(train), n_val, args.epochs, args.batch)
    emit({"event": "estimate", "secPerStep": round(sec, 3), "steps": steps, "totalSec": round(total, 1), "trainImages": len(train), "valImages": len(val)})
    return 0


def cmd_train(args):
    import torch
    dev = setup_torch(args)
    os.makedirs(args.out, exist_ok=True)
    size, classes, train, val = load_data(args)
    if not len(val):
        log("no validation pictures: the training pictures stand in for them (the numbers are then optimistic)")
    vset = val if len(val) else train
    epochs, batch = args.epochs, args.batch
    progress = STATE["progress"] = Progress(args.out)
    ev = {"event": "start", "classes": classes, "trainImages": len(train), "valImages": len(val), "epochs": epochs, "batch": batch, "size": size,
          "device": dev, "base": base_name(args)}
    emit(ev)
    progress.write(ev)
    t_start = time.time()
    model = make_model(args.base, classes, dev)
    freeze = args.freeze_epochs if args.freeze_epochs is not None else max(0, min(3, epochs // 4))
    set_frozen(model, False)
    sec_step = time_steps(model, train, batch, dev, None)   # unfrozen, no optimiser step: the model is as it was loaded
    sec_val = time_val(model, vset, batch, dev)
    steps, total = estimate_totals(sec_step, sec_val, len(train), len(vset), epochs, batch)
    ev = {"event": "estimate", "secPerStep": round(sec_step, 3), "totalSec": round(total, 1)}
    emit(ev)
    progress.write(ev)
    t_start = time.time()
    bb = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr / 10}, {"params": rest, "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr / 10, args.lr], total_steps=max(1, steps), pct_start=0.15)
    best, best_key = None, None
    for epoch in range(1, epochs + 1):
        set_frozen(model, epoch <= freeze)
        model.train()
        tot, n_steps = 0.0, 0
        for idx in epoch_batches(len(train), batch):
            x, labels = train.batch(idx, True)
            loss = model(pixel_values=x.to(dev), labels=to_dev(labels, dev)).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            sched.step()
            tot += float(loss)
            n_steps += 1
            check_stop()
        vloss, mp, m50 = validate(model, vset, batch, dev, len(classes))
        el = time.time() - t_start
        ev = {"event": "epoch", "epoch": epoch, "epochs": epochs, "loss": round(tot / max(1, n_steps), 4), "valLoss": round(vloss, 4), "map": round(mp, 4),
              "map50": round(m50, 4), "elapsedSec": round(el, 1), "etaSec": round(el / epoch * (epochs - epoch), 1)}
        key = (mp, -vloss)
        if best_key is None or key > best_key:
            best_key = key
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ev["best"] = True
        progress.history.append(ev)
        emit(ev)
        progress.write(ev)
    check_stop()
    model.load_state_dict(best)
    onnx_path, json_path = os.path.join(args.out, "model.onnx"), os.path.join(args.out, "model.json")
    export_onnx(model, size, onnx_path)
    meta = {"classes": classes, "decoder": "rtdetr", "input": size, "conf": 0.25, "base": base_name(args), "epochs": epochs, "map": 0.0, "map50": 0.0,
            "trainedAt": now_iso()}
    write_json(json_path, meta)
    split = "val" if len(val) else "train"
    m = eval_onnx(onnx_path, json_path, args.dataset, split, args.out, conf=0.05)   # also writes metrics.json
    if len(split_files(args.dataset, "test")):
        t = eval_onnx(onnx_path, json_path, args.dataset, "test", None, conf=0.05)
        write_json(os.path.join(args.out, "metrics.test.json"), t)
    meta["map"], meta["map50"] = m["map"], m["map50"]
    # the threshold to use on a camera: the best F1 on the held-out pictures (a short training gives low scores, a fixed 0.25 misses most boxes)
    meta["suggestedConf"] = m["suggested"]["threshold"]
    write_json(json_path, meta)
    ev = {"event": "done", "onnx": onnx_path, "modelJson": json_path, "map": m["map"], "map50": m["map50"], "elapsedSec": round(time.time() - t_start, 1)}
    emit(ev)
    progress.write(ev)
    return 0


def cmd_eval(args):
    m = eval_onnx(args.model, args.model_json, args.dataset, args.split, args.out, conf=args.conf, report_conf=0.25, threads=args.threads)
    emit(dict({"event": "metrics"}, **m))
    return 0


def main(argv=None):
    global _OUT
    ap = argparse.ArgumentParser(description="RT-DETR trainer for CamOS custom models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--dataset", required=True)
        p.add_argument("--epochs", type=int, default=12)
        p.add_argument("--batch", type=int, default=4)
        p.add_argument("--size", type=int, default=480)
        p.add_argument("--base", default=None, help="a Hugging Face id or folder (default: the base of the pack, else %s)" % BASE)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])

    t = sub.add_parser("train")
    common(t)
    t.add_argument("--out", required=True)
    t.add_argument("--lr", type=float, default=2e-4, help="learning rate of the detection head (the backbone gets a tenth)")
    t.add_argument("--freeze-epochs", type=int, default=None, help="epochs with the backbone frozen (default: a quarter of the epochs, at most 3)")
    common(sub.add_parser("estimate"))
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--model-json", required=True)
    e.add_argument("--dataset", required=True)
    e.add_argument("--split", default="val", choices=["val", "test", "train"])
    e.add_argument("--out", required=True)
    e.add_argument("--conf", type=float, default=0.05)
    e.add_argument("--threads", type=int, default=2)
    ap.add_argument("--version", action="version", version=TRAINER_VERSION)
    args = ap.parse_args(argv)
    # the base of the pack stands for its model id: a host that names PekingU/rtdetr_r18vd gets the copy of the pack, with no network
    if hasattr(args, "base") and args.base in (None, BASE):
        local = bundled_base()
        args.base = local or BASE
        if local:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
    _OUT = sys.stdout
    sys.stdout = sys.stderr   # whatever a library prints goes to stderr: stdout is the events
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        if args.cmd == "train":
            return cmd_train(args)
        return {"estimate": cmd_estimate, "eval": cmd_eval}[args.cmd](args)
    except Cancelled:
        p = STATE["progress"]
        if p is None:
            return EXIT_CANCELLED
        done = p.history[-1]["epoch"] if p.history else 0
        tmp = os.path.join(args.out, "model.onnx.tmp")
        if os.path.exists(tmp):
            os.remove(tmp)
        ev = {"event": "cancelled", "epoch": done}
        emit(ev)
        p.write(ev)
        return EXIT_CANCELLED
    except SystemExit as e:
        if e.code in (None, 0):
            return 0
        return fail(str(e.code))
    except Exception as e:
        import traceback
        traceback.print_exc()
        return fail("%s: %s" % (type(e).__name__, e))


def fail(message):
    ev = {"event": "error", "message": message}
    emit(ev)
    if STATE["progress"] is not None:
        STATE["progress"].write(ev)
    return 1


if __name__ == "__main__":
    sys.exit(main())
