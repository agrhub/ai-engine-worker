#!/usr/bin/env python3
"""
Reference inference worker (contract 1): one process per (model, device), spoken to in JSON lines on stdin/stdout.
See docs/WORKER-PROTOCOL.md. stderr is the worker's log.

This file holds the protocol, the supervision hooks and the `null` backend (fixed answers, for the contract tests and for
checking a host without any model). Real backends (onnx, openvino...) are classes with load() and infer() registered in BACKENDS.
"""
import base64
import json
import os
import sys
import time

CONTRACT = 1
VERSION = "0.5.0"

STARTED = time.time()


def log(msg):
    sys.stderr.write("camos_worker: %s\n" % msg)
    sys.stderr.flush()


class WorkerError(Exception):
    def __init__(self, code, message=""):
        Exception.__init__(self, message or code)
        self.code = code
        self.message = message or code


class NullBackend(object):
    """Answers what it was told to: options.fixed is a list of {label, classId, confidence, box:[x,y,w,h]} returned for every frame;
    options.delayMs makes each frame take that long (to test timeouts and dropped frames)."""
    name = "null"

    def __init__(self, options):
        self.fixed = options.get("fixed") or []
        self.delay = float(options.get("delayMs", 0)) / 1000.0
        for d in self.fixed:
            box = d.get("box")
            if not isinstance(d.get("label"), str) or not isinstance(box, list) or len(box) != 4:
                raise WorkerError("BAD_MODEL", "a fixed detection needs a label and a box [x, y, w, h]")

    def infer(self, frame):
        if self.delay:
            time.sleep(self.delay)
        return [dict({"label": d["label"], "classId": int(d.get("classId", -1)), "confidence": float(d.get("confidence", 0.9)),
                 "box": [float(v) for v in d["box"]]}, **({"attributes": d["attributes"]} if isinstance(d.get("attributes"), dict) else {})) for d in self.fixed]


BACKENDS = {"null": NullBackend}


def frame_bytes(frame):
    """the frame's bytes: inline (b64) or in a file (path); the host owns the file and may reuse it after the answer"""
    if not isinstance(frame, dict):
        raise WorkerError("BAD_FRAME", "a frame is {format, width, height, path | b64}")
    if "b64" in frame:
        try:
            return base64.b64decode(frame["b64"])
        except Exception:
            raise WorkerError("BAD_FRAME", "b64 is not base64")
    if "path" in frame:
        n = frame.get("bytes")   # a host that reuses one file for every frame says how much of it is this frame
        if n is not None and not (isinstance(n, int) and not isinstance(n, bool) and n >= 0):
            raise WorkerError("BAD_FRAME", "bytes is a count")
        try:
            with open(frame["path"], "rb") as f:
                data = f.read() if n is None else f.read(n)
        except OSError as e:
            raise WorkerError("BAD_FRAME", "cannot read %s: %s" % (frame["path"], e))
        if n is not None and len(data) != n:
            raise WorkerError("BAD_FRAME", "%s holds %d bytes, the frame says %d" % (frame["path"], len(data), n))
        return data
    raise WorkerError("BAD_FRAME", "a frame has path or b64")


# ---------------------------------------------------------------------------------------------------------------------------------------
# onnx backend: ONNX Runtime on CPU, DirectML or CUDA. Needs numpy, onnxruntime and opencv (cv2); without them it is simply not in `backends`.
# Decoders: "yolo" (Ultralytics YOLOv8/11 output [1, 4 + classes, N], letterboxed input) and "rtdetr" (outputs logits [1, 300, classes] and
# boxes [1, 300, 4] as normalised cx, cy, w, h, input stretched to the square).
# ---------------------------------------------------------------------------------------------------------------------------------------

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"]

# the newest ONNX opset the runtime takes on each device (DirectML 1.20 cannot load the opset 18 export of YOLO11: export it again with opset 17)
OPSET_MAX = {"cpu": 21, "cuda": 21, "dml": 17}

# ... and no newer than the installed ONNX Runtime reads (a board with Python 3.8 can only have ORT up to 1.16: opset 19)
_ORT_OPSET = ((1, 18), 21), ((1, 17), 20), ((1, 15), 19), ((1, 14), 18), ((1, 13), 17)


def ort_opset_max(version):
    """the newest default-domain opset an ONNX Runtime of this version string takes (21 for 1.18 and later, 19 for 1.15 and 1.16...)"""
    try:
        v = tuple(int(x) for x in version.split(".")[:2])
    except ValueError:
        return 21
    for since, opset in _ORT_OPSET:
        if v >= since:
            return opset
    return 16


def _varint(b, i):
    n = shift = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 0x7F) << shift
        if not c & 0x80:
            return n, i
        shift += 7


def onnx_opset(path):
    """the default-domain opset of an .onnx file, read from the protobuf (ModelProto.opset_import is field 8: {domain 1, version 2})"""
    with open(path, "rb") as f:
        b = f.read()
    i, found = 0, None
    n = len(b)
    while i < n:
        key, i = _varint(b, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _, i = _varint(b, i)
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        elif wire == 2:
            ln, i = _varint(b, i)
            if field == 8:
                j, end, domain, ver = i, i + ln, "", None
                while j < end:
                    k, j = _varint(b, j)
                    if k & 7 == 0:
                        v, j = _varint(b, j)
                        if k >> 3 == 2:
                            ver = v
                    elif k & 7 == 2:
                        sl, j = _varint(b, j)
                        if k >> 3 == 1:
                            domain = b[j:j + sl].decode("utf-8", "replace")
                        j += sl
                    else:
                        break
                if domain in ("", "ai.onnx") and ver is not None:
                    found = ver
            i += ln
        else:
            break
    return found


def nms(boxes, scores, iou):
    import numpy as np
    idx = np.argsort(-scores)
    keep = []
    while idx.size:
        i = idx[0]
        keep.append(i)
        if idx.size == 1:
            break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        idx = rest[inter / (a + b - inter + 1e-9) <= iou]
    return keep


def _device(device):
    """('cpu', None), ('dml', None) or ('cuda', 0) from a device name like cpu, dml, directml, cuda, cuda:1"""
    d = (device or "cpu").lower()
    if d == "cpu":
        return "cpu", None
    if d in ("dml", "directml"):
        return "dml", None
    if d == "cuda" or d.startswith("cuda:"):
        return "cuda", int(d.split(":")[1]) if ":" in d else 0
    raise WorkerError("NO_DEVICE", "the onnx backend runs on cpu, dml or cuda[:N], not %s" % device)


class OnnxBackend(object):
    name = "onnx"

    def __init__(self, options):
        import numpy as np
        import cv2
        import onnxruntime as ort
        self.np, self.cv2 = np, cv2
        path = options.get("path")
        if not path or not os.path.isfile(path):
            raise WorkerError("BAD_MODEL", "the model file %s does not exist" % path)
        kind, index = _device(options.get("device"))
        self.device = options.get("device", "cpu")
        opset = onnx_opset(path)
        cap = int(options.get("maxOpset", min(OPSET_MAX[kind], ort_opset_max(getattr(ort, "__version__", "")))))
        if opset is not None and opset > cap:
            raise WorkerError("BAD_MODEL", "the model is opset %d, %s takes up to %d: export it again with opset %d" % (opset, kind, cap, cap))
        self.opset = opset
        provider = {"cpu": "CPUExecutionProvider", "dml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider"}[kind]
        if provider not in ort.get_available_providers():
            raise WorkerError("NO_DEVICE", "%s is not in this build (have %s)" % (provider, ", ".join(ort.get_available_providers())))
        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers = [provider]
        if kind == "cpu":
            so.intra_op_num_threads = int(options.get("threads", 2))
        elif kind == "dml":
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        else:
            providers = [("CUDAExecutionProvider", {"device_id": index})]
        sess = None
        # DirectML fails on some graphs at the full optimisation level: try the lower ones
        levels = [ort.GraphOptimizationLevel.ORT_ENABLE_ALL]
        if kind == "dml":
            levels += [ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, ort.GraphOptimizationLevel.ORT_DISABLE_ALL]
        last = None
        for lvl in levels:
            try:
                so.graph_optimization_level = lvl
                sess = ort.InferenceSession(path, so, providers=providers)
                break
            except Exception as e:
                last = e
        if sess is None:
            raise WorkerError("BAD_MODEL", "cannot load %s: %s" % (os.path.basename(path), str(last)[:200]))
        # the runtime may quietly fall back to the CPU: refuse that, a host that asked for a GPU wants to know
        if kind != "cpu" and sess.get_providers()[0] != provider:
            raise WorkerError("NO_DEVICE", "%s did not take the model (running on %s)" % (provider, sess.get_providers()[0]))
        self.sess = sess
        self.in_name = sess.get_inputs()[0].name
        shape = sess.get_inputs()[0].shape
        side = shape[2] if isinstance(shape[2], int) else int(options.get("input", 640))
        self.size = side
        # the input may not be square (the vehicle attribute model is 256 wide and 192 high): width and height as the model says
        self.in_h = side
        self.in_w = shape[3] if isinstance(shape[3], int) else side
        self.uint8 = sess.get_inputs()[0].type == "tensor(uint8)"
        self.pad = int(options.get("pad", 114))   # the grey of the letterbox (the CamOS models were trained with black: 0)
        outs = sess.get_outputs()
        self.decoder = options.get("decoder") or ("rtdetr" if len(outs) == 2 else "yolo")
        if self.decoder not in ("yolo", "rtdetr", "attr", "pose"):
            raise WorkerError("BAD_MODEL", "unknown decoder %s" % self.decoder)
        self.conf = float(options.get("conf", 0.25))
        self.iou = float(options.get("iou", 0.45))
        self.names = options.get("classes") or COCO
        # attr: one score per class, the first `split` classes are one attribute (colour), the rest another (type): the label is the best of
        # the first, attributes.type the best of the rest; a best score not above conf gives "other"
        self.split = int(options.get("split", 10))

    def _image(self, frame):
        np, cv2 = self.np, self.cv2
        fmt, data = frame["format"], frame["data"]
        if fmt == "jpeg":
            img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise WorkerError("BAD_FRAME", "not a JPEG")
            return img
        w, h = frame.get("width"), frame.get("height")
        ch = 1 if fmt == "gray8" else 3
        if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0) or len(data) != w * h * ch:
            raise WorkerError("BAD_FRAME", "%s needs width x height x %d bytes" % (fmt, ch))
        img = np.frombuffer(data, dtype=np.uint8).reshape(h, w, ch)
        if fmt == "rgb24":
            return np.ascontiguousarray(img[:, :, ::-1])
        if fmt == "gray8":
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    def infer(self, frame):
        np, cv2 = self.np, self.cv2
        img = self._image(frame)
        h0, w0 = img.shape[:2]
        sz = self.size
        if self.decoder in ("yolo", "attr", "pose"):
            tw, th = self.in_w, self.in_h
            r = min(tw / w0, th / h0)
            nw, nh = int(round(w0 * r)), int(round(h0 * r))
            res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            top, left = (th - nh) // 2, (tw - nw) // 2
            g = self.pad
            pad = cv2.copyMakeBorder(res, top, th - nh - top, left, tw - nw - left, cv2.BORDER_CONSTANT, value=(g, g, g))
            chw = np.ascontiguousarray(pad[:, :, ::-1].transpose(2, 0, 1))
            blob = (chw if self.uint8 else chw.astype(np.float32) / 255.0)[None]
        else:
            res = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_LINEAR)
            blob = np.ascontiguousarray(res[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
        outs = self.sess.run(None, {self.in_name: blob})
        found = []
        if self.decoder == "attr":
            s = outs[0][0]
            first, rest = s[:self.split], s[self.split:len(self.names)]
            ci = int(first.argmax())
            ti = int(rest.argmax()) if len(rest) else 0
            color = self.names[ci] if float(first[ci]) > self.conf else "other"
            kind = self.names[self.split + ti] if len(rest) and float(rest[ti]) > self.conf else "other"
            return [{"label": color, "classId": ci, "confidence": round(float(first[ci]), 4), "box": [0.0, 0.0, 1.0, 1.0],
                     "attributes": {"type": kind, "typeConfidence": round(float(rest[ti]), 4) if len(rest) else 0.0}}]
        if self.decoder == "pose":
            return self._pose(outs[0][0], r, left, top, w0, h0)
        if self.decoder == "yolo":
            p = outs[0][0]
            if p.shape[0] > p.shape[1]:   # YOLOv5 [N, 5 + classes: x y w h objectness classes...]: the columns of YOLOv8 are the other way
                p = p[:, [0, 1, 2, 3] + list(range(5, p.shape[1]))]
            else:
                p = p.T
            cs = p[:, 4:]
            cid = cs.argmax(1)
            conf = cs[np.arange(len(p)), cid]
            m = conf >= self.conf
            p, cid, conf = p[m], cid[m], conf[m]
            if len(p):
                cx, cy, w, hh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
                b = np.stack([cx - w / 2, cy - hh / 2, cx + w / 2, cy + hh / 2], 1)
                b[:, [0, 2]] = (b[:, [0, 2]] - left) / r
                b[:, [1, 3]] = (b[:, [1, 3]] - top) / r
                for i in nms(b + cid[:, None] * 10000.0, conf, self.iou):
                    found.append((int(cid[i]), float(conf[i]), b[i][0], b[i][1], b[i][2], b[i][3]))
        else:
            logits, boxes = outs[0][0], outs[1][0]
            s = 1.0 / (1.0 + np.exp(-logits))
            cid = s.argmax(1)
            conf = s[np.arange(len(s)), cid]
            m = conf >= self.conf
            for c, sc, bb in zip(cid[m], conf[m], boxes[m]):
                cx, cy, w, hh = bb
                found.append((int(c), float(sc), (cx - w / 2) * w0, (cy - hh / 2) * h0, (cx + w / 2) * w0, (cy + hh / 2) * h0))
        out = []
        for c, sc, x1, y1, x2, y2 in found:
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w0), x2), min(float(h0), y2)
            if x2 <= x1 or y2 <= y1:
                continue
            # plain Python numbers: the answer is written as JSON, which numpy scalars (float32) are not
            out.append({"label": self.names[c] if c < len(self.names) else str(c), "classId": int(c), "confidence": round(float(sc), 4),
                        "box": [round(float(x1 / w0), 5), round(float(y1 / h0), 5), round(float((x2 - x1) / w0), 5), round(float((y2 - y1) / h0), 5)]})
        return out

    def _pose(self, p, r, left, top, w0, h0):
        """YOLOv8-pose [56, N]: box (cx, cy, w, h), the person score, 17 COCO keypoints (x, y, score); one person per detection, the
        keypoints in attributes.keypoints as [x, y, score] with x and y fractions of the frame (KEYPOINTS names them)"""
        np = self.np
        p = p.T
        conf = p[:, 4]
        m = conf >= self.conf
        p, conf = p[m], conf[m]
        out = []
        if not len(p):
            return out
        cx, cy, w, hh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        b = np.stack([cx - w / 2, cy - hh / 2, cx + w / 2, cy + hh / 2], 1)
        b[:, [0, 2]] = (b[:, [0, 2]] - left) / r
        b[:, [1, 3]] = (b[:, [1, 3]] - top) / r
        for i in nms(b, conf, self.iou):
            x1, y1, x2, y2 = max(0.0, b[i][0]), max(0.0, b[i][1]), min(float(w0), b[i][2]), min(float(h0), b[i][3])
            if x2 <= x1 or y2 <= y1:
                continue
            k = p[i][5:].reshape(-1, 3)
            kps = [[round(float(min(max((kx - left) / r / w0, 0.0), 1.0)), 5), round(float(min(max((ky - top) / r / h0, 0.0), 1.0)), 5),
                    round(float(ks), 4)] for kx, ky, ks in k]
            out.append({"label": "person", "classId": 0, "confidence": round(float(conf[i]), 4),
                        "box": [round(float(x1 / w0), 5), round(float(y1 / h0), 5), round(float((x2 - x1) / w0), 5), round(float((y2 - y1) / h0), 5)],
                        "attributes": {"keypoints": kps}})
        return out


# the 17 keypoints of the pose decoder, in the order of attributes.keypoints
KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# ocr backend: PaddleOCR PP-OCRv4 (text detection DB + text recognition CTC), the pipeline of PaddleOCR without Paddle: both models are ONNX.
# load options: det (path of the detection model), rec (path of the recognition model), keys (the character list, one per line); the answer to a
# frame is one detection per text line: label "text", the box that holds it, attributes.text and attributes.points ("x,y;x,y;x,y;x,y" in pixels,
# clockwise from the top left).
# ---------------------------------------------------------------------------------------------------------------------------------------

class OcrBackend(object):
    name = "ocr"
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, options):
        import numpy as np
        import cv2
        import onnxruntime as ort
        self.np, self.cv2 = np, cv2
        for k in ("det", "rec", "keys"):
            if not options.get(k) or not os.path.isfile(options[k]):
                raise WorkerError("BAD_MODEL", "the ocr backend needs the file %s (got %s)" % (k, options.get(k)))
        kind, index = _device(options.get("device"))
        if kind == "dml":
            raise WorkerError("NO_DEVICE", "the ocr backend runs on cpu or cuda")
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[kind]
        if provider not in ort.get_available_providers():
            raise WorkerError("NO_DEVICE", "%s is not in this build" % provider)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if kind == "cpu":
            so.intra_op_num_threads = int(options.get("threads", 2))
        providers = [provider] if kind == "cpu" else [("CUDAExecutionProvider", {"device_id": index})]
        try:
            self.det = ort.InferenceSession(options["det"], so, providers=providers)
            self.rec = ort.InferenceSession(options["rec"], so, providers=providers)
        except Exception as e:
            raise WorkerError("BAD_MODEL", "cannot load the ocr models: %s" % str(e)[:200])
        with open(options["keys"], encoding="utf-8") as f:
            keys = f.read().split("\n")
        if keys and keys[-1] == "":
            keys.pop()
        self.table = ["blank"] + keys + [" "]
        self.limit = int(options.get("limitSideLen", 960))
        self.thresh = float(options.get("thresh", 0.3))
        self.box_thresh = float(options.get("boxThresh", 0.6))
        self.unclip_ratio = float(options.get("unclipRatio", 1.6))
        self.min_score = float(options.get("conf", 0.5))   # lines the recognition is less sure of than this are dropped
        self.decoder = "ocr"

    def _image(self, frame):
        return OnnxBackend._image(self, frame)

    def _mini_box(self, contour):
        cv2, np = self.cv2, self.np
        rect = cv2.minAreaRect(contour)
        pts = sorted(cv2.boxPoints(rect).tolist(), key=lambda p: p[0])
        left, right = pts[:2], pts[2:]
        tl, bl = (left[0], left[1]) if left[0][1] <= left[1][1] else (left[1], left[0])
        tr, br = (right[0], right[1]) if right[0][1] <= right[1][1] else (right[1], right[0])
        return np.array([tl, tr, br, bl], dtype=np.float32), min(rect[1])

    def _unclip(self, box):
        np, cv2 = self.np, self.cv2
        area = cv2.contourArea(box)
        length = cv2.arcLength(box, True)
        if length <= 0:
            return None
        dist = area * self.unclip_ratio / length
        # the offset polygon of a rectangle (what pyclipper gives PaddleOCR): the rectangle grown by dist on every side, along its own axes
        tl, tr, br, bl = box
        un, vn = np.linalg.norm(tr - tl), np.linalg.norm(bl - tl)
        if un == 0 or vn == 0:
            return None
        u, v = (tr - tl) / un * dist, (bl - tl) / vn * dist
        return np.array([tl - u - v, tr + u - v, br + u + v, bl - u + v], dtype=np.float32)

    def _boxes(self, prob, w0, h0):
        np, cv2 = self.np, self.cv2
        hh, ww = prob.shape
        bitmap = (prob > self.thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours[:1000]:
            box, side = self._mini_box(c)
            if side < 3:
                continue
            xs, ys = box[:, 0], box[:, 1]
            x0, x1 = int(np.clip(np.floor(xs.min()), 0, ww - 1)), int(np.clip(np.ceil(xs.max()), 0, ww - 1))
            y0, y1 = int(np.clip(np.floor(ys.min()), 0, hh - 1)), int(np.clip(np.ceil(ys.max()), 0, hh - 1))
            mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
            cv2.fillPoly(mask, [(box - [x0, y0]).astype(np.int32)], 1)
            score = float(cv2.mean(prob[y0:y1 + 1, x0:x1 + 1], mask)[0])
            if score < self.box_thresh:
                continue
            grown = self._unclip(box)
            if grown is None:
                continue
            big, side = self._mini_box(grown.reshape(-1, 1, 2))
            if side < 5:
                continue
            big[:, 0] = np.clip(big[:, 0] / ww * w0, 0, w0)
            big[:, 1] = np.clip(big[:, 1] / hh * h0, 0, h0)
            out.append((big, score))
        # top to bottom, then left to right; boxes whose tops are less than 10 pixels apart are on the same row (as PaddleOCR sorts them)
        out.sort(key=lambda b: (float(b[0][0][1]), float(b[0][0][0])))
        for i in range(len(out) - 1):
            for j in range(i, -1, -1):
                if abs(float(out[j + 1][0][0][1]) - float(out[j][0][0][1])) < 10 and float(out[j + 1][0][0][0]) < float(out[j][0][0][0]):
                    out[j], out[j + 1] = out[j + 1], out[j]
                else:
                    break
        return out

    def _crop(self, img, box):
        np, cv2 = self.np, self.cv2
        w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
        h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
        if w < 1 or h < 1:
            return None
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(box, dst), (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
        if h / float(w) >= 1.5:   # a vertical line: turn it
            crop = np.rot90(crop)
        return crop

    def _recognise(self, crop):
        np, cv2 = self.np, self.cv2
        shape = self.rec.get_inputs()[0].shape
        ih = shape[2] if isinstance(shape[2], int) else 48
        h, w = crop.shape[:2]
        rw = min(max(int(np.ceil(ih * w / float(h))), 8), 3200)
        res = cv2.resize(crop, (rw, ih))
        x = res[:, :, ::-1].astype(np.float32).transpose(2, 0, 1) / 255.0
        x = ((x - 0.5) / 0.5)[None].astype(np.float32)
        logits = self.rec.run(None, {self.rec.get_inputs()[0].name: x})[0][0]
        idx = logits.argmax(1)
        prob = logits[np.arange(len(idx)), idx]
        chars, scores, last = [], [], 0
        for i, p in zip(idx, prob):
            if i != 0 and i != last and i < len(self.table):
                chars.append(self.table[i])
                scores.append(float(p))
            last = i
        return "".join(chars), (sum(scores) / len(scores) if scores else 0.0)

    def infer(self, frame):
        np, cv2 = self.np, self.cv2
        img = self._image(frame)
        h0, w0 = img.shape[:2]
        ratio = 1.0
        if max(h0, w0) > self.limit:
            ratio = self.limit / float(max(h0, w0))
        rh = max(int(round(h0 * ratio / 32.0)) * 32, 32)
        rw = max(int(round(w0 * ratio / 32.0)) * 32, 32)
        res = cv2.resize(img, (rw, rh))
        x = res[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - np.array(self.MEAN, dtype=np.float32)) / np.array(self.STD, dtype=np.float32)).transpose(2, 0, 1)[None].astype(np.float32)
        prob = self.det.run(None, {self.det.get_inputs()[0].name: x})[0][0, 0]
        out = []
        for box, dscore in self._boxes(prob, w0, h0):
            crop = self._crop(img, box)
            if crop is None:
                continue
            text, score = self._recognise(crop)
            if not text or score < self.min_score:
                continue
            x1, y1, x2, y2 = float(box[:, 0].min()), float(box[:, 1].min()), float(box[:, 0].max()), float(box[:, 1].max())
            out.append({"label": "text", "classId": 0, "confidence": round(score, 4),
                        "box": [round(x1 / w0, 5), round(y1 / h0, 5), round((x2 - x1) / w0, 5), round((y2 - y1) / h0, 5)],
                        "attributes": {"text": text, "points": ";".join("%.1f,%.1f" % (p[0], p[1]) for p in box), "boxScore": round(dscore, 4)}})
        return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# openvocab backend: open-vocabulary detection with OWLv2 (Apache-2.0, Hugging Face transformers, torch). The text prompts are the model's
# classes: "a person wearing a helmet". Needs torch, transformers, numpy and opencv; without them it is not in `backends`.
# load options: queries (the prompts), classOf (the project class of each query), classes (class names), conf (0.2), iou (per-class NMS, 0.5),
# a classOf of -1 marks a NEGATIVE query: still run, answered with classId -1 and label = the query text (the host drops positives under it);
# threads (torch, 4), maxDetections (100), model (HF id, default OWLV2_DEFAULT; `path` of the load, a local HF directory, wins), template (wraps
# each query: "a photo of {}"; the queries are used verbatim without it).
# ---------------------------------------------------------------------------------------------------------------------------------------

OWLV2_DEFAULT = "google/owlv2-base-patch16-ensemble"
SIMILAR_MAX = 30   # the most boxes one image-guided search answers


def _int_list(v, what):
    if not isinstance(v, list):
        raise WorkerError("BAD_MODEL", "%s is a list" % what)
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, int) or x < -1:
            raise WorkerError("BAD_MODEL", "%s holds class indexes (integers, 0 or more; -1 for a negative query)" % what)
        out.append(x)
    return out


def parse_openvocab_options(options):
    """the validated options of the openvocab backend: queries, classOf, classes, conf, iou, threads, maxDetections, model, template"""
    q = options.get("queries")
    if not isinstance(q, list) or not q or not all(isinstance(x, str) and x.strip() for x in q):
        raise WorkerError("BAD_MODEL", "the openvocab backend needs options.queries: a list of text prompts")
    queries = [x.strip() for x in q]
    class_of = options.get("classOf")
    class_of = list(range(len(queries))) if class_of is None else _int_list(class_of, "classOf")
    if len(class_of) != len(queries):
        raise WorkerError("BAD_MODEL", "classOf has %d entries, queries %d" % (len(class_of), len(queries)))
    classes = options.get("classes")
    if classes is None:
        classes = list(queries) if class_of == list(range(len(queries))) else [str(i) for i in range(max(class_of) + 1)]
    if not isinstance(classes, list) or not all(isinstance(x, str) for x in classes):
        raise WorkerError("BAD_MODEL", "classes is a list of names")
    if max(class_of) >= len(classes):
        raise WorkerError("BAD_MODEL", "classOf points at class %d, classes has %d names" % (max(class_of), len(classes)))
    try:
        conf, iou = float(options.get("conf", 0.2)), float(options.get("iou", 0.5))
        threads, max_det = int(options.get("threads", 4)), int(options.get("maxDetections", 100))
    except (TypeError, ValueError):
        raise WorkerError("BAD_MODEL", "conf, iou, threads and maxDetections are numbers")
    template = options.get("template")
    if template is not None and (not isinstance(template, str) or "{}" not in template):
        raise WorkerError("BAD_MODEL", "template is a string with {} where the query goes")
    return {"queries": queries, "classOf": class_of, "classes": classes, "conf": conf, "iou": iou, "threads": max(1, threads),
            "maxDetections": max(1, max_det), "model": options.get("model") or OWLV2_DEFAULT, "template": template}


def unpad_boxes(boxes, w0, h0):
    """OWLv2 boxes (cx, cy, w, h as fractions of the SQUARE the model saw: the frame padded at the right and bottom up to max(w, h)) as
    [x1, y1, x2, y2] fractions of the real frame, clipped to it"""
    import numpy as np
    side = float(max(w0, h0))
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1, y1 = (b[:, 0] - b[:, 2] / 2) * side / w0, (b[:, 1] - b[:, 3] / 2) * side / h0
    x2, y2 = (b[:, 0] + b[:, 2] / 2) * side / w0, (b[:, 1] + b[:, 3] / 2) * side / h0
    return np.clip(np.stack([x1, y1, x2, y2], 1), 0.0, 1.0)


def merge_queries(scores, boxes, class_of, conf, iou, max_det):
    """scores [N, Q] (probabilities), boxes [N, 4] (x1, y1, x2, y2): one score per class and box (the best of the class's queries), the
    boxes under conf dropped, NMS inside each class, best first: [(classId, score, [x1, y1, x2, y2], query)]. A query whose class is -1 is
    negative: each is its own group, answered with classId -1 and its own index as `query` (for a class, `query` is its best query)."""
    import numpy as np
    scores = np.asarray(scores, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    found = []
    groups = [(c, [i for i, k in enumerate(class_of) if k == c]) for c in sorted(set(class_of)) if c >= 0]
    groups += [(-1, [i]) for i, k in enumerate(class_of) if k < 0]
    for c, cols in groups:
        s = scores[:, cols].max(1)
        m = np.nonzero(s >= conf)[0]
        if not len(m):
            continue
        b, sc = boxes[m], s[m]
        for i in nms(b, sc, iou):
            found.append((c, float(sc[i]), b[i].tolist(), cols[int(scores[m[i]][cols].argmax())]))
    found.sort(key=lambda d: -d[1])
    return found[:max_det]


class OpenVocabBackend(object):
    name = "openvocab"

    def __init__(self, options):
        import numpy as np
        import cv2
        import torch
        self.np, self.cv2, self.torch = np, cv2, torch
        o = parse_openvocab_options(options)
        self.queries, self.class_of, self.names = o["queries"], o["classOf"], o["classes"]
        self.conf, self.iou, self.max_det, self.template = o["conf"], o["iou"], o["maxDetections"], o["template"]
        self.decoder = "owlv2"
        self.device = options.get("device", "cpu")
        d = (self.device or "cpu").lower()
        if d != "cpu" and not (d == "cuda" or d.startswith("cuda:")):
            raise WorkerError("NO_DEVICE", "the openvocab backend runs on cpu or cuda[:N], not %s" % self.device)
        if d.startswith("cuda") and not torch.cuda.is_available():
            raise WorkerError("NO_DEVICE", "torch has no CUDA here")
        source = options.get("path") or o["model"]
        if options.get("path") and not os.path.isdir(options["path"]):
            raise WorkerError("BAD_MODEL", "the model directory %s does not exist" % options["path"])
        torch.set_num_threads(o["threads"])
        try:
            from transformers import Owlv2Processor, Owlv2ForObjectDetection
            self.processor = Owlv2Processor.from_pretrained(source)
            self.model = Owlv2ForObjectDetection.from_pretrained(source).to(d).eval()
        except Exception as e:
            raise WorkerError("BAD_MODEL", "cannot load the model %s: %s" % (source, str(e)[:300]))
        self.dev = d
        prompts = [self.template.format(q) for q in self.queries] if self.template else self.queries
        self.inputs_text = self.processor(text=[prompts], return_tensors="pt")   # tokenised once
        self._predict(np.full((64, 64, 3), 114, np.uint8))   # warm: the model is ready when load answers

    def _image(self, frame):
        return OnnxBackend._image(self, frame)

    def _boxes(self, boxes, w0, h0):
        return unpad_boxes(boxes, w0, h0)

    def _predict(self, img):
        """(scores [N, Q] probabilities, boxes [N, 4] cx, cy, w, h as fractions of the padded square) of a BGR image"""
        torch = self.torch
        rgb = self.np.ascontiguousarray(img[:, :, ::-1])
        px = self.processor(images=rgb, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            out = self.model(input_ids=self.inputs_text["input_ids"].to(self.dev), attention_mask=self.inputs_text["attention_mask"].to(self.dev),
                             pixel_values=px.to(self.dev))
            return torch.sigmoid(out.logits[0]).float().cpu().numpy(), out.pred_boxes[0].float().cpu().numpy()

    # ---- tiles (SAHI-like): small far-away objects get more pixels when the frame is cut into overlapping tiles
    def _tile_rects(self, w0, h0, n, overlap=0.2):
        """n x n tiles of a w0 x h0 frame, each overlapping its neighbours by `overlap` of a tile: [(x, y, w, h)] in pixels"""
        n = max(1, int(n))
        tw, th = w0 / (n - (n - 1) * overlap), h0 / (n - (n - 1) * overlap)
        step_x, step_y = (w0 - tw) / (n - 1) if n > 1 else 0, (h0 - th) / (n - 1) if n > 1 else 0
        return [(int(round(i * step_x)), int(round(j * step_y)), int(round(tw)), int(round(th))) for j in range(n) for i in range(n)]

    def _found_text(self, img, tiles=1):
        """[(classId, score, [x1, y1, x2, y2] fractions of img, query)] for the text queries, on the whole image or on n x n tiles (+ the whole)"""
        np = self.np
        h0, w0 = img.shape[:2]
        scores, boxes = self._predict(img)
        found = merge_queries(scores, self._boxes(boxes, w0, h0), self.class_of, self.conf, self.iou, 10 ** 6)
        if tiles and tiles > 1:
            for (x, y, w, h) in self._tile_rects(w0, h0, tiles):
                sc, bx = self._predict(img[y:y + h, x:x + w])
                for c, s, (x1, y1, x2, y2), q in merge_queries(sc, self._boxes(bx, w, h), self.class_of, self.conf, self.iou, 10 ** 6):
                    found.append((c, s, [(x + x1 * w) / w0, (y + y1 * h) / h0, (x + x2 * w) / w0, (y + y2 * h) / h0], q))
            found = self._nms_groups(found)
        found.sort(key=lambda d: -d[1])
        return found[:self.max_det]

    def _nms_groups(self, found):
        """per-class NMS over the boxes of several tiles (negative queries: each its own group, as in merge_queries)"""
        np = self.np
        out, groups = [], {}
        for d in found:
            groups.setdefault((d[0], d[3]) if d[0] < 0 else (d[0], -1), []).append(d)
        for g in groups.values():
            b = np.array([d[2] for d in g], dtype=np.float64)
            s = np.array([d[1] for d in g], dtype=np.float64)
            out += [g[i] for i in nms(b, s, self.iou)]
        return out

    def _similar(self, img, exemplars, threshold):
        """OWLv2 image-guided detection: the example boxes ([x, y, w, h] fractions of the frame) are cut out as query images and every box of the
        frame is scored against them (the best of the examples): [(score, [x1, y1, x2, y2])], best first, per-box NMS"""
        np, torch = self.np, self.torch
        h0, w0 = img.shape[:2]
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        target = self.processor(images=rgb, return_tensors="pt")["pixel_values"].to(self.dev)
        best_s, best_b = [], []
        for (ex, ey, ew, eh) in exemplars:
            x1, y1 = max(0, int(ex * w0)), max(0, int(ey * h0))
            x2, y2 = min(w0, max(x1 + 2, int((ex + ew) * w0))), min(h0, max(y1 + 2, int((ey + eh) * h0)))
            crop = rgb[y1:y2, x1:x2]
            if crop.shape[0] < 2 or crop.shape[1] < 2:
                continue
            q = self.processor(images=crop, return_tensors="pt")["pixel_values"].to(self.dev)
            with torch.inference_mode():
                out = self.model.image_guided_detection(pixel_values=target, query_pixel_values=q)
            sc = torch.sigmoid(out.logits[0]).float().cpu().numpy().reshape(-1)
            bx = out.target_pred_boxes[0].float().cpu().numpy()
            best_s.append(sc)
            best_b.append(unpad_boxes(bx, w0, h0))
        if not best_s:
            return []
        scores = np.concatenate(best_s)
        boxes = np.concatenate(best_b, 0)
        keep = np.nonzero(scores >= threshold)[0]
        if not len(keep):
            return []
        b, s = boxes[keep], scores[keep]
        found = [(float(s[i]), b[i].tolist()) for i in nms(b, s, 0.3)]
        # image-guided scores are not calibrated like the text ones: next to the best match (the example itself scores about 1) a weak one is noise
        floor = max(threshold, 0.5 * found[0][0]) if found else threshold
        return [d for d in found if d[0] >= floor][:SIMILAR_MAX]

    def infer(self, frame, extra=None):
        """extra (optional, per call): {"tiles": n} cuts the frame into n x n tiles; {"exemplars": [[x, y, w, h]...], "threshold": 0.3, "classId": 0,
        "label": "name"} answers the boxes that look like the examples (image-guided) instead of the text queries"""
        extra = extra or {}
        img = self._image(frame)
        h0, w0 = img.shape[:2]
        out = []
        ex = extra.get("exemplars")
        if ex:
            if not isinstance(ex, list) or not all(isinstance(e, list) and len(e) == 4 and all(isinstance(v, (int, float)) for v in e) for e in ex):
                raise WorkerError("BAD_REQUEST", "exemplars is a list of [x, y, w, h] fractions of the frame")
            cid, label = int(extra.get("classId", 0)), str(extra.get("label", "similar"))
            for sc, (x1, y1, x2, y2) in self._similar(img, ex, float(extra.get("threshold", 0.3)))[:self.max_det]:
                if x2 > x1 and y2 > y1:
                    out.append({"label": label, "classId": cid, "confidence": round(sc, 4),
                                "box": [round(x1, 5), round(y1, 5), round(x2 - x1, 5), round(y2 - y1, 5)]})
            return out
        tiles = int(extra.get("tiles", 1) or 1)
        if tiles < 1 or tiles > 4:
            raise WorkerError("BAD_REQUEST", "tiles is 1 to 4")
        for c, sc, (x1, y1, x2, y2), qi in self._found_text(img, tiles):
            if x2 <= x1 or y2 <= y1:
                continue
            out.append({"label": self.queries[qi] if c < 0 else self.names[c] if c < len(self.names) else str(c), "classId": int(c), "confidence": round(float(sc), 4),
                        "box": [round(x1, 5), round(y1, 5), round(x2 - x1, 5), round(y2 - y1, 5)]})
        return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# openvocab backend on ONNX Runtime: the same OWL-ViT / OWLv2 detector as above from the files of the open-vocabulary pack (no torch, no
# transformers), as the draft engine of the CamOS browser runs it, so a draft looks the same on the server and in the browser. The load `path`
# is the folder of one model of the pack: config.json (model_type owlvit or owlv2), vocab.json and merges.txt (the CLIP tokenizer),
# onnx/model.onnx (fp32, the default: the int8 model_quantized.onnx of options.dtype "q8" is faster but scores clear objects about a
# third lower) and onnx/class_head.onnx. The export answers
# logits, pred_boxes, text_embeds and image_embeds; the class head (dense0, logit_shift, logit_scale of the same weights) scores the patches
# against any query embedding, which gives text queries (embedded once and kept) and image-guided search (the class embedding of the
# predicted box that best covers an example).
# ---------------------------------------------------------------------------------------------------------------------------------------

OPENVOCAB_PROFILES = {
    # input size, patch grid, padded to a square at the right and bottom (OWLv2) or stretched (OWL-ViT)
    "owlvit": {"size": 768, "grid": 24, "pad": False},
    "owlv2": {"size": 960, "grid": 60, "pad": True},
}
OPENVOCAB_DTYPES = {"fp32": "model.onnx", "fp16": "model_fp16.onnx", "q8": "model_quantized.onnx"}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_MAX_TOKENS = 16   # what OWL-ViT and OWLv2 were trained with


def _clip_bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class ClipTokenizer(object):
    """the byte-level BPE of CLIP from vocab.json and merges.txt, as the Hugging Face CLIPTokenizer pads and cuts for OWL-ViT (16 tokens,
    start and end tokens, padding with the pad token of special_tokens_map.json, else 0); without ftfy (prompts are plain text)"""

    def __init__(self, folder):
        import re
        with open(os.path.join(folder, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(os.path.join(folder, "merges.txt"), encoding="utf-8") as f:
            lines = [l for l in f.read().split("\n")[1:] if l.strip()]
        self.ranks = {tuple(l.split()): i for i, l in enumerate(lines)}
        self.byte_enc = _clip_bytes_to_unicode()
        self.bos, self.eos = self.vocab["<|startoftext|>"], self.vocab["<|endoftext|>"]
        self.pad, self.pad_text = 0, None
        sp = os.path.join(folder, "special_tokens_map.json")
        if os.path.isfile(sp):
            with open(sp, encoding="utf-8") as f:
                p = json.load(f).get("pad_token")
            p = p.get("content") if isinstance(p, dict) else p
            if isinstance(p, str) and p in self.vocab:
                self.pad = self.vocab[p]
                self.pad_text = p if not p.startswith("<|") else None
        # \p{L}+ | \p{N} | [^\s\p{L}\p{N}]+ of CLIP, with the letters and digits of Python's re
        self.pat = re.compile(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+", re.IGNORECASE)
        self.cache = {}

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = list(token[:-1]) + [token[-1] + "</w>"]
        while len(word) > 1:
            rank, i = min((self.ranks.get((word[k], word[k + 1]), 1 << 30), k) for k in range(len(word) - 1))
            if rank == 1 << 30:
                break
            a, b = word[i], word[i + 1]
            out, j = [], 0
            while j < len(word):
                if j < len(word) - 1 and word[j] == a and word[j + 1] == b:
                    out.append(a + b)
                    j += 2
                else:
                    out.append(word[j])
                    j += 1
            word = out
        self.cache[token] = word
        return word

    def ids(self, text):
        text = " ".join(text.split()).lower()
        out = []
        # the pad token ("!" for OWL-ViT) is a special token: Hugging Face cuts it out of the text first and gives its own id
        pieces = text.split(self.pad_text) if self.pad_text else [text]
        for k, piece in enumerate(pieces):
            if k:
                out.append(self.pad)
            for t in self.pat.findall(piece):
                t = "".join(self.byte_enc[b] for b in t.encode("utf-8"))
                out += [self.vocab[p] for p in self._bpe(t) if p in self.vocab]
        return out

    def batch(self, texts, length=CLIP_MAX_TOKENS):
        """input_ids and attention_mask [len(texts), length] (int64): start, tokens cut to fit, end, padding"""
        import numpy as np
        ids = np.full((len(texts), length), self.pad, dtype=np.int64)
        mask = np.zeros((len(texts), length), dtype=np.int64)
        for k, t in enumerate(texts):
            row = [self.bos] + self.ids(t)[:length - 2] + [self.eos]
            ids[k, :len(row)] = row
            mask[k, :len(row)] = 1
        return ids, mask


def openvocab_onnx_folder(path):
    """whether `path` is a model folder of the open-vocabulary pack (an ONNX export with its class head)"""
    return bool(path) and os.path.isfile(os.path.join(path, "config.json")) and os.path.isfile(os.path.join(path, "onnx", "class_head.onnx"))


class OpenVocabOnnxBackend(OpenVocabBackend):
    name = "openvocab"

    def __init__(self, options):
        import numpy as np
        import cv2
        import onnxruntime as ort
        self.np, self.cv2 = np, cv2
        o = parse_openvocab_options(options)
        self.queries, self.class_of, self.names = o["queries"], o["classOf"], o["classes"]
        self.conf, self.iou, self.max_det, self.template = o["conf"], o["iou"], o["maxDetections"], o["template"]
        folder = options.get("path")
        if not openvocab_onnx_folder(folder):
            raise WorkerError("BAD_MODEL", "%s is not a model folder of the open-vocabulary pack" % folder)
        try:
            with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
                family = json.load(f).get("model_type")
        except (OSError, ValueError) as e:
            raise WorkerError("BAD_MODEL", "cannot read %s/config.json: %s" % (folder, e))
        if family not in OPENVOCAB_PROFILES:
            raise WorkerError("BAD_MODEL", "the open-vocabulary model is %s; this worker knows %s" % (family, ", ".join(sorted(OPENVOCAB_PROFILES))))
        self.decoder = family
        p = OPENVOCAB_PROFILES[family]
        self.size, self.grid, self.pad = p["size"], p["grid"], p["pad"]
        dtype = options.get("dtype", "fp32")
        if dtype not in OPENVOCAB_DTYPES:
            raise WorkerError("BAD_MODEL", "dtype is one of %s" % ", ".join(sorted(OPENVOCAB_DTYPES)))
        model = os.path.join(folder, "onnx", OPENVOCAB_DTYPES[dtype])
        if not os.path.isfile(model):
            raise WorkerError("BAD_MODEL", "the pack has no %s" % OPENVOCAB_DTYPES[dtype])
        self.device = options.get("device", "cpu")
        d = (self.device or "cpu").lower()
        providers = ["CPUExecutionProvider"]
        if d == "cuda" or d.startswith("cuda:"):
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise WorkerError("NO_DEVICE", "ONNX Runtime has no CUDA here")
            providers = [("CUDAExecutionProvider", {"device_id": int(d.split(":")[1]) if ":" in d else 0}), "CPUExecutionProvider"]
        elif d != "cpu":
            raise WorkerError("NO_DEVICE", "the openvocab backend runs on cpu or cuda[:N], not %s" % self.device)
        so = ort.SessionOptions()
        so.intra_op_num_threads = o["threads"]
        try:
            self.session = ort.InferenceSession(model, so, providers=providers)
            hs = ort.SessionOptions()
            hs.intra_op_num_threads = 1
            self.head = ort.InferenceSession(os.path.join(folder, "onnx", "class_head.onnx"), hs, providers=["CPUExecutionProvider"])
            self.tokenizer = ClipTokenizer(folder)
        except Exception as e:
            raise WorkerError("BAD_MODEL", "cannot load the open-vocabulary model %s: %s" % (folder, str(e)[:300]))
        self.dev = d
        self.prompts = [self.template.format(q) for q in self.queries] if self.template else list(self.queries)
        self.text = None   # the embeddings of the prompts, [Q, 512], from the first frame
        self._predict(np.full((64, 64, 3), 114, np.uint8))   # warm: the model is ready when load answers

    def _pixels(self, img):
        """the [1, 3, size, size] float input of a BGR image (CLIP mean and std), padded with grey at the right and bottom for OWLv2"""
        np, cv2 = self.np, self.cv2
        h0, w0 = img.shape[:2]
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        if self.pad:
            k = self.size / float(max(h0, w0))
            w1, h1 = max(1, int(round(w0 * k))), max(1, int(round(h0 * k)))
            canvas = np.full((self.size, self.size, 3), 128, np.uint8)
            canvas[:h1, :w1] = cv2.resize(rgb, (w1, h1), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        else:
            k = min(self.size / float(w0), self.size / float(h0))
            canvas = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        x = (canvas.astype(np.float32) / 255.0 - np.array(CLIP_MEAN, np.float32)) / np.array(CLIP_STD, np.float32)
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def _vision(self, img, texts):
        """(text_embeds [len(texts), 512], image_embeds [1, N, 768], pred_boxes [N, 4]) of a BGR image"""
        ids, mask = self.tokenizer.batch(texts)
        out = dict(zip([o.name for o in self.session.get_outputs()],
                       self.session.run(None, {"input_ids": ids, "attention_mask": mask, "pixel_values": self._pixels(img)})))
        ie = out["image_embeds"]
        feats = ie.reshape(1, -1, ie.shape[-1]).astype(self.np.float32)
        return out["text_embeds"].reshape(len(texts), -1).astype(self.np.float32), feats, out["pred_boxes"][0]

    def _head(self, feats, queries):
        """(class_embeds [N, 512], logits [N, Q]) of the patches against query embeddings [Q, 512]"""
        q = self.np.asarray(queries, dtype=self.np.float32).reshape(1, -1, 512)
        ce, lg = self.head.run(["class_embeds", "logits"], {"feats": feats, "query_embeds": q})
        return ce[0], lg[0]

    def _predict(self, img):
        """(scores [N, Q] probabilities, boxes [N, 4] cx, cy, w, h as fractions of what the model saw) of a BGR image"""
        np = self.np
        texts = self.prompts if self.text is None else self.prompts[:1]
        te, feats, boxes = self._vision(img, texts)
        if self.text is None:
            self.text = te
        _, logits = self._head(feats, self.text)
        return 1.0 / (1.0 + np.exp(-logits.astype(np.float64))), boxes

    def _boxes(self, boxes, w0, h0):
        """the predicted boxes as [x1, y1, x2, y2] fractions of the frame: the padding of OWLv2 undone; OWL-ViT stretched the frame"""
        np = self.np
        if self.pad:
            return unpad_boxes(boxes, w0, h0)
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        return np.clip(np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1), 0.0, 1.0)

    def _similar(self, img, exemplars, threshold):
        """image-guided search as the draft engine does it: each example box ([x, y, w, h] fractions) picks the class embedding of the predicted
        box that covers it best; every patch is scored against them (the best): [(score, [x1, y1, x2, y2])], best first, NMS 0.3"""
        np = self.np
        h0, w0 = img.shape[:2]
        _, feats, pb = self._vision(img, self.prompts[:1])
        ce, _ = self._head(feats, np.zeros((1, 512), np.float32))
        boxes = self._boxes(pb, w0, h0)
        q = []
        for (ex, ey, ew, eh) in exemplars:
            e = np.array([ex, ey, ex + ew, ey + eh], dtype=np.float64)
            ix = np.clip(np.minimum(boxes[:, 2], e[2]) - np.maximum(boxes[:, 0], e[0]), 0, None)
            iy = np.clip(np.minimum(boxes[:, 3], e[3]) - np.maximum(boxes[:, 1], e[1]), 0, None)
            inter = ix * iy
            union = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) + (e[2] - e[0]) * (e[3] - e[1]) - inter
            v = np.where(union > 0, inter / np.maximum(union, 1e-12), 0)
            if v.max() > 0:
                q.append(ce[int(v.argmax())])
        if not q:
            return []
        _, logits = self._head(feats, np.stack(q))
        scores = 1.0 / (1.0 + np.exp(-logits.max(1).astype(np.float64)))
        keep = np.nonzero(scores >= threshold)[0]
        if not len(keep):
            return []
        b, s = boxes[keep], scores[keep]
        return [(float(s[i]), b[i].tolist()) for i in nms(b, s, 0.3)][:SIMILAR_MAX]


try:
    import numpy  # noqa: F401
    import cv2  # noqa: F401
    import onnxruntime  # noqa: F401
    BACKENDS["onnx"] = OnnxBackend
    BACKENDS["ocr"] = OcrBackend
except ImportError as _e:
    log("no onnx backend: %s" % _e)

def open_vocab(options):
    """the openvocab backend of a load: ONNX Runtime for a model folder of the open-vocabulary pack, else torch (a Hugging Face id or folder)"""
    if openvocab_onnx_folder(options.get("path")):
        return OpenVocabOnnxBackend(options)
    if not _OPENVOCAB_TORCH:
        raise WorkerError("NO_BACKEND", "no open-vocabulary model: install the open-vocabulary pack (path = one of its model folders)")
    return OpenVocabBackend(options)


_OPENVOCAB_TORCH = False
try:
    # found, not imported: importing torch takes seconds and `hello` must answer at once; a broken install is NO_BACKEND at load
    import importlib.util
    _OPENVOCAB_TORCH = all(importlib.util.find_spec(_m) is not None for _m in ("numpy", "cv2", "torch", "transformers"))
    if _OPENVOCAB_TORCH or "onnx" in BACKENDS:
        BACKENDS["openvocab"] = open_vocab
    else:
        log("no openvocab backend: onnxruntime (with the open-vocabulary pack), or torch and transformers, are needed")
except (ImportError, ValueError) as _e:
    log("no openvocab backend: %s" % _e)


def _has(provider):
    try:
        import onnxruntime
        return provider in onnxruntime.get_available_providers()
    except ImportError:
        return False


# ---- built-in models: the signed model pack of this worker version, unpacked by the host into one folder (CAMOS_WORKER_MODELS) with a
# manifest.json {"pack": "<version>", "models": [{"id", "backend", "file" | "files": {option: file}, "options": {...}, "sha256": {...}}]}.
# A load whose path is "builtin:<id>" takes its files and default options from there (the options of the request win).
def models_dir():
    return os.environ.get("CAMOS_WORKER_MODELS") or ""


def model_pack():
    d = models_dir()
    if not d:
        return None
    try:
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        return m if isinstance(m, dict) and isinstance(m.get("models"), list) else None
    except (OSError, ValueError):
        return None


def resolve_builtin(path, options):
    """(path, options) of a builtin:<id> load: the file of the model in the pack and its default options; anything else is returned as is"""
    if not (isinstance(path, str) and path.startswith("builtin:")):
        return path, options
    mid = path[len("builtin:"):]
    pack = model_pack()
    if pack is None:
        raise WorkerError("NO_MODEL_PACK", "no model pack here: install the AI worker models (CAMOS_WORKER_MODELS=%s)" % (models_dir() or "unset"))
    entry = next((m for m in pack["models"] if isinstance(m, dict) and m.get("id") == mid), None)
    if entry is None:
        raise WorkerError("BAD_MODEL", "the model pack %s has no model %s" % (pack.get("pack", "?"), mid))
    d = models_dir()
    merged = dict(entry.get("options") or {})
    for k, f in (entry.get("files") or {}).items():
        merged[k] = os.path.join(d, f)
    merged.update(options)
    file = entry.get("file")
    out = os.path.join(d, file) if file else None
    if out is not None and not os.path.isfile(out):
        raise WorkerError("BAD_MODEL", "the model pack lacks %s" % file)
    return out, merged


class Worker(object):
    def __init__(self):
        self.models = {}
        self.frames = 0
        self.errors = 0
        self.total_ms = 0.0
        self.running = True

    # ---- operations: each takes the request and returns the fields of the answer
    def op_hello(self, req):
        pack = model_pack()
        return {"contract": CONTRACT, "worker": "python", "version": VERSION, "backends": sorted(BACKENDS), "pid": os.getpid(),
                "modelPack": pack.get("pack") if pack else None,
                "builtin": sorted(m.get("id") for m in pack["models"] if isinstance(m, dict) and m.get("id")) if pack else [],
                "frameTransports": ["b64", "path"],
                "devices": ["cpu"] + (["dml"] if "onnx" in BACKENDS and _has("DmlExecutionProvider") else [])
                + (["cuda"] if "onnx" in BACKENDS and _has("CUDAExecutionProvider") else [])}

    def op_load(self, req):
        name = req.get("model")
        if not isinstance(name, str) or not name:
            raise WorkerError("BAD_REQUEST", "load needs a model name")
        backend = req.get("backend", "null")
        cls = BACKENDS.get(backend)
        if cls is None:
            raise WorkerError("NO_BACKEND", "no backend %s here (have %s)" % (backend, ", ".join(sorted(BACKENDS))))
        options = req.get("options") or {}
        options = dict(options, device=req.get("device", "cpu"))
        if "path" in req:
            path, options = resolve_builtin(req["path"], options)
            if path is not None:
                options = dict(options, path=path)
        try:
            backend_obj = cls(options)
        except ImportError as e:   # the packages are there but do not import
            raise WorkerError("NO_BACKEND", "the %s backend cannot load its libraries: %s" % (backend, e))
        self.models[name] = backend_obj
        out = {"model": name, "backend": backend, "device": req.get("device", "cpu")}
        if hasattr(backend_obj, "opset"):   # what the host may want to know about the model it loaded
            out["opset"] = backend_obj.opset
        if hasattr(backend_obj, "decoder"):
            out["decoder"] = backend_obj.decoder
        return out

    def op_unload(self, req):
        self.models.pop(req.get("model"), None)
        return {"models": sorted(self.models)}

    def op_infer(self, req):
        m = self.models.get(req.get("model"))
        if m is None:
            raise WorkerError("NO_MODEL", "model %s is not loaded" % req.get("model"))
        frame = req.get("frame")
        if not (isinstance(frame, dict) and frame.get("format") in ("jpeg", "bgr24", "rgb24", "gray8")):
            raise WorkerError("BAD_FRAME", "a frame is {format: jpeg | bgr24 | rgb24 | gray8, width, height, path | b64}")
        data = frame_bytes(frame)
        t0 = time.time()
        fr = {"format": frame["format"], "width": frame.get("width"), "height": frame.get("height"), "data": data}
        extra = req.get("extra")
        if extra is not None:
            if not isinstance(extra, dict):
                raise WorkerError("BAD_REQUEST", "extra is a JSON object")
            if not hasattr(m, "_found_text"):
                raise WorkerError("BAD_REQUEST", "the %s backend takes no extra (tiles, exemplars)" % getattr(m, "name", "?"))
            found = m.infer(fr, extra)
        else:
            found = m.infer(fr)
        ms = (time.time() - t0) * 1000.0
        self.frames += 1
        self.total_ms += ms
        return {"model": req["model"], "ts": req.get("ts", 0), "ms": round(ms, 3), "detections": found}

    def op_ping(self, req):
        return {"uptimeMs": int((time.time() - STARTED) * 1000), "models": sorted(self.models)}

    def op_stats(self, req):
        return {"frames": self.frames, "errors": self.errors, "avgMs": round(self.total_ms / self.frames, 3) if self.frames else 0.0}

    def op_shutdown(self, req):
        self.running = False
        return {}

    def handle(self, req):
        rid = req.get("id") if isinstance(req, dict) else None
        try:
            if not isinstance(req, dict) or not isinstance(req.get("op"), str):
                raise WorkerError("BAD_REQUEST", "a request is a JSON object with an op")
            fn = getattr(self, "op_" + req["op"], None)
            if fn is None:
                raise WorkerError("BAD_OP", "unknown op %s" % req["op"])
            out = fn(req)
            out["id"] = rid
            out["ok"] = True
            return out
        except WorkerError as e:
            self.errors += 1
            return {"id": rid, "ok": False, "error": e.code, "message": e.message}
        except Exception as e:   # a bug or a bad model must not end the worker
            self.errors += 1
            log("internal error: %r" % (e,))
            return {"id": rid, "ok": False, "error": "INTERNAL", "message": str(e)}


def main():
    w = Worker()
    # the answers go out on the real stdout; whatever a library prints meanwhile (onnxruntime prints "EP Error ... Falling back to CPU"
    # on stdout) goes to stderr, so a stray line never reaches the host that reads JSON lines
    out = sys.stdout
    sys.stdout = sys.stderr
    try:
        _serve(w, out)
    finally:
        sys.stdout = out


def _serve(w, out):
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            ans = {"id": None, "ok": False, "error": "BAD_JSON", "message": "not JSON"}
        else:
            ans = w.handle(req)
        try:
            text = json.dumps(ans, separators=(",", ":"))
        except (TypeError, ValueError) as e:   # a backend gave something that is not JSON: say so, do not end the worker
            log("answer is not JSON: %r" % (e,))
            text = json.dumps({"id": ans.get("id") if isinstance(ans, dict) else None, "ok": False, "error": "INTERNAL",
                               "message": "the answer is not JSON: %s" % e}, separators=(",", ":"))
        out.write(text + "\n")
        out.flush()
        if not w.running:
            break
    log("bye")


if __name__ == "__main__":
    main()
