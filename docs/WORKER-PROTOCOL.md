# Inference worker protocol (contract 1)

An inference worker is a separate process that loads models and answers frames. CamOS (on AMS) and StreamOS talk to it the same way, whatever
language it is written in (Python today, see `CamOS/docs/ai-platform-plan.md` section 17 and 18). There is **one worker per (model,
device)**, shared by every camera that uses that model; the host decides what to do when frames arrive faster than the worker answers
(see Backpressure).

Why a process and not a library: see the benchmarks of the plan (sections 15, 16, 19): Java is 3.3-3.7x slower than C++ on CPU and 21x slower
on a T4 with CUDA, and Maven Central has ONNX Runtime for Java only for CPU and CUDA.

## Transport

- The host starts the worker (`python camos_worker.py`, or the prebuilt binary) and talks on its **stdin / stdout**, UTF-8, **one JSON object per
  line**. stderr is the worker's log; the host keeps it.
- Every request has a numeric `id`; the answer repeats it. Answers may come in any order when a worker works on several requests at once;
  version 1 workers answer in order.
- An answer is `{"id", "ok": true, ...fields}` or `{"id", "ok": false, "error": CODE, "message"}`. A line that is not JSON gets
  `{"id": null, "ok": false, "error": "BAD_JSON"}`. A worker never ends because of one bad request.
- Frames go **by path or inline**: `{"format", "width", "height", "path"}` (a file the host wrote, on a RAM disk where there is one; the host
  owns it and may reuse it after the answer) or `{..., "b64"}`. A host that reuses one file for every frame adds `"bytes"`: the frame is the
  first `bytes` bytes of it (a worker answers `BAD_FRAME` when the file is shorter). Which of the two the host uses is chosen by `hello`, see
  Frame transports.

## Frame transports

A 1280x720 `bgr24` frame is 2.7 MB. Inline it is base64 (3.6 MB) inside a JSON line: the host encodes and writes it, the worker reads the
line, parses the JSON and decodes it, about 25 ms of every frame with no model involved. By file it is a copy in memory on each side.

- The worker lists what it reads in `hello`: `frameTransports`, `["b64", "path"]` for the Python worker. A worker whose `hello` has no
  `frameTransports` is taken to read inline frames only.
- The host (`WorkerClient`) sends frames given as bytes **by file** when the worker lists `path`, in `/dev/shm` where there is one (else the
  temporary directory, or `-Dcamos.worker.frameDir`), one file per frame in flight, reused for the next frame and deleted at `close`. A frame
  that got no answer (timeout, a worker that ended) leaves its file to be deleted, not reused: the worker may still read it.
- `-Dcamos.worker.frames=b64` forces inline, `path` forces files, `auto` (default) chooses as above; `-Dcamos.worker.inline=true` (a worker in WSL
  or a container, which cannot read the host's paths) gives inline frames.
- A frame the host already has in a file (`infer(..., Path)`) goes by that file whatever `hello` says.

Measured with the Java client against the Python worker (1280x720 BGR frames, ONNX Runtime on the CPU with 2 threads, 60 frames, median per
`infer` call; an Intel i5-7200U with 4 threads, so the absolute times are those of a slow host):

| | inline (b64) | by file | JPEG inline |
|---|---|---|---|
| no model (`null` backend: the transport alone) | 47.0 ms | **2.8 ms** | 38.2 ms |
| YOLO11n at 256 | 61.8 ms | **23.0 ms** | 66.0 ms |
| YOLO11n at 640 | 159.8 ms | **117.1 ms** | 163.7 ms |

By file the cost of carrying a frame is 2.8 ms instead of 47 ms (the model takes the rest). JPEG saves the bytes on the pipe but pays an
encode in Java and a decode in the worker, and the line is still JSON: no gain. The frames of this test are synthetic (the transport does not
depend on the content). On a T4 with CUDA the earlier bench measured 57 ms per frame through the protocol against 10.8 ms in the process, a
gap this transport is meant to close; it was not measured again on the GPU.
- JPEG inline is the other way to make a frame small (134 KB at quality 90) but costs an encode and a decode of about 10 ms and loses detail;
  it stays for sources that are JPEG already.

## Operations

| op | request fields | answer fields |
|---|---|---|
| `hello` | | `contract` (1), `worker` (`python`), `version`, `backends` (names `load` accepts), `devices`, `pid`, `frameTransports` (`b64`, `path`; absent in older workers: inline only), `modelPack` (version of the installed model pack or null), `builtin` (ids of its models) |
| `load` | `model` (a name the host picks), `backend`, `device` (`cpu`, `cuda:0`, `openvino:GPU`...), `path` (the model file, or `builtin:<id>` for a model of the model pack), `options` (backend specific: input size, thresholds, classes...) | `model`, `backend`, `device` |
| `unload` | `model` | `models` (still loaded) |
| `infer` | `model`, `ts` (unix ms of the frame, echoed), `frame` | `model`, `ts`, `ms` (time in the model), `detections` |
| `ping` | | `uptimeMs`, `models` |
| `stats` | | `frames`, `errors`, `avgMs` |
| `shutdown` | | (the worker ends after answering) |

A **detection** is `{"label", "classId", "confidence", "box": [x, y, w, h]}`, the box as fractions of the frame (0 to 1), the same as
`com.agrhub.media.spi.Detection`.

`frame.format` is one of `jpeg`, `bgr24`, `rgb24`, `gray8`.

## Errors

`BAD_JSON`, `BAD_REQUEST`, `BAD_OP`, `NO_BACKEND` (the backend is not in this build), `NO_DEVICE` (the device is not in this build, or the runtime
would have fallen back to the CPU instead of taking the model), `BAD_MODEL` (the model file or options are not usable: wrong opset, missing
file, a `builtin:<id>` the pack does not have...), `NO_MODEL_PACK` (a `builtin:` load without an installed model pack), `NO_MODEL` (infer before load), `BAD_FRAME`, `INTERNAL`.

## Supervision (host side)

The host checks `hello` and refuses a worker whose `contract` it does not know. It pings; a worker that does not answer within the timeout, or
whose process ends, is restarted a limited number of times and its models are loaded again from the host's own list. A host with no valid
worker falls back to the Java engine on CPU and tells the console.

## Backpressure and dropped frames

Version 1 is synchronous: the host sends one `infer` per model at a time and counts a frame it did not send because the previous answer had not
come as **dropped** (newest frame wins). The worker reports what it has seen in `stats`.

## Backends

`null` (in every worker): answers `options.fixed` for every frame, after `options.delayMs`. It is for the contract tests and for checking a host
without any model. `onnx` (Python worker, needs numpy, onnxruntime and opencv; absent from `backends` otherwise): ONNX Runtime on `cpu`, `dml` (DirectML) or
`cuda[:N]`. `load` reads the model's opset from the file and refuses one newer than the device takes (`options.maxOpset`, default 17 for DirectML,
21 for the others) with the way out in the message (export again with that opset); it refuses a runtime that fell back to the CPU. Options:
`input` (size when the model's is dynamic), `conf` (0.25), `iou` (0.45), `threads` (CPU, 2), `classes` (names, default COCO), `decoder`
(`yolo`: Ultralytics YOLOv8/11 output with a letterboxed input, or YOLOv5 `[N, 5 + classes]`, told apart by the shape; `rtdetr`: logits and boxes
outputs; `attr`: a classification with one score per class, the first `split` (10) classes one attribute and the rest another: the detection's
`label` is the best of the first (`other` when its score is not above `conf`) and `attributes.type` the best of the rest, as the vehicle attribute
model of CamOS is read; `pose`: YOLOv8-pose `[56, N]`, one `person` per detection with `attributes.keypoints`, 17 `[x, y, score]` (x and y
fractions of the frame) in the COCO order nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles (left before right); by default
chosen by the number of outputs), `pad` (the grey of the letterbox, default 114; the CamOS models use 0). The
input need not be square (the width and height come from the model). A detection may carry `attributes`, an object of strings and numbers
(the keypoints of `pose` are a list).

`ocr` (Python worker): PaddleOCR PP-OCRv4 without Paddle: `load` takes `options.det`, `options.rec` (the two ONNX models) and `options.keys` (the
character list, one per line) and answers a frame with one detection per line of text: `label` "text", the box that holds it, and
`attributes.text`, `attributes.points` (`x,y;x,y;x,y;x,y` in pixels, clockwise from the top left), `attributes.boxScore`; `conf` (0.5) drops the
lines the recognition is less sure of. Lines are ordered by rows, then left to right, and cut at a wide gap, as PaddleOCR does.
Verified against the benchmark detections of CamOS/docs/bench for YOLO11n 640 and RT-DETR-R18 (same objects, IoU above 0.9), and on the Intel
iGPU through DirectML.

`openvocab` (Python worker; in `backends` when ONNX Runtime, numpy and opencv are there, or torch and transformers): open-vocabulary detection with
OWL-ViT or OWLv2 (Apache-2.0), where the text prompts are the classes. **With the open-vocabulary pack** (RELEASING.md, `openvocabPack`) `path` is one
of its model folders (`config.json`, the CLIP tokenizer files, `onnx/model.onnx` and `onnx/class_head.onnx`): the model runs on ONNX Runtime, no
torch, as the CamOS browser runs the same files (same tokenizer, same class head, so the same boxes); `options.dtype` picks `fp32` (default),
`fp16` or `q8` (int8, faster to download, scores about a third lower on the CPU and is not faster there), `load` answers `decoder` `owlvit` or
`owlv2`, and a path that is not a pack folder without torch is `NO_BACKEND` ("install the open-vocabulary pack"). OWL-ViT stretches the frame to
768x768 (about 5 s per frame on 4 CPU cores in a VM); OWLv2 pads it to a 960x960 square. Without the pack (torch and transformers installed): `load` takes `device` `cpu` or `cuda[:N]`, an optional
`path` (a local Hugging Face model directory; without it `options.model`, itself a hub id or a local directory, default the id above, fetched into the
Hugging Face cache) and `options`: `queries` (the prompts, used verbatim; required), `classOf` (one project class index per query, default
0..n-1; **-1 marks a negative query**: it is run like the others and answered with `classId` -1 and `label` = the query text, one group per negative
query, so the host can drop positives that overlap a stronger negative), `classes` (class names: the `label` of a detection is `classes[classId]`,
default the query text), `conf` (0.2), `iou` (per-class NMS, 0.5), `threads` (torch threads, 4), `maxDetections` (100), `template` (wraps every
query, e.g. `a photo of {}`; unused by default). Queries of one class are merged: the best score per box, then NMS inside the class; the answer is
sorted by confidence. Boxes are fractions of the original frame (OWLv2 pads the frame to a square at the right and bottom; the worker maps the boxes
back with the padded side and clips them to the frame). The model is ready when `load` answers (it takes several seconds, longer on the first
download); `BAD_MODEL` says why when it cannot be loaded (for example offline), `NO_BACKEND` when torch or transformers are missing. The cost is
fixed by the model's 960x960 input, not by the frame: about 4.5 to 5 s per frame on 4 CPU cores.

`infer` of an `openvocab` model takes an optional `extra` object (any other backend answers `BAD_REQUEST`): `{"tiles": n}` (1 to 4) cuts the frame into
n x n tiles that overlap by 20% and runs the text queries on each tile and on the whole frame, then per-class NMS over all of them (the
SAHI-like mode for small far-away objects; it costs 1 + n*n model runs); `{"exemplars": [[x, y, w, h], ...], "threshold": 0.3, "classId": 0,
"label": "name"}` is the image-guided search: the example boxes (fractions of the frame) are cut out and used as the query images of OWLv2's
`image_guided_detection`, every box of the frame is scored against the best example, and the boxes at or above `threshold` come back (NMS, best
first) with the given `classId` and `label`; the text queries are not used then.

OpenVINO, TensorRT and the DirectML flavours are added with the same `load` and `infer` fields and are covered by the same contract tests plus their own accuracy tests against the CPU result. (A C++ worker spoke this protocol too, with the `null` and `onnx` backends: it was no faster than the Python one and was removed; the protocol does not depend on the language.)

## Built-in models (model pack)

The common models (COCO, vessel, vehicle attributes, licence plate, pose, PP-OCRv4) are not in the worker package and not in this repository:
they ship as a **model pack**, `model-pack-<pack>.tar.gz`, built by `ci/make_model_pack.py` from `ci/model-pack.json`. The host unpacks it
into one folder and starts the worker with `CAMOS_WORKER_MODELS=<folder>`. The folder holds `manifest.json`:

```json
{"schema": 1, "pack": "2026.12.1", "models": [
  {"id": "coco", "backend": "onnx", "file": "coco.onnx", "options": {}, "sha256": {"coco.onnx": "<hex>"}},
  {"id": "ocr", "backend": "ocr", "files": {"det": "ocr/det.onnx", "rec": "ocr/rec.onnx", "keys": "ocr/keys.txt"}, "sha256": {...}}]}
```

`load` with `path: "builtin:coco"` loads `<folder>/coco.onnx`; a model of several files (`files`) gets them as options. The `options` of the
manifest are defaults, the options of the request win. The class names of a model travel in its `options.classes`, so a model retrained with
more or fewer classes is a new pack, not a host change: the host reads the names from the manifest.

## Contract tests

`com.agrhub.engine.worker.WorkerContractTest` runs the host client against `python/camos_worker.py`. A new worker must pass the
same tests: point the test at its command with `-Dcamos.worker.command=...` (and `-Dcamos.worker.inline=true` when the worker cannot read this
machine's paths, e.g. a worker in WSL or a container).
