# The trainer: `python/camos_trainer.py`

A stand-alone script (a separate process from the worker) that trains an RT-DETR detector on a YOLO-format dataset exported by CamOS and
writes `model.onnx` and `model.json`, the two files the `onnx` backend of the worker loads (`decoder: "rtdetr"`). Apache-2.0 parts only:
Hugging Face `transformers` (`RTDetrForObjectDetection`, base `PekingU/rtdetr_r18vd`), PyTorch, ONNX Runtime, OpenCV; no Ultralytics. It is the
same recipe as the Colab notebook of CamOS (`train_rtdetr.ipynb`) with a CPU-friendly default and the events a host can follow.

Needs: `torch`, `transformers`, `onnx`, `onnxruntime`, `opencv-python`, `numpy`, `pyyaml`, `scipy`, `pillow` (transformers loads the box helpers of RT-DETR only with it). The base model is downloaded from the Hugging Face
hub on the first run (into the Hugging Face cache).

## The trainer pack

A host need not have Python: `python/freeze_trainer.sh` (run by `ci/build_trainer.sh` in manylinux_2_28) freezes the trainer with PyTorch for the CPU
into a folder, `camos_trainer/camos_trainer` plus `camos_trainer/_internal/`, and puts the base model in `camos_trainer/base/rtdetr_r18vd/`. The
executable uses that copy whenever `--base` is not given or is `PekingU/rtdetr_r18vd`, and sets the Hugging Face hub offline, so training needs no
network. `CAMOS_TRAINER_BASE` points to another copy. It is released as the extra package `trainer` of the worker (RELEASING.md, `extras`);
CamOS installs it from Settings > AI worker or from the Train card of a custom model, into `<workerRoot>/extras/trainer/<platform>/<flavour>/`.
CI trains a synthetic dataset for one epoch with the frozen executable and the hub unreachable, on the build machine and on five distributions.

## Dataset

```
D/data.yaml                 names: [a, b]  or  names: {0: a, 1: b}
D/images/{train,val,test}/*.jpg
D/labels/{train,val,test}/*.txt     one row per box: class cx cy w h (fractions of the picture)
```
`train` is required, `val` and `test` are optional. Without `val` the training pictures stand in for it (a warning on stderr, the numbers are then
optimistic). Pictures are stretched to `size` x `size`, as CamOS does when it runs the model.

## Commands

```
camos_trainer.py train    --dataset D --out O [--epochs 12] [--batch 4] [--size 480] [--base PekingU/rtdetr_r18vd] [--threads 4] [--device cpu|cuda]
                          [--lr 2e-4] [--freeze-epochs N]
camos_trainer.py estimate --dataset D [--epochs E] [--batch B] [--size S] [--threads T]
camos_trainer.py eval     --model M.onnx --model-json M/model.json --dataset D --split val|test|train --out O [--conf 0.05]
```
`--size` is rounded to a multiple of 32. `--lr` is the learning rate of the detection head (the backbone gets a tenth); `--freeze-epochs` is the
number of first epochs with the backbone frozen (default a quarter of the epochs, at most 3). Light augmentation: horizontal flip and
brightness. The best epoch by validation mAP@[.5:.95] (ties, e.g. all zero: lowest validation loss) is the one exported.

`estimate` times one warm-up and two real training steps (forward, backward, optimiser) and one validation forward, then prints one line and
exits 0: `{"event":"estimate","secPerStep":..,"steps":..,"totalSec":..,"trainImages":..,"valImages":..}` (`steps` = epochs x ceil(train / batch),
`totalSec` includes the per-epoch validation).

## Events of `train` (stdout, one JSON object per line; logs go to stderr)

| event | fields |
|---|---|
| `start` | `classes`, `trainImages`, `valImages`, `epochs`, `batch`, `size`, `device`, `base` |
| `estimate` | `secPerStep` (unfrozen backbone, so it is the pessimistic figure), `totalSec`; sent once, before the first epoch |
| `epoch` | `epoch`, `epochs`, `loss` (train), `valLoss`, `map` (mAP@[.5:.95] on val), `map50`, `elapsedSec`, `etaSec`, `best` (true when this epoch is the best so far) |
| `done` | `onnx`, `modelJson`, `map`, `map50` (of the exported ONNX model on val), `elapsedSec` |
| `cancelled` | `epoch` (the last finished one) |
| `error` | `message` (the traceback is on stderr) |

Exit code 0 on `done`, 1 on `error`, 3 on `cancelled`. Cancel with SIGTERM or SIGINT: the trainer stops after the current step, writes
`cancelled`, removes any partial `model.onnx`, and exits 3.

## Files in `O`

- `progress.json`: `{"last": <the last event>, "history": [<every epoch event>]}`, rewritten atomically after every event, so a host that lost the
  pipe can still read it.
- `model.onnx` (input `pixel_values` [1,3,S,S], outputs `logits`, `pred_boxes`, opset 17) and `model.json`:
  `{"classes", "decoder": "rtdetr", "input": S, "conf": 0.25, "base", "epochs", "map", "map50", "trainedAt"}`.
- `metrics.json`: the final evaluation of the exported ONNX model on `val` (on `train` when there is no `val`), and `metrics.test.json` of the same
  shape on `test` when that split is not empty. Shape (the `eval` command writes the same file and prints it as an `{"event":"metrics",...}` line):
  `{"split","images","conf":0.25,"iou":0.5,"map","map50","perClass":[{"name","gt","tp","fp","fn","precision","recall","ap50"}],"misses":[{"image","split","classId","label","kind","box":[x,y,w,h],"bestScore","bestIoU"}],"falsePositives":[{"image","label","score","box"}]}`.
  Precision, recall and the counts are at `conf` 0.25 and IoU 0.5 (greedy match by score, per class); mAP uses every prediction above 0.05.
  A miss is a ground-truth box no prediction matched: `low_confidence` (a prediction of its class overlaps it at IoU 0.5 but is under `conf`),
  `wrong_class` (a prediction of another class overlaps it), `missed` (nothing overlaps it). Sorted worst first (`missed`, `wrong_class`,
  `low_confidence`), at most 200.

The ONNX decode used by `eval` is the worker's `rtdetr` decoder: sigmoid on the logits, best class per query, boxes `cx, cy, w, h` as fractions,
no NMS, input stretched to S x S.

## CPU timings

Measured on 4 cores (shared with other jobs, so expect some noise), `--size 480 --batch 4`, 58 training pictures (15 steps an epoch):

- a training step with the backbone unfrozen: about 1.8 s (the `estimate` figure; the epochs with the frozen backbone were not faster in a way worth reporting, about 24 s against 28 s);
- an epoch with validation (14 pictures): about 24 to 30 s, up to 55 s when the machine was busy; 15 epochs took 10 minutes;
- size 160, batch 4 (the unit test): about 0.5 s a step.

A step costs roughly with `batch x size^2`. Plan on `epochs x ceil(train / batch) x secPerStep` seconds plus the validation, or ask `estimate`.

What it learns: on a 72-picture dataset auto-labelled from two video clips (3 classes, validation = the last 14 frames of the clips), 15 epochs reached
val mAP@[.5:.95] 0.99 (mAP@.5 1.0) of the exported model, above 0.97 from the fifth epoch; the first epoch is near 0.09, 0.70 after 2. That dataset is easy (one scene per class,
neighbouring frames, labels made by a model), so read it as "the pipeline learns and exports correctly", not as the accuracy to expect on a hard
scene. A synthetic set (coloured rectangles on noise, 24 pictures, 2 epochs at 160) reaches mAP@.5 of about 0.4.
