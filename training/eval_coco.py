#!/usr/bin/env python3
"""
eval_coco.py -- accuracy (COCO AP) of the FPGA network on a set of images, optionally next to the float PyTorch
model on the SAME images with the SAME post-processing, plus the latency summary measured on the board.

    # 1. on the board
    sudo ./yolo_batch weights_q.bin list.txt run                  # writes run.dets.bin, run.timings.csv, run.stages.csv
    # 2. copy those three files to the PC, then
    python eval_coco.py --ann instances_val2017.json --list list.txt --dets run.dets.bin \\
                        --timings run.timings.csv --stages run.stages.csv
    # optional float reference (needs torch, the yolov3_pytorch package, the checkpoint and the images on this PC):
    python eval_coco.py ... --float-model yolov3_tiny_coco_01.h5 --images-dir val2017

FLOAT-ONLY MODE (no FPGA data): leave out --dets. The float PyTorch model is then scored and timed on its own, on
whatever machine runs the script -- for instance on the board's ARM cores, to measure the software-only baseline:
    python eval_coco.py --ann instances_val2017.json --list list500.txt \\
        --float-model yolov3_tiny_coco_01.h5 --images-dir val500 --label "board ARM"

Needs: numpy and pycocotools (pip install pycocotools).

POST-PROCESSING (identical for the FPGA and the float model, so the comparison isolates the cost of fixed-point):
    candidate score = objectness * class_confidence      (the repo decodes ONE class per box: its most likely one)
    keep score >= --min-score, per-class NMS at --nms IoU (or --nms-mode agnostic), best --max-det per image.
The image id of each list entry is its file name (COCO val2017 files are named by id, e.g. 000000397133.jpg).
The model's 80 outputs are mapped to COCO category ids by sorting the annotation file's 80 categories by id
(darknet's class order); the names are cross-checked and any unexpected difference is reported.
"""
import argparse
import csv
import io
import os
import platform
import struct
import subprocess
import sys
import time
from contextlib import redirect_stdout

import numpy as np

REPO_NAMES = ['person', 'bicycle', 'car', 'motorbike', 'aeroplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
              'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
              'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
              'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
              'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
              'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'sofa',
              'pottedplant', 'bed', 'diningtable', 'toilet', 'tvmonitor', 'laptop', 'mouse', 'remote', 'keyboard',
              'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
              'teddy bear', 'hair drier', 'toothbrush']
KNOWN_SYNONYMS = {'aeroplane': 'airplane', 'motorbike': 'motorcycle', 'sofa': 'couch', 'pottedplant': 'potted plant',
                  'diningtable': 'dining table', 'tvmonitor': 'tv'}


# ------------------------------------------------------------------------------------------------ inputs
def read_dets(path):
    """dets.bin written by yolo_batch -> {image_index: float32 array [n, 7] (cx, cy, w, h, obj, cls_conf, cls)}."""
    b = open(path, "rb").read()
    assert b[:4] == b"YTDT", f"{path}: not a dets file"
    version, n = struct.unpack("<II", b[4:12]); o = 12; out = {}
    for _ in range(n):
        idx, nb = struct.unpack("<II", b[o:o + 8]); o += 8
        out[idx] = np.frombuffer(b[o:o + 28 * nb], dtype="<f4").reshape(nb, 7); o += 28 * nb
    return out


def read_list(path):
    return [l.strip() for l in open(path) if l.strip()]


def image_id_of(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return int(stem) if stem.isdigit() else None


def class_map(coco):
    """Model class index (0..79) -> COCO category id, with a name cross-check."""
    cats = coco.loadCats(sorted(coco.getCatIds()))
    if len(cats) != 80:
        sys.exit(f"the annotation file has {len(cats)} categories; this model has 80 (COCO). Wrong dataset?")
    odd = [(i, r, c['name']) for i, (r, c) in enumerate(zip(REPO_NAMES, cats)) if KNOWN_SYNONYMS.get(r, r) != c['name']]
    return [c['id'] for c in cats], odd


# ------------------------------------------------------------------------------------------------ post-processing
def nms_indices(xyxy, scores, thr):
    """Greedy NMS; returns kept indices, best first."""
    order = np.argsort(-scores, kind="stable"); keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        iw = np.clip(np.minimum(xyxy[i, 2], xyxy[rest, 2]) - np.maximum(xyxy[i, 0], xyxy[rest, 0]), 0, None)
        ih = np.clip(np.minimum(xyxy[i, 3], xyxy[rest, 3]) - np.maximum(xyxy[i, 1], xyxy[rest, 1]), 0, None)
        inter = iw * ih
        a_i = (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
        a_r = (xyxy[rest, 2] - xyxy[rest, 0]) * (xyxy[rest, 3] - xyxy[rest, 1])
        iou = inter / np.maximum(a_i + a_r - inter, 1e-12)
        order = rest[iou <= thr]
    return np.array(keep, dtype=np.int64)


def postprocess(cands, W, H, image_id, cat_ids, min_score, nms_thr, mode, max_det):
    """candidate array [n,7] (normalized boxes) -> list of COCO result dicts for one image."""
    if len(cands) == 0:
        return []
    c = np.asarray(cands, dtype=np.float64)
    score = c[:, 4] * c[:, 5]
    m = score >= min_score
    c, score = c[m], score[m]
    if len(c) == 0:
        return []
    xyxy = np.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2, c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], 1)
    cls = c[:, 6].astype(int)
    keep = []
    if mode == "agnostic":
        keep = list(nms_indices(xyxy, score, nms_thr))
    else:
        for k in np.unique(cls):
            idx = np.nonzero(cls == k)[0]
            keep += list(idx[nms_indices(xyxy[idx], score[idx], nms_thr)])
    keep = sorted(keep, key=lambda i: -score[i])[:max_det]
    out = []
    for i in keep:
        x1 = float(np.clip(xyxy[i, 0] * W, 0, W)); y1 = float(np.clip(xyxy[i, 1] * H, 0, H))
        x2 = float(np.clip(xyxy[i, 2] * W, 0, W)); y2 = float(np.clip(xyxy[i, 3] * H, 0, H))
        out.append({"image_id": int(image_id), "category_id": int(cat_ids[cls[i]]),
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score[i])})
    return out


# ------------------------------------------------------------------------------------------------ scoring
NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


def coco_stats(coco_gt, results, img_ids, label, verbose):
    from pycocotools.cocoeval import COCOeval
    if not results:
        print(f"[{label}] no detections at all -> all metrics are 0")
        return [0.0] * 12
    dt = coco_gt.loadRes(results)
    E = COCOeval(coco_gt, dt, "bbox")
    E.params.imgIds = img_ids
    buf = io.StringIO()
    with redirect_stdout(buf):
        E.evaluate(); E.accumulate(); E.summarize()
    if verbose:
        print(f"\n--- COCOeval details: {label} ---\n" + buf.getvalue())
    return [float(s) for s in E.stats]


def latency_report(timings_path, stages_path):
    rows = list(csv.DictReader(open(timings_path)))
    rows = [r for r in rows if float(r["total_ms"]) > 0]
    if len(rows) < 2:
        print("(not enough timing rows)"); return None
    warm, rest = rows[0], rows[1:]
    print(f"\nLATENCY on the board ({len(rest)} images, the first image is excluded as warm-up: {float(warm['total_ms']):.0f} ms)")
    print(f"  {'':34s} {'mean':>9s} {'median':>9s} {'p95':>9s} {'min':>9s} {'max':>9s}   (ms)")
    def line(name, vals):
        v = np.array(vals); print(f"  {name:34s} {v.mean():9.2f} {np.median(v):9.2f} {np.percentile(v, 95):9.2f} {v.min():9.2f} {v.max():9.2f}")
    col = lambda k: [float(r[k]) for r in rest]
    line("load + decode image (ARM)", col("load_ms")); line("resize + quantize (ARM)", col("prep_ms"))
    line("copy input to buffer (ARM)", col("copy_ms")); line("network forward pass", col("forward_ms"))
    line("decode heads (ARM)", col("decode_ms"))
    line("INFERENCE (copy + forward)", [float(r["copy_ms"]) + float(r["forward_ms"]) for r in rest])
    line("END TO END", col("total_ms"))
    inf = np.mean([float(r["copy_ms"]) + float(r["forward_ms"]) for r in rest]); e2e = np.mean(col("total_ms"))
    print(f"  -> {1000 / inf:.2f} frames/s for inference alone, {1000 / e2e:.2f} frames/s end to end (mean latency)")
    if stages_path and os.path.exists(stages_path):
        print(f"\n  mean time per network stage ({stages_path}):")
        for r in csv.DictReader(open(stages_path)):
            print(f"    {r['stage']:14s} {float(r['mean_ms']):9.2f} ms  {float(r['share_percent']):5.1f}%")
    return {k: float(np.mean(col(k))) for k in ("load_ms", "prep_ms", "copy_ms", "forward_ms", "decode_ms", "total_ms")}


def pc_latency_report(times, info, board, label="PC"):
    """times: per image (load, prep, forward, decode) in seconds for the float model on this PC."""
    if len(times) < 2:
        print("(not enough images for PC latency)"); return
    a = np.array(times[1:]) * 1e3                                   # first image excluded as warm-up
    cols = [("load + decode image", a[:, 0]), ("resize + normalize", a[:, 1]), ("network forward pass (float)", a[:, 2]),
            ("decode heads (numpy)", a[:, 3]), ("END TO END", a.sum(axis=1))]
    print(f"\nLATENCY of the float PyTorch model on {label} ({len(a)} images, first image excluded as warm-up)")
    print(f"  device: {info}")
    print(f"  {'':34s} {'mean':>9s} {'median':>9s} {'p95':>9s} {'min':>9s} {'max':>9s}   (ms)")
    for name, v in cols:
        print(f"  {name:34s} {v.mean():9.2f} {np.median(v):9.2f} {np.percentile(v, 95):9.2f} {v.min():9.2f} {v.max():9.2f}")
    if board:
        pc = {n: v.mean() for n, v in cols}
        rows = [("load + decode image", board["load_ms"], pc["load + decode image"]),
                ("resize + quantize / normalize", board["prep_ms"], pc["resize + normalize"]),
                ("network forward pass", board["forward_ms"], pc["network forward pass (float)"]),
                ("decode heads", board["decode_ms"], pc["decode heads (numpy)"]),
                ("END TO END", board["total_ms"], pc["END TO END"])]
        print(f"\nBOARD (FPGA) vs {label}, mean milliseconds per image")
        print(f"  {'':34s} {'board (FPGA)':>13s} {label + ' (float CPU)':>22s}")
        for n, b, p in rows:
            print(f"  {n:34s} {b:13.2f} {p:22.2f}")
        print(f"  (the board's end to end also includes {board['copy_ms']:.0f} ms copying the input into the DMA buffer)")
        r = board["forward_ms"] / pc["network forward pass (float)"]
        print(f"  forward pass: the FPGA board takes {r:.1f}x the time of {label}" if r >= 1 else
              f"  forward pass: the FPGA board takes {1 / r:.1f}x LESS time than {label}")
        print("  Note: the float-model figure depends on its CPU and thread count; the two runs also used different decode code (C vs numpy).")


# ------------------------------------------------------------------------------------------------ decode (same as detect.py)
# anchors (pixels at the 416 input) and strides of the two heads, as in yolov3_tiny.py
HEADS = [([(81., 82.), (135., 169.), (344., 319.)], 32.0),     # head0: 13x13
         ([(10., 14.), (23., 27.), (37., 58.)], 16.0)]         # head1: 26x26


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode_head(out, anchors, stride, conf, num_classes=80):
    """Port of YoloLayer.get_region_boxes for one head and one image. Returns boxes
    [cx/W, cy/H, w/W, h/H, objectness, class_confidence, class_id] in anchor-major, row-major order."""
    nA = len(anchors)
    _, H, W = out.shape
    assert out.shape[0] == nA * (5 + num_classes), f"head has {out.shape[0]} channels"
    a = (np.array(anchors, dtype=np.float64) / stride).astype(np.float32)
    o = out.astype(np.float32).reshape(nA, 5 + num_classes, H, W)
    gx = np.arange(W, dtype=np.float32)[None, None, :]
    gy = np.arange(H, dtype=np.float32)[None, :, None]
    xs = _sigmoid(o[:, 0]) + gx
    ys = _sigmoid(o[:, 1]) + gy
    ws = np.exp(o[:, 2]) * a[:, 0, None, None]
    hs = np.exp(o[:, 3]) * a[:, 1, None, None]
    det = _sigmoid(o[:, 4])
    z = o[:, 5:] - o[:, 5:].max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    cmax, cid = p.max(axis=1), p.argmax(axis=1)
    boxes = []
    for ai, y, x in np.argwhere(det > conf):
        boxes.append([float(xs[ai, y, x] / W), float(ys[ai, y, x] / H), float(ws[ai, y, x] / W), float(hs[ai, y, x] / H),
                      float(det[ai, y, x]), float(cmax[ai, y, x]), float(cid[ai, y, x])])
    return boxes


def decode_heads(heads, conf):
    boxes = []
    for out, (anchors, stride) in zip(heads, HEADS):
        boxes += decode_head(out, anchors, stride, conf)
    return boxes


# ------------------------------------------------------------------------------------------------ float reference
def cpu_description(cpuinfo="/proc/cpuinfo", cpufreq="/sys/devices/system/cpu/cpu0/cpufreq"):
    """CPU model, plus the frequency governor and maximum frequency when readable (they matter for latency on boards)."""
    name = None
    try:
        name = next(l.split(":", 1)[1].strip() for l in open(cpuinfo) if l.lower().startswith("model name"))
    except (OSError, StopIteration):
        pass
    if not name:                                   # aarch64's /proc/cpuinfo has no 'model name'; lscpu knows it
        try:
            out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5).stdout
            name = next(l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Model name"))
        except (OSError, StopIteration, subprocess.SubprocessError):
            pass
    name = name or platform.processor() or platform.machine()

    def rd(p):
        try:
            return open(p).read().strip()
        except OSError:
            return None
    extras = []
    gov, fmax = rd(os.path.join(cpufreq, "scaling_governor")), rd(os.path.join(cpufreq, "cpuinfo_max_freq"))
    if gov: extras.append(f"governor {gov}")
    if fmax and fmax.isdigit(): extras.append(f"max {int(fmax) / 1000:.0f} MHz")
    return name + (f" ({', '.join(extras)})" if extras else "")


def locate_package(repo_dir=None):
    """Finds the folder that CONTAINS the 'yolov3_pytorch' package folder (the one holding yolov3_tiny.py).
    Looks at --repo-dir, the current folder, this script's folder, and their parents / 'yolov3_pytorch' children,
    so it works wherever the script is run from."""
    here, cwd = os.path.dirname(os.path.abspath(__file__)), os.getcwd()
    cands = [repo_dir] if repo_dir else []
    for base in (cwd, here):
        cands += [base, os.path.join(base, "yolov3_pytorch"), os.path.dirname(base)]
    seen = set()
    for c in cands:
        c = os.path.abspath(c)
        if c in seen:
            continue
        seen.add(c)
        if os.path.isfile(os.path.join(c, "yolov3_pytorch", "yolov3_tiny.py")):
            return c
    return None


def python_compat_shims():
    """The repo's code predates Python 3.10 and imports Iterable (and friends) from 'collections', where they no longer
    live. Restoring the names lets the unmodified repo import on newer Pythons, such as the board's 3.12."""
    import collections
    import collections.abc
    for name in ("Iterable", "Iterator", "Mapping", "MutableMapping", "Sequence", "MutableSequence", "Set", "MutableSet", "Callable"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))


def load_model_class(repo_dir=None):
    python_compat_shims()
    root = locate_package(repo_dir)
    if root is None:
        sys.exit("Could not find the yolov3_pytorch package (a folder named 'yolov3_pytorch' that contains yolov3_tiny.py).\n"
                 "  Find it with:   find ~ -name yolov3_tiny.py\n"
                 "  then pass the folder that CONTAINS the 'yolov3_pytorch' folder:   --repo-dir <that folder>")
    sys.path.insert(0, root)                      # in front, so it wins over a same-named folder elsewhere on the path
    from yolov3_pytorch.yolov3_tiny import Yolov3Tiny
    return Yolov3Tiny, root


def float_candidates(checkpoint, paths, images_dir, size, obj_thresh, repo_dir=None, threads=None):
    """Runs the float PyTorch model (same calls as export_binary.py) and the SAME decode as the board's."""
    Yolov3Tiny, root = load_model_class(repo_dir)
    import torch
    from PIL import Image
    ckpt = next((c for c in (checkpoint, os.path.join(root, checkpoint), os.path.join(os.path.dirname(root), checkpoint))
                 if os.path.isfile(c)), None)
    if ckpt is None:
        sys.exit(f"checkpoint not found: {checkpoint}\n  give its full path with --float-model")
    first = os.path.join(images_dir, os.path.basename(paths[0]))
    if not os.path.isfile(first):
        sys.exit(f"--images-dir {images_dir} does not contain {os.path.basename(paths[0])}\n"
                 "  give the folder that holds the same images that were run on the board")
    print(f"  float model: package at {os.path.join(root, 'yolov3_pytorch')}, checkpoint {ckpt}")
    model = Yolov3Tiny(num_classes=80)
    try:
        state = torch.load(ckpt, map_location="cpu")
    except Exception:                              # recent PyTorch defaults to weights_only=True; fall back for older checkpoints
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    if threads:
        torch.set_num_threads(threads)
    cpu = cpu_description()
    info = f"{cpu}; torch {getattr(torch, '__version__', '?')}, {getattr(torch, 'get_num_threads', lambda: '?')()} threads, CPU (no GPU)"
    out, times = {}, []
    for i, p in enumerate(paths):
        t0 = time.perf_counter()
        f = os.path.join(images_dir, os.path.basename(p))
        img = Image.open(f).convert("RGB")
        t1 = time.perf_counter()
        img = img.resize((size, size))
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        t2 = time.perf_counter()
        with torch.no_grad():
            b0, bf = model.backbone(torch.from_numpy(x).unsqueeze(0))
            y0, y1 = model.forward_yolo((b0, bf))
        t3 = time.perf_counter()
        boxes = decode_heads([y0[0].numpy(), y1[0].numpy()], obj_thresh)
        t4 = time.perf_counter()
        times.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3))
        out[i] = np.array(boxes, dtype=np.float32).reshape(-1, 7)
        if (i + 1) % 50 == 0:
            print(f"  float model: {i + 1}/{len(paths)} images", end="\r", flush=True)
    print()
    return out, times, info


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="COCO annotation file, e.g. instances_val2017.json")
    ap.add_argument("--list", required=True, help="the same image list that was given to yolo_batch")
    ap.add_argument("--dets", help="run.dets.bin from yolo_batch (leave out for float-only mode)")
    ap.add_argument("--timings"); ap.add_argument("--stages")
    ap.add_argument("--float-model", help="checkpoint of the float PyTorch model (optional reference)")
    ap.add_argument("--images-dir", help="folder with the images on this PC (needed for --float-model)")
    ap.add_argument("--label", default="PC", help="name of the machine running the float model, used in the tables (default: PC)")
    ap.add_argument("--float-threads", type=int, help="CPU threads for the float model (default: PyTorch's default)")
    ap.add_argument("--repo-dir", help="folder that CONTAINS the yolov3_pytorch package folder (found automatically if omitted)")
    ap.add_argument("--size", type=int, default=416)
    ap.add_argument("--obj-thresh", type=float, default=0.001); ap.add_argument("--min-score", type=float, default=0.005)
    ap.add_argument("--nms", type=float, default=0.45); ap.add_argument("--nms-mode", choices=["per-class", "agnostic"], default="per-class")
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--quiet", action="store_true", help="do not print the full COCOeval tables")
    a = ap.parse_args()
    if not a.dets and not a.float_model:
        sys.exit("give --dets (FPGA detections), --float-model (float run), or both")

    from pycocotools.coco import COCO
    with redirect_stdout(io.StringIO()):
        coco = COCO(a.ann)
    cat_ids, odd = class_map(coco)
    if odd:
        print(f"class-order check: {len(odd)} name difference(s) between the model's class list and the annotation file:")
        for i, r, c in odd: print(f"   class {i}: model '{r}' vs COCO '{c}'")
        print("   (naming differences like these six are normal: aeroplane/airplane, motorbike/motorcycle, sofa/couch, "
              "pottedplant/potted plant, diningtable/dining table, tvmonitor/tv). Anything else means the class order may differ!")
    else:
        n_syn = sum(1 for r, c in zip(REPO_NAMES, [x['name'] for x in coco.loadCats(sorted(coco.getCatIds()))]) if r != c)
        print(f"class-order check: OK -- all 80 class names line up in order ({n_syn} of them through the known naming "
              f"differences, e.g. aeroplane/airplane)")

    paths = read_list(a.list)
    ids = [image_id_of(p) for p in paths]
    usable = [i for i, im in enumerate(ids) if im is not None and im in coco.imgs]
    if len(usable) < len(paths):
        print(f"WARNING: {len(paths) - len(usable)} of {len(paths)} list entries have no matching image id in the annotations and are ignored")
    img_ids = [ids[i] for i in usable]
    dets = read_dets(a.dets) if a.dets else None

    def build(cands_by_index):
        res = []
        for i in usable:
            im = coco.imgs[ids[i]]
            res += postprocess(cands_by_index.get(i, np.zeros((0, 7))), im["width"], im["height"], ids[i], cat_ids,
                               a.min_score, a.nms, a.nms_mode, a.max_det)
        return res

    print(f"\nevaluating {len(img_ids)} images | NMS {a.nms} ({a.nms_mode}) | min score {a.min_score} | max {a.max_det} detections/image")
    fpga, s_fpga = [], None
    if dets is not None:
        fpga = build(dets)
        s_fpga = coco_stats(coco, fpga, img_ids, "FPGA fixed-point (board)", not a.quiet)
    s_float = None
    if a.float_model:
        if not a.images_dir: sys.exit("--float-model needs --images-dir")
        print(f"\nrunning the float PyTorch model on {a.label} ...")
        fcands, ftimes, finfo = float_candidates(a.float_model, paths, a.images_dir, a.size, a.obj_thresh, a.repo_dir, a.float_threads)
        s_float = coco_stats(coco, build(fcands), img_ids, f"float PyTorch ({a.label})", not a.quiet)

    print("\n=========================== ACCURACY (COCO bbox) ===========================")
    print(f"{'':26s}" + "".join(f"{n:>8s}" for n in NAMES[:6] + ["AR100"]))
    pick = lambda s: [s[0], s[1], s[2], s[3], s[4], s[5], s[8]]
    show = lambda v: f"{100 * v:8.1f}" if v >= 0 else f"{'n/a':>8s}"          # COCOeval gives -1 when a size bucket has no ground truth
    diff = lambda x, y: f"{100 * (x - y):+8.1f}" if x >= 0 and y >= 0 else f"{'n/a':>8s}"
    if s_float: print(f"{f'float PyTorch ({a.label})':26s}" + "".join(show(v) for v in pick(s_float)))
    if s_fpga: print(f"{'FPGA fixed-point (board)':26s}" + "".join(show(v) for v in pick(s_fpga)))
    if s_float and s_fpga: print(f"{'difference (FPGA - float)':26s}" + "".join(diff(x, y) for x, y in zip(pick(s_fpga), pick(s_float))))
    print("(values in percent; AP = AP@[.5:.95]; the published 33.1 for YOLOv3-tiny is AP50 on COCO test-dev with darknet's own post-processing)")
    print(f"images: {len(img_ids)}" + (f"; FPGA detections after NMS: {len(fpga)}" if dets is not None else ""))
    board = latency_report(a.timings, a.stages) if a.timings else None
    if a.float_model:
        pc_latency_report(ftimes, finfo, board, a.label)


if __name__ == "__main__":
    main()
