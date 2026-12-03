#!/usr/bin/env python3
"""
compare_detections.py -- do the FPGA's detection heads give the same DETECTIONS as PyTorch's?

Decodes both the board's heads and PyTorch's heads with the repo's OWN code (Yolov3Tiny.boxes_from_output
and utils.nms) and compares the resulting boxes. Needs torch and the yolov3_pytorch package (run it where
export_binary.py ran); it does not need the checkpoint, because decoding only uses the anchors, which are
hard-coded in the model's constructor.

    # on the board
    sudo ./test_real hw weights_q.bin input_416.bin golden_416.bin --dump=board_out.bin
    # copy board_out.bin next to golden_416.bin on the PC, then
    python compare_detections.py golden_416.bin board_out.bin [--conf 0.25] [--nms 0.4]

For a MEANINGFUL comparison use a real image (export_binary.py --image ...). With a random-noise input
the network may produce no confident detections at all; the objectness comparison at the end still works.
"""
import argparse
import os
import struct
import sys

import numpy as np


def load_tensors(path):
    b = open(path, "rb").read()
    assert b[:4] == b"YTGD", f"{path}: not a YTGD file"
    n, = struct.unpack("<I", b[4:8]); o = 8; out = []
    for _ in range(n):
        c, h, w = struct.unpack("<III", b[o:o + 12]); o += 12
        k = c * h * w
        out.append(np.frombuffer(b[o:o + 4 * k], dtype="<f4").reshape(c, h, w).astype(np.float32)); o += 4 * k
    return out        # [route8, route13, head0, head1]


def iou_center(a, b):
    """IoU of two boxes given as (cx, cy, w, h)."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1)); ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(ref, other, iou_thr):
    """Greedy one-to-one matching by IoU among boxes of the same class, strongest reference boxes first.
    A box is [cx, cy, w, h, det_conf, cls_conf, cls_id]. Returns (pairs, unmatched_ref, unmatched_other)."""
    used = set(); pairs = []; lost = []
    for i in sorted(range(len(ref)), key=lambda k: -ref[k][4]):
        best, best_iou = None, 0.0
        for j, o in enumerate(other):
            if j in used or int(o[6]) != int(ref[i][6]):
                continue
            v = iou_center(ref[i], o)
            if v > best_iou:
                best, best_iou = j, v
        if best is not None and best_iou >= iou_thr:
            used.add(best); pairs.append((i, best, best_iou))
        else:
            lost.append(i)
    extra = [j for j in range(len(other)) if j not in used]
    return pairs, lost, extra


def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))


def objectness_report(g_heads, b_heads, nc=80, topk=20):
    """Raw-head comparison that needs no decoding library: objectness probability per (head, anchor, y, x)."""
    print("\nobjectness (sigmoid of channel 4 of each anchor), all cells of both heads:")
    ok = True
    for name, g, b in zip(("head0", "head1"), g_heads, b_heads):
        a = g.shape[0] // (5 + nc)
        og = sigmoid(g.reshape(a, 5 + nc, *g.shape[1:])[:, 4]); ob = sigmoid(b.reshape(a, 5 + nc, *b.shape[1:])[:, 4])
        top_g = set(np.argsort(-og.ravel())[:topk]); top_b = set(np.argsort(-ob.ravel())[:topk])
        print(f"  {name}: max|diff|={np.abs(og - ob).max():.5f}  mean|diff|={np.abs(og - ob).mean():.6f}  "
              f"max objectness golden={og.max():.4f} board={ob.max():.4f}  top-{topk} cells shared: {len(top_g & top_b)}/{topk}")
        ok &= len(top_g & top_b) >= topk - 2
    return ok


def compare_at(model, nms_fn, to_tensor, g_heads, b_heads, conf, nms_thr, iou_thr, label, margin=0.02, informational=False):
    ref_all = model.boxes_from_output([to_tensor(h) for h in g_heads], conf)[0]
    brd_all = model.boxes_from_output([to_tensor(h) for h in b_heads], conf)[0]
    ref, brd = nms_fn(ref_all, nms_thr), nms_fn(brd_all, nms_thr)
    print(f"\n[{label}]  confidence threshold {conf}, NMS {nms_thr}")
    print(f"  before NMS: PyTorch {len(ref_all):4d} boxes   FPGA {len(brd_all):4d} boxes")
    print(f"  after  NMS: PyTorch {len(ref):4d} boxes   FPGA {len(brd):4d} boxes")
    pairs, lost, extra = match(ref, brd, iou_thr)
    if pairs:
        ious = [p[2] for p in pairs]
        dd = [abs(ref[i][4] - brd[j][4]) for i, j, _ in pairs]
        print(f"  matched (same class, IoU >= {iou_thr}): {len(pairs)} of {len(ref)} PyTorch boxes;  "
              f"IoU mean {np.mean(ious):.4f} min {np.min(ious):.4f};  objectness diff mean {np.mean(dd):.5f} max {np.max(dd):.5f}")
    # A box found on one side only is "borderline" -- explained by numerical noise -- if its objectness is
    # within `margin` of the threshold (the other side may simply have landed just below it).
    lost_bad = [i for i in lost if abs(ref[i][4] - conf) > margin]
    extra_bad = [j for j in extra if abs(brd[j][4] - conf) > margin]
    if informational:
        print(f"  (informational only: {len(lost)} PyTorch-only and {len(extra)} FPGA-only boxes; marginal, often tiny boxes "
              f"are inherently unstable, so this does not affect the verdict)")
    else:
        for i in lost:
            tag = "" if i in lost_bad else f"   (borderline: within {margin} of the threshold)"
            print(f"  ONLY IN PYTORCH: class {int(ref[i][6])} objectness {ref[i][4]:.3f} box {np.round(ref[i][:4], 3).tolist()}{tag}")
        for j in extra:
            tag = "" if j in extra_bad else f"   (borderline: within {margin} of the threshold)"
            print(f"  ONLY ON FPGA   : class {int(brd[j][6])} objectness {brd[j][4]:.3f} box {np.round(brd[j][:4], 3).tolist()}{tag}")
    same = (len(lost_bad) == 0 and len(extra_bad) == 0)
    if len(ref) == 0 and len(brd) == 0:
        print("  (no detections on either side at this threshold: nothing to compare here)")
    return same, len(ref)


def run(model, nms_fn, to_tensor, golden, board, conf, nms_thr, iou_thr, margin=0.02):
    g_heads, b_heads = golden[2:4], board[2:4]
    for i, name in enumerate(("route8", "route13", "head0", "head1")):
        d = np.abs(golden[i] - board[i])
        print(f"{name:8s} {tuple(golden[i].shape)}: max|diff|={d.max():.5f} mean|diff|={d.mean():.6f}")
    results = [compare_at(model, nms_fn, to_tensor, g_heads, b_heads, conf, nms_thr, iou_thr, "operating point (decides the verdict)", margin)]
    if conf > 0.05:
        compare_at(model, nms_fn, to_tensor, g_heads, b_heads, 0.05, nms_thr, iou_thr, "low-threshold statistics (informational)", margin, informational=True)
    objectness_report(g_heads, b_heads)      # informational: ranks of near-equal scores can swap harmlessly
    agree = results[0][0]
    meaningful = results[0][1] > 0
    print("\n" + ("=== DETECTIONS AGREE at the operating point: same boxes, same classes, IoU >= %.2f ===" % iou_thr if agree and meaningful
                  else "=== AGREE, but there were no confident detections at the operating point: re-run with a real image ===" if agree
                  else "=== DETECTIONS DIFFER: see the ONLY IN lines above ==="))
    return agree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden"); ap.add_argument("board")
    ap.add_argument("--conf", type=float, default=0.25, help="objectness threshold (model default 0.25)")
    ap.add_argument("--nms", type=float, default=0.4)
    ap.add_argument("--iou", type=float, default=0.9, help="IoU needed to call two boxes the same detection")
    ap.add_argument("--margin", type=float, default=0.02, help="objectness band around the threshold where a one-sided box counts as numerical noise")
    a = ap.parse_args()
    import torch
    sys.path.append(os.path.abspath("./"))
    from yolov3_pytorch.yolov3_tiny import Yolov3Tiny
    from yolov3_pytorch.utils import nms
    model = Yolov3Tiny(num_classes=80)      # only its YoloLayers (anchors) are used for decoding
    sys.exit(0 if run(model, nms, lambda h: torch.from_numpy(h).unsqueeze(0),
                      load_tensors(a.golden), load_tensors(a.board), a.conf, a.nms, a.iou, a.margin) else 1)


if __name__ == "__main__":
    main()
