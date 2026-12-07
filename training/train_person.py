#!/usr/bin/env python3
"""
train_person.py -- quantisation-aware fine-tuning of the YOLOv3-tiny (person only) for the KV260 network.

What it does
  * starts from the COCO weights (BN folded, as in ptq_coco.py) and replaces both detection heads by person-only heads:
    3 anchors x (4 box + 1 objectness + 1 class) = 18 channels (the COCO person rows are copied; anchor biases are shifted
    so that the initial boxes do not change when the anchors are replaced by k-means anchors fitted to the MOT boxes)
  * trains with the hardware arithmetic in the loop: int:10:8:16 (weights 8 bit per output channel, activations 10 bit with
    FIXED calibrated per-tensor scales, head outputs 16 bit, leaky slope 205/2048), straight-through gradients
  * data: MOT17 + MOT20 static-camera sequences, letterboxed to 1280x736 (same as the board), random 640x384 crops at
    original scale, flips, brightness/contrast; optional replay of COCO person images (--coco-replay)
  * optional gate-in-the-loop (--gate-prob > 0): the inputs of every conv are replaced, where they changed by <= thr LSB,
    by the inputs of a reference frame 1..30 frames earlier (pixel-wise version of the delta gate = pessimistic
    compared with the 16x16 block gate in hardware), so the network learns to live with stale activations
  * validation on a held-out sequence (AP50 of the quantised network), keeps the best checkpoint, final test on another
    sequence (dense and with the gate)

Run it from the folder training/ of the repository (it holds yolov3_pytorch/ yolov3_tiny_coco_01.h5 ptq_coco.py eval_coco.py); the datasets are in ../data (see the README of the repository, Part B):
    python3 train_person.py --mot17 ../data/MOT17 --mot20 ../data/MOT20 --iters 6000 --out ../runs/person_run

Quick test (a few minutes):  python3 train_person.py --iters 40 --batch 2 --accum 1 --val-every 20 --val-stride 40 \
                                 --test-stride 400 --gate-frames 20 --out ~/train_test
"""
import argparse
import configparser
import io
import json
import math
import os
import random
import sys
import time
from contextlib import redirect_stdout

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_coco as E          # noqa: E402
import ptq_coco as P           # noqa: E402
import torch                   # noqa: E402
import torch.nn.functional as F  # noqa: E402

NET = (736, 1280)              # network input (height, width) -- letterboxed 16:9 frame
IGNORE_CLASSES = {2, 6, 7, 8, 12}   # MOT gt classes that are not 'pedestrian' but must not count as false alarms
OLD_ANCHORS = [[(81., 82.), (135., 169.), (344., 319.)],       # COCO head0 (stride 32)
               [(10., 14.), (23., 27.), (37., 58.)]]           # COCO head1 (stride 16)
STRIDES = [32., 16.]
# which tensor (key in the calibration dict) is the INPUT of convolution i  (see ptq_coco.forward)
IN_KEY = {0: ("in", 0), 1: ("out", 0), 2: ("out", 1), 3: ("out", 2), 4: ("out", 3), 5: ("out", 4), 6: ("out", 5),
          7: ("out", 6), 8: ("out", 7), 9: ("out", 8), 10: ("out", 7), 11: ("concat", 0), 12: ("out", 11)}


# ------------------------------------------------------------------------------------------------ sequences
class Seq:
    """One MOT sequence: letterbox geometry and ground truth (pedestrians >= min_h pixels at the network input are 'real',
    everything else that must not be penalised is an 'ignore' region)."""
    count = 0

    def __init__(self, path, min_h):
        cp = configparser.ConfigParser(); cp.read(os.path.join(path, "seqinfo.ini"))
        s = cp["Sequence"]
        self.path, self.name = path, os.path.basename(path)
        Seq.count += 1; self.sid = Seq.count        # image ids of this sequence: 100000 * sid + frame
        self.w, self.h, self.n = int(s["imWidth"]), int(s["imHeight"]), int(s["seqLength"])
        self.ext, self.dir = s.get("imExt", ".jpg"), s.get("imDir", "img1")
        sc = min(NET[1] / self.w, NET[0] / self.h)
        self.nw, self.nh = max(1, round(self.w * sc)), max(1, round(self.h * sc))
        self.px, self.py = (NET[1] - self.nw) // 2, (NET[0] - self.nh) // 2
        self.sx, self.sy = self.nw / self.w, self.nh / self.h
        gt = np.loadtxt(os.path.join(path, "gt", "gt.txt"), delimiter=",", ndmin=2)
        fr, x, y, w, h, flag, cls = gt[:, 0].astype(int), gt[:, 2], gt[:, 3], gt[:, 4], gt[:, 5], gt[:, 6], gt[:, 7].astype(int)
        x1, y1 = np.maximum(x, 0), np.maximum(y, 0)
        x2, y2 = np.minimum(x + w, self.w), np.minimum(y + h, self.h)
        ok = (x2 - x1 > 0) & (y2 - y1 > 0) & (fr <= self.n)
        ped = (flag == 1) & (cls == 1)
        tiny = (y2 - y1) * self.sy < min_h
        real = ok & ped & ~tiny
        ign = ok & ((flag == 0) | np.isin(cls, list(IGNORE_CLASSES)) | (ped & tiny))
        box = np.stack([x1, y1, x2, y2], 1).astype(np.float32)
        self.real, self.ign = self._group(fr, box, real), self._group(fr, box, ign)
        self._coco = None

    @staticmethod
    def _group(fr, box, m):
        d = {}
        idx = np.nonzero(m)[0]
        for f in np.unique(fr[idx]):
            d[int(f)] = box[idx[fr[idx] == f]]
        return d

    def to_net(self, b):
        """original-image xyxy -> network-input xyxy"""
        b = np.asarray(b, np.float32).reshape(-1, 4)
        return b * np.array([self.sx, self.sy, self.sx, self.sy], np.float32) + np.array([self.px, self.py, self.px, self.py], np.float32)

    def frame_boxes(self, f):
        return self.to_net(self.real.get(f, np.zeros((0, 4)))), self.to_net(self.ign.get(f, np.zeros((0, 4))))

    def image(self, f):
        """frame f (1-based) letterboxed onto the grey network canvas, uint8 [3,H,W]"""
        from PIL import Image
        img = Image.open(os.path.join(self.path, self.dir, f"{f:06d}{self.ext}")).convert("RGB").resize((self.nw, self.nh), Image.BILINEAR)
        out = np.full((3, NET[0], NET[1]), 127, np.uint8)
        out[:, self.py:self.py + self.nh, self.px:self.px + self.nw] = np.asarray(img, np.uint8).transpose(2, 0, 1)
        return out

    def coco_gt(self):
        """COCO-format ground truth (original image coordinates; ignore regions have iscrowd=1)"""
        si = self.sid
        if self._coco is None:
            from pycocotools.coco import COCO
            images = [{"id": 100000 * self.sid + f, "width": self.w, "height": self.h} for f in range(1, self.n + 1)]
            anns, k = [], 1
            for d, crowd in ((self.real, 0), (self.ign, 1)):
                for f, bb in d.items():
                    for x1, y1, x2, y2 in bb:
                        anns.append({"id": k, "image_id": 100000 * self.sid + f, "category_id": 1, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                     "area": float((x2 - x1) * (y2 - y1)), "iscrowd": crowd}); k += 1
            c = COCO()
            c.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}
            with redirect_stdout(io.StringIO()):
                c.createIndex()
            self._coco = c
        return self._coco


def find_seq_dir(root, name):
    for base in (os.path.join(root, "train"), os.path.join(root, os.path.basename(root), "train")):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return p
    sys.exit(f"sequence {name} not found under {root}/train")


def load_seqs(spec, a):
    out = []
    for name in [s for s in spec.split(",") if s.strip()]:
        root = a.mot17 if name.startswith("MOT17") else a.mot20
        out.append(Seq(find_seq_dir(root, name.strip()), a.min_height))
    return out


# ------------------------------------------------------------------------------------------------ data
def window(img, x0, y0, cw, ch):
    """crop [x0,x0+cw) x [y0,y0+ch) out of img [3,H,W]; outside the image is grey"""
    H, W = img.shape[1:]
    out = np.full((3, ch, cw), 127, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + cw, W), min(y0 + ch, H)
    if sx1 > sx0 and sy1 > sy0:
        out[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[:, sy0:sy1, sx0:sx1]
    return out


def crop_boxes(real, ign, x0, y0, cw, ch, flip):
    """boxes (xyxy, network/canvas coordinates) -> crop coordinates. A box that is mostly cut off becomes an ignore region."""
    def shift(b):
        return b.reshape(-1, 4) - np.array([x0, y0, x0, y0], np.float32)
    r, g = shift(real), shift(ign)
    area = np.maximum(r[:, 2] - r[:, 0], 0) * np.maximum(r[:, 3] - r[:, 1], 0)
    c = np.stack([np.clip(r[:, 0], 0, cw), np.clip(r[:, 1], 0, ch), np.clip(r[:, 2], 0, cw), np.clip(r[:, 3], 0, ch)], 1)
    carea = np.maximum(c[:, 2] - c[:, 0], 0) * np.maximum(c[:, 3] - c[:, 1], 0)
    keep = (carea >= 0.6 * np.maximum(area, 1e-6)) & (c[:, 3] - c[:, 1] >= 16) & (c[:, 2] - c[:, 0] >= 4)
    cut = (carea > 0.05 * np.maximum(area, 1e-6)) & ~keep
    g = np.concatenate([g, c[cut]], 0)
    g = np.stack([np.clip(g[:, 0], 0, cw), np.clip(g[:, 1], 0, ch), np.clip(g[:, 2], 0, cw), np.clip(g[:, 3], 0, ch)], 1)
    g = g[(g[:, 2] - g[:, 0] > 2) & (g[:, 3] - g[:, 1] > 2)]
    r = c[keep]
    if flip:
        r = np.stack([cw - r[:, 2], r[:, 1], cw - r[:, 0], r[:, 3]], 1)
        g = np.stack([cw - g[:, 2], g[:, 1], cw - g[:, 0], g[:, 3]], 1)
    return r.astype(np.float32), g.astype(np.float32)


class Crops(torch.utils.data.Dataset):
    def __init__(self, seqs, n, crop, want_ref, replay=None, replay_frac=0.0, min_h=24):
        self.seqs, self.n, self.crop, self.want_ref = seqs, n, crop, want_ref
        self.replay, self.replay_frac, self.min_h = replay or [], replay_frac, min_h

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        cw, ch = self.crop
        flip = random.random() < 0.5
        if self.replay and random.random() < self.replay_frac:
            return self._coco_item(cw, ch, flip)
        seq = random.choice(self.seqs)
        for _try in range(6):
            f = random.randint(1, seq.n)
            x0, y0 = random.randint(0, NET[1] - cw), random.randint(0, NET[0] - ch)
            r, g = seq.frame_boxes(f)
            r, g = crop_boxes(r, g, x0, y0, cw, ch, flip)
            if len(r):
                break
        img = window(seq.image(f), x0, y0, cw, ch)
        item = {"img": img, "real": r, "ign": g, "flip": flip}
        if self.want_ref:
            fr = max(1, f - random.randint(1, 30))
            item["ref"] = window(seq.image(fr), x0, y0, cw, ch)
        if flip:
            item["img"] = item["img"][:, :, ::-1].copy()
            if self.want_ref:
                item["ref"] = item["ref"][:, :, ::-1].copy()
        return item

    def _coco_item(self, cw, ch, flip):
        from PIL import Image
        path, boxes, crowd = random.choice(self.replay)
        img = Image.open(path).convert("RGB")
        s = random.uniform(1.0, 2.0)
        W, H = max(1, round(img.width * s)), max(1, round(img.height * s))
        arr = np.asarray(img.resize((W, H), Image.BILINEAR), np.uint8).transpose(2, 0, 1)
        x0, y0 = random.randint(min(0, W - cw), max(0, W - cw)), random.randint(min(0, H - ch), max(0, H - ch))
        b = boxes * s
        real = b[(b[:, 3] - b[:, 1] >= self.min_h) & ~crowd]
        ign = np.concatenate([b[crowd], b[(b[:, 3] - b[:, 1] < self.min_h) & ~crowd]], 0)
        r, g = crop_boxes(real, ign, x0, y0, cw, ch, flip)
        out = window(arr, x0, y0, cw, ch)
        if flip:
            out = out[:, :, ::-1].copy()
        item = {"img": out, "real": r, "ign": g, "flip": flip}
        if self.want_ref:
            item["ref"] = out
        return item


def collate(items):
    d = {"img": torch.from_numpy(np.stack([i["img"] for i in items])),
         "real": [torch.from_numpy(i["real"]) for i in items], "ign": [torch.from_numpy(i["ign"]) for i in items]}
    if "ref" in items[0]:
        d["ref"] = torch.from_numpy(np.stack([i["ref"] for i in items]))
    return d


def coco_person_list(ann, images_dir, exclude_dir):
    d = json.load(open(ann))
    excl = set(os.listdir(exclude_dir)) if exclude_dir and os.path.isdir(exclude_dir) else set()
    files = {im["id"]: im["file_name"] for im in d["images"]}
    per = {}
    for an in d["annotations"]:
        if an["category_id"] == 1:
            x, y, w, h = an["bbox"]
            per.setdefault(an["image_id"], []).append([x, y, x + w, y + h, an.get("iscrowd", 0)])
    out = []
    for iid, bb in per.items():
        fn = files[iid]
        p = os.path.join(images_dir, fn)
        if fn in excl or not os.path.isfile(p) or all(b[4] for b in bb):
            continue
        bb = np.array(bb, np.float32)
        out.append((p, bb[:, :4], bb[:, 4] > 0))
    return out


# ------------------------------------------------------------------------------------------------ quantisation with STE
class FQ(torch.autograd.Function):
    """round(x/scale) clipped to [qmin,qmax], times scale; gradient 1 inside the range, 0 outside (saves only a bool mask)."""
    @staticmethod
    def forward(ctx, x, scale, qmin, qmax):
        q = x / scale
        ctx.save_for_backward((q >= qmin - 0.5) & (q <= qmax + 0.5))
        return torch.clamp(torch.round(q), qmin, qmax) * scale

    @staticmethod
    def backward(ctx, g):
        (m,) = ctx.saved_tensors
        return g * m, None, None, None


class QScheme(P.Scheme):
    """int:A:W:H with straight-through gradients; activation scales are fixed (from calibration)."""
    def q_act(self, x, key, is_head=False):
        bits = self.H if is_head else self.A
        qmax = 2 ** (bits - 1) - 1
        return FQ.apply(x, self.act_scales[key] / qmax, -qmax - 1, qmax)


def quant_layers(params, acts, wbits):
    qmax = 2 ** (wbits - 1) - 1
    out = []
    for (w, b), act in zip(params, acts):
        ws = (w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / qmax)
        out.append((FQ.apply(w, ws, -qmax - 1, qmax), b, act))
    return out


class PixGate:
    """Pixel-wise stale-activation gate: where the input of a conv changed by <= thr LSB since the reference, the reference
    value is used instead.  State = the (effective) input of the previous frame, as in the hardware."""
    def __init__(self, thr):                       # thr: {layer index: threshold in the layer's input units}
        self.thr, self.ref = thr, {}

    def reset(self):
        self.ref = {}

    def __call__(self, i, t):
        r = self.ref.get(i)
        if r is None or r.shape != t.shape:
            out = t
        else:
            out = torch.where((t - r).abs() <= self.thr[i], r, t)
        self.ref[i] = out.detach()
        return out


def gate_thresholds(scheme, lsb):
    qmax = 2 ** (scheme.A - 1) - 1
    return {i: lsb * scheme.act_scales[k] / qmax for i, k in IN_KEY.items()}


# ------------------------------------------------------------------------------------------------ anchors / head conversion
def kmeans_anchors(wh, k=6, iters=40, restarts=6, seed=0):
    rng = np.random.RandomState(seed)

    def iou(a, c):
        inter = np.minimum(a[:, None, 0], c[None, :, 0]) * np.minimum(a[:, None, 1], c[None, :, 1])
        return inter / (a[:, None, 0] * a[:, None, 1] + c[None, :, 0] * c[None, :, 1] - inter)
    best, bd = None, -1
    for _ in range(restarts):
        c = wh[rng.choice(len(wh), k, replace=False)].astype(np.float64)
        for _ in range(iters):
            asg = iou(wh, c).argmax(1)
            for j in range(k):
                if (asg == j).any():
                    c[j] = np.median(wh[asg == j], axis=0)
        d = iou(wh, c).max(1).mean()
        if d > bd:
            best, bd = c.copy(), d
    best = best[np.argsort(best[:, 0] * best[:, 1])]
    return best, bd


def person_head(L, old, new):
    """18-channel person head from the 255-channel COCO head: new anchor a (sorted by area) takes the rows of the old anchor with
    the same area rank (box, objectness, class 'person'); the w/h biases are shifted by log(old/new) so the first prediction is
    the same box as before."""
    order_old = sorted(range(3), key=lambda a: old[a][0] * old[a][1])
    w = L["w"].new_zeros((18,) + tuple(L["w"].shape[1:])); b = L["b"].new_zeros(18)
    for a in range(3):
        src = order_old[a]
        rows = [src * 85 + k for k in range(5)] + [src * 85 + 5]
        w[a * 6:(a + 1) * 6], b[a * 6:(a + 1) * 6] = L["w"][rows], L["b"][rows]
        b[a * 6 + 2] += math.log(old[src][0] / new[a][0]); b[a * 6 + 3] += math.log(old[src][1] / new[a][1])
    return w, b


# ------------------------------------------------------------------------------------------------ loss
def giou_elem(p, t):
    """p, t: [N,4] as cx,cy,w,h -> GIoU [N], IoU [N]"""
    p1, p2 = p[:, :2] - p[:, 2:] / 2, p[:, :2] + p[:, 2:] / 2
    t1, t2 = t[:, :2] - t[:, 2:] / 2, t[:, :2] + t[:, 2:] / 2
    inter = (torch.min(p2, t2) - torch.max(p1, t1)).clamp(min=0).prod(1)
    union = p[:, 2:].prod(1) + t[:, 2:].prod(1) - inter + 1e-9
    iou = inter / union
    enc = (torch.max(p2, t2) - torch.min(p1, t1)).prod(1) + 1e-9
    return iou - (enc - union) / enc, iou


def box_iou_xyxy(a, b):
    lt, rb = torch.max(a[:, None, :2], b[None, :, :2]), torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(2)
    aa, ab = (a[:, 2:] - a[:, :2]).prod(1), (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + ab[None] - inter + 1e-9), inter / (aa[:, None] + 1e-9)


def yolo_loss(ys, real, ign, anchors, w_box=2.0, w_obj=1.0, w_cls=0.5, w_neg=0.3, ratio_thr=4.0):
    """ys: [head0 (stride 32), head1 (stride 16)] each [B,18,H,W]; real/ign: lists of [n,4] xyxy tensors (crop pixels)."""
    dev = ys[0].device
    B = ys[0].shape[0]
    A = [torch.tensor(anchors[h], dtype=torch.float32, device=dev) for h in range(2)]      # [3,2] px
    ps = [y.view(B, 3, 6, y.shape[2], y.shape[3]).permute(0, 1, 3, 4, 2) for y in ys]      # [B,3,H,W,6]
    # ---- assign ground truth to anchors (ratio rule, best anchor always included)
    pos = [[], []]
    for b in range(B):
        g = real[b].to(dev)
        if len(g) == 0:
            continue
        cxcy, wh = (g[:, :2] + g[:, 2:]) / 2, (g[:, 2:] - g[:, :2]).clamp(min=1.0)
        r = []
        for h in range(2):
            q = wh[:, None, :] / A[h][None]
            r.append(torch.max(q, 1 / q).max(2).values)                                   # [n,3]
        rall = torch.cat(r, 1)
        best = rall.argmin(1)
        for h in range(2):
            m = (r[h] < ratio_thr) | (best[:, None] == (torch.arange(3, device=dev)[None] + 3 * h))
            gi, ai = m.nonzero(as_tuple=True)
            if len(gi):
                pos[h].append((torch.full_like(gi, b), ai, gi, cxcy[gi], wh[gi]))
    npos = max(1, sum(len(p[0]) for h in range(2) for p in pos[h]))
    lbox = lobj_p = lobj_n = lcls = ps[0].new_zeros(())
    n_pos = 0
    for h in range(2):
        p = ps[h]
        H, W = p.shape[2], p.shape[3]
        posm = torch.zeros(B, 3, H, W, dtype=torch.bool, device=dev)
        tobj = torch.zeros(B, 3, H, W, device=dev)
        if pos[h]:
            bi = torch.cat([q[0] for q in pos[h]]); ai = torch.cat([q[1] for q in pos[h]])
            c = torch.cat([q[3] for q in pos[h]]); wh = torch.cat([q[4] for q in pos[h]])
            gx, gy = (c[:, 0] / STRIDES[h]).floor().clamp(0, W - 1).long(), (c[:, 1] / STRIDES[h]).floor().clamp(0, H - 1).long()
            pp = p[bi, ai, gy, gx]                                                         # [N,6]
            pbox = torch.stack([(torch.sigmoid(pp[:, 0]) + gx) * STRIDES[h], (torch.sigmoid(pp[:, 1]) + gy) * STRIDES[h],
                                torch.exp(pp[:, 2].clamp(-6, 6)) * A[h][ai, 0], torch.exp(pp[:, 3].clamp(-6, 6)) * A[h][ai, 1]], 1)
            gi_, iou = giou_elem(pbox, torch.cat([c, wh], 1))
            lbox = lbox + (1 - gi_).sum()
            lcls = lcls + F.binary_cross_entropy_with_logits(pp[:, 5], torch.ones_like(pp[:, 5]), reduction="sum")
            posm[bi, ai, gy, gx] = True
            tobj[bi, ai, gy, gx] = iou.detach().clamp(0, 1)
            n_pos += len(bi)
        # ---- negatives: everything that is not positive and not (nearly) covered by a real / ignore box
        with torch.no_grad():
            gyy, gxx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
            cx = (torch.sigmoid(p[..., 0]) + gxx) * STRIDES[h]; cy = (torch.sigmoid(p[..., 1]) + gyy) * STRIDES[h]
            pw = torch.exp(p[..., 2].clamp(-6, 6)) * A[h][:, 0].view(1, 3, 1, 1)
            ph = torch.exp(p[..., 3].clamp(-6, 6)) * A[h][:, 1].view(1, 3, 1, 1)
            boxes = torch.stack([cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2], -1)       # [B,3,H,W,4]
            skip = torch.zeros(B, 3, H, W, dtype=torch.bool, device=dev)
            for b in range(B):
                pb = boxes[b].reshape(-1, 4)
                s = torch.zeros(pb.shape[0], dtype=torch.bool, device=dev)
                if len(real[b]):
                    s |= box_iou_xyxy(pb, real[b].to(dev))[0].max(1).values > 0.5
                if len(ign[b]):
                    s |= box_iou_xyxy(pb, ign[b].to(dev))[1].max(1).values > 0.5
                skip[b] = s.view(3, H, W)
        o = p[..., 4]
        negm = ~posm & ~skip
        if posm.any():
            lobj_p = lobj_p + F.binary_cross_entropy_with_logits(o[posm], tobj[posm], reduction="sum")
        lobj_n = lobj_n + F.binary_cross_entropy_with_logits(o[negm], torch.zeros_like(o[negm]), reduction="sum")
    parts = {"box": lbox / npos, "obj": (lobj_p + w_neg * lobj_n) / npos, "cls": lcls / npos}
    total = w_box * parts["box"] + w_obj * parts["obj"] + w_cls * parts["cls"]
    return total, {k: float(v.detach()) for k, v in parts.items()}, n_pos


# ------------------------------------------------------------------------------------------------ evaluation
@torch.no_grad()
def decode(ys, anchors, conf):
    """-> [N,5] (x1,y1,x2,y2,score) in network-input pixels for one image (ys: heads with batch dim 1)"""
    out = []
    for h in range(2):
        y = ys[h][0]
        H, W = y.shape[1:]
        p = y.view(3, 6, H, W).permute(0, 2, 3, 1)
        sc = torch.sigmoid(p[..., 4]) * torch.sigmoid(p[..., 5])
        m = sc > conf
        if not m.any():
            continue
        ai, gy, gx = m.nonzero(as_tuple=True)
        q = p[ai, gy, gx]
        a = torch.tensor(anchors[h], dtype=torch.float32, device=y.device)[ai]
        cx, cy = (torch.sigmoid(q[:, 0]) + gx) * STRIDES[h], (torch.sigmoid(q[:, 1]) + gy) * STRIDES[h]
        w, hh = torch.exp(q[:, 2].clamp(-6, 6)) * a[:, 0], torch.exp(q[:, 3].clamp(-6, 6)) * a[:, 1]
        out.append(torch.stack([cx - w / 2, cy - hh / 2, cx + w / 2, cy + hh / 2, sc[ai, gy, gx]], 1))
    return torch.cat(out, 0).cpu().numpy() if out else np.zeros((0, 5), np.float32)


@torch.no_grad()
def evaluate(seq, qlayers, scheme, anchors, dev, stride=2, gate_lsb=0.0, max_frames=None, refresh=30, conf=0.005):
    """AP50 / AP of the quantised network on one sequence.  gate_lsb > 0: consecutive frames, pixel gate, refresh every
    `refresh` frames (dense frame)."""
    frames = list(range(1, seq.n + 1, 1 if gate_lsb > 0 else stride))
    if max_frames:
        frames = frames[:max_frames]
    gate = PixGate(gate_thresholds(scheme, gate_lsb)) if gate_lsb > 0 else None
    res = []
    for k, f in enumerate(frames):
        x = torch.from_numpy(seq.image(f)).to(dev).float().unsqueeze(0) / 255.0
        if gate is not None and k % refresh == 0:
            gate.reset()
        ys = P.forward(qlayers, scheme, x, gate=gate)
        d = decode(ys, anchors, conf)
        if len(d):
            nb = np.stack([((d[:, 0] + d[:, 2]) / 2 - seq.px) / seq.nw, ((d[:, 1] + d[:, 3]) / 2 - seq.py) / seq.nh,
                           (d[:, 2] - d[:, 0]) / seq.nw, (d[:, 3] - d[:, 1]) / seq.nh, d[:, 4], np.ones(len(d)), np.zeros(len(d))], 1)
            res += E.postprocess(nb, seq.w, seq.h, 100000 * seq.sid + f, [1], conf, 0.45, "per-class", 100)
    gt = seq.coco_gt()
    with redirect_stdout(io.StringIO()):
        st = E.coco_stats(gt, res, [100000 * seq.sid + f for f in frames], "val", False)
    return 100 * st[1], 100 * st[0]


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mot17", default="MOT17"); ap.add_argument("--mot20", default="MOT20")
    ap.add_argument("--train", default="MOT17-02-FRCNN,MOT17-04-FRCNN,MOT20-01,MOT20-02,MOT20-03")
    ap.add_argument("--val", default="MOT17-09-FRCNN"); ap.add_argument("--test", default="MOT20-05")
    ap.add_argument("--float-model", default="yolov3_tiny_coco_01.h5"); ap.add_argument("--repo-dir")
    ap.add_argument("--scheme", default="int:10:8:16")
    ap.add_argument("--scales", help="calibration json (delta_hw cache format); default: calibrate on MOT train frames")
    ap.add_argument("--head-range", type=float, default=16.0, help="minimum clipping range of the two head outputs (logits)")
    ap.add_argument("--hw-leaky", type=int, default=1, help="1: model the hardware order (saturate to 10 bit, then integer leaky ReLU); 0: leaky first (old runs)")
    ap.add_argument("--head-range-force", type=float, help="set the clipping range of both heads to exactly this value (e.g. 8 with --scheme int:10:8:10: logits beyond +-8 are saturated anyway)")
    ap.add_argument("--calib-frames", type=int, default=120)
    ap.add_argument("--min-height", type=float, default=24)
    ap.add_argument("--iters", type=int, default=6000); ap.add_argument("--batch", type=int, default=2); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--crop", default="640x384"); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--coco-replay", type=float, default=0.0, help="fraction of samples from COCO person images (needs --coco-ann/--coco-images)")
    ap.add_argument("--coco-ann", default="instances_val2017.json"); ap.add_argument("--coco-images", default="val2017")
    ap.add_argument("--coco-exclude", default="val500", help="folder whose file names are never used for replay")
    ap.add_argument("--gate-prob", type=float, default=0.0, help="probability that a batch is trained with the stale-activation gate")
    ap.add_argument("--gate-thrs", default="16,32,64", help="gate thresholds (LSB) drawn at random for gated batches")
    ap.add_argument("--gate-start", type=float, default=0.5, help="fraction of the iterations after which gating starts")
    ap.add_argument("--val-every", type=int, default=500); ap.add_argument("--val-stride", type=int, default=2)
    ap.add_argument("--test-stride", type=int, default=10); ap.add_argument("--gate-frames", type=int, default=150)
    ap.add_argument("--resume"); ap.add_argument("--out", default="train_person_run"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)
    cw, ch = [int(v) for v in a.crop.split("x")]
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    train_seqs, val_seqs, test_seqs = load_seqs(a.train, a), load_seqs(a.val, a), load_seqs(a.test, a)
    for s in train_seqs + val_seqs + test_seqs:
        print(f"  {s.name}: {s.n} frames {s.w}x{s.h} -> {s.nw}x{s.nh} at ({s.px},{s.py}); "
              f"{sum(len(v) for v in s.real.values())} real boxes, {sum(len(v) for v in s.ign.values())} ignore")

    # ---- model: COCO weights -> person-only heads
    _, layers = P.load_layers(a.float_model, a.repo_dir)
    ck = torch.load(a.resume, map_location="cpu") if a.resume else None
    if ck:
        anchors = ck["anchors"]
    else:
        wh = np.concatenate([(b[:, 2:] - b[:, :2]) for s in train_seqs for f in s.real for b in [s.to_net(s.real[f])]], 0)
        cents, d = kmeans_anchors(wh)
        anchors = [[tuple(map(float, c)) for c in cents[3:]], [tuple(map(float, c)) for c in cents[:3]]]   # head0 large, head1 small
        print(f"k-means anchors (mean best IoU {d:.3f}): head0/stride32 {[tuple(round(v) for v in c) for c in anchors[0]]}  "
              f"head1/stride16 {[tuple(round(v) for v in c) for c in anchors[1]]}")
        print(f"  (COCO anchors were {OLD_ANCHORS})")
        for i, h in zip(P.HEAD_LAYERS, range(2)):
            layers[i]["w"], layers[i]["b"] = person_head(layers[i], OLD_ANCHORS[h], anchors[h])
    json.dump({"head0_stride32": anchors[0], "head1_stride16": anchors[1]}, open(os.path.join(a.out, "anchors.json"), "w"), indent=1)
    acts = [L["act"] for L in layers]
    if ck:
        for L, c in zip(layers, ck["layers"]):
            L["w"], L["b"] = c["w"], c["b"]
    for L in layers:
        L["w"], L["b"] = L["w"].to(dev), L["b"].to(dev)
    scheme = QScheme(a.scheme)
    assert scheme.kind == "int"
    scheme.hw_leaky = bool(a.hw_leaky)

    # ---- calibration (fixed activation scales)
    if ck and "scales" in ck:
        scales = ck["scales"]
    elif a.scales:
        d = json.load(open(a.scales))["scales"]
        scales = {(k.split(":")[0], int(k.split(":")[1])): v for k, v in d.items()}
    else:
        print(f"calibrating on {a.calib_frames} MOT train frames (float network with the person heads) ...")
        rs = random.Random(1)
        imgs = []
        for _ in range(a.calib_frames):
            s = rs.choice(train_seqs)
            imgs.append(torch.from_numpy(s.image(rs.randint(1, s.n))).to(dev).float().unsqueeze(0) / 255.0)
        scales = P.calibrate(layers, imgs, "percentile")
        del imgs
    for i in P.HEAD_LAYERS:                      # logits of the heads must never clip (16 bit: step 16/32767 = 0.0005)
        scales[("out", i)] = max(scales[("out", i)], a.head_range)
    if a.head_range_force:
        for i in P.HEAD_LAYERS:
            scales[("out", i)] = a.head_range_force
    scheme.act_scales = scales
    json.dump({"method": "percentile", "n": a.calib_frames, "scales": {f"{k[0]}:{k[1]}": v for k, v in scales.items()}},
              open(os.path.join(a.out, "calib_scales_person.json"), "w"), indent=1)

    params = [(torch.nn.Parameter(L["w"].clone()), torch.nn.Parameter(L["b"].clone())) for L in layers]
    flat = [p for wb in params for p in wb]
    opt = torch.optim.AdamW(flat, lr=a.lr, weight_decay=0.0)
    step0 = 0
    if ck and "opt" in ck:
        opt.load_state_dict(ck["opt"]); step0 = ck["iter"]

    def snapshot(extra=None):
        d = {"layers": [{"name": L["name"], "act": L["act"], "w": p[0].detach().cpu(), "b": p[1].detach().cpu()} for L, p in zip(layers, params)],
             "anchors": anchors, "scales": scales, "scheme": a.scheme, "hw_leaky": bool(a.hw_leaky), "net": NET, "iter": it_done[0]}
        d.update(extra or {})
        return d
    it_done = [step0]

    def q():
        return quant_layers(params, acts, scheme.Wb)

    # ---- baseline before training
    def validate(tag, full=False):
        with torch.no_grad():
            ql = q()
            res = [evaluate(s, ql, scheme, anchors, dev, a.val_stride) for i, s in enumerate(val_seqs)]
        print(f"[{tag}] val {val_seqs[0].name}: AP50 {res[0][0]:.1f}  AP {res[0][1]:.1f}", flush=True)
        return res[0][0]
    best = validate("start")

    # ---- data
    replay = []
    if a.coco_replay > 0:
        replay = coco_person_list(a.coco_ann, a.coco_images, a.coco_exclude)
        print(f"COCO person replay: {len(replay)} images")
    gate_on = a.gate_prob > 0
    ds = Crops(train_seqs, (a.iters - step0) * a.accum * a.batch, (cw, ch), gate_on, replay, a.coco_replay, a.min_height)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, collate_fn=collate, drop_last=True,
                                     persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None)
    thrs = [float(v) for v in a.gate_thrs.split(",")]
    it = iter(dl)
    hist, t0 = [], time.time()
    print(f"training {a.iters - step0} iterations x {a.accum} x batch {a.batch} crops {cw}x{ch} ...", flush=True)
    for step in range(step0, a.iters):
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.iters)))
        for g in opt.param_groups:
            g["lr"] = lr
        use_gate = gate_on and step >= a.gate_start * a.iters and random.random() < a.gate_prob
        agg, npos = {"box": 0., "obj": 0., "cls": 0.}, 0
        for _ in range(a.accum):
            bt = next(it)
            x = bt["img"].to(dev, non_blocking=True).float() / 255.0
            jit_c = torch.empty(x.shape[0], 1, 1, 1, device=dev).uniform_(0.8, 1.2)
            jit_b = torch.empty(x.shape[0], 1, 1, 1, device=dev).uniform_(-0.08, 0.08)
            x = (x * jit_c + jit_b).clamp(0, 1)
            ql = q()
            gate = None
            if use_gate:
                xr = (bt["ref"].to(dev).float() / 255.0 * jit_c + jit_b).clamp(0, 1)
                gate = PixGate(gate_thresholds(scheme, random.choice(thrs)))
                with torch.no_grad():
                    P.forward([(w.detach(), b.detach(), ac) for w, b, ac in ql], scheme, xr, gate=gate)     # fills the reference
            ys = P.forward(ql, scheme, x, gate=gate)
            loss, parts, n = yolo_loss(ys, bt["real"], bt["ign"], anchors)
            (loss / a.accum).backward()
            for k in agg:
                agg[k] += parts[k] / a.accum
            npos += n
        torch.nn.utils.clip_grad_norm_(flat, 10.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        it_done[0] = step + 1
        hist.append({"iter": step + 1, **agg, "lr": lr, "gate": use_gate})
        if step == step0 + 4 and dev.type == "cuda":
            print(f"  peak GPU memory so far: {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB", flush=True)
        if (step + 1) % 25 == 0 or step == step0:
            el = time.time() - t0
            print(f"it {step + 1}/{a.iters}  box {agg['box']:.3f} obj {agg['obj']:.3f} cls {agg['cls']:.3f}  pos/iter {npos}  lr {lr:.2e}"
                  f"{'  [gate]' if use_gate else ''}  {el / (step + 1 - step0):.2f} s/it  eta {el / (step + 1 - step0) * (a.iters - step - 1) / 60:.0f} min", flush=True)
        if (step + 1) % a.val_every == 0 or step + 1 == a.iters:
            ap50 = validate(f"it {step + 1}")
            torch.save(snapshot({"opt": opt.state_dict()}), os.path.join(a.out, "last.pt"))
            if ap50 >= best:
                best = ap50
                torch.save(snapshot(), os.path.join(a.out, "best.pt"))
                print(f"  new best val AP50 {best:.1f} -> best.pt", flush=True)
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"))

    # ---- final test with the best weights (float weights stay in the checkpoint; quantisation is redone here)
    bp = os.path.join(a.out, "best.pt")
    if os.path.isfile(bp):
        b = torch.load(bp, map_location=dev)
        for p, c in zip(params, b["layers"]):
            p[0].data.copy_(c["w"]); p[1].data.copy_(c["b"])
    print("\n=== final test (best checkpoint, quantised int arithmetic) ===")
    with torch.no_grad():
        ql = q()
        for i, s in enumerate(val_seqs + test_seqs):
            st = a.val_stride if s in val_seqs else a.test_stride
            r = evaluate(s, ql, scheme, anchors, dev, st)
            print(f"{s.name:14s} dense           AP50 {r[0]:5.1f}  AP {r[1]:5.1f}  (every {st}th frame)", flush=True)
            for thr in (16, 32, 64):
                r = evaluate(s, ql, scheme, anchors, dev, gate_lsb=thr, max_frames=a.gate_frames)
                print(f"{s.name:14s} pixel gate {thr:3d} LSB AP50 {r[0]:5.1f}  AP {r[1]:5.1f}  (first {a.gate_frames} frames, refresh 30)", flush=True)
    print(f"\ncheckpoints and anchors in {a.out}: best.pt last.pt anchors.json calib_scales_person.json")


if __name__ == "__main__":
    main()
