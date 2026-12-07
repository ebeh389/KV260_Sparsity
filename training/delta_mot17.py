#!/usr/bin/env python3
"""
delta_mot17.py -- how much computation can temporal sparsity skip on real video, and what does it cost in accuracy?

Runs the (quantized) YOLOv3-tiny over MOT17 pedestrian videos with a REFERENCE delta network:
  for every convolution, the input is compared with the input the layer saw last time. Pixels whose value changed
  by more than THRESHOLD (counted in quantization steps, LSB) are "changed"; the layer's input is then updated only
  there (everywhere else it keeps the old value) and the convolution output is needed only where the 3x3
  neighbourhood contains a changed pixel. The network still computes everything densely here (this is a correctness
  and statistics tool, not a speed demo), but it COUNTS how many multiply-accumulates (MACs) a skipping
  implementation would have needed, and it scores the detections of the resulting approximate network.
  * threshold 0 is lossless: the output is identical to the dense network (checked at start-up).
  * larger thresholds skip more and may lose accuracy; small changes accumulate until they exceed the threshold.
  * thresholds are by default a percentage of each layer input's calibrated value range (--thr-unit range), so that
    different number formats and different layers are compared at the same relative strictness.
  * --tiles: changes are tracked per block of the layer's own pixels (what hardware would do): N = NxN block,
    HxW = rectangular block (1x8 = a horizontal run of 8 pixels, suits line-buffer hardware); 1 = per pixel (ideal bound);
    rN = a block covering NxN pixels of the INPUT image in every layer (deep layers have fewer pixels, so their blocks shrink).
  * --refresh K: every K frames the state is cleared and one full dense frame is run (bounds drift). Dense frames
    count as 0% saving.

Accuracy: COCO AP for the person class only against the MOT17 ground truth (pedestrian class, MOT's "distractor"
classes are ignored, as in the MOT benchmark). The model is the COCO-trained one -- nothing is trained on MOT17.
All numbers compare the delta network with the SAME quantized network run densely.

MOT17: download "Get all data (5.5 GB)" from https://motchallenge.net/data/MOT17/ and unzip. This script reads
    <mot-dir>/train/MOT17-XX-FRCNN/{img1/*.jpg, gt/gt.txt, seqinfo.ini}
(the three detector copies DPM/FRCNN/SDP hold identical images, so only one is used; the detections they come with
are not used). Calibration of the integer scales uses COCO images (--calib-dir), never MOT17 frames.

    python delta_mot17.py --mot-dir MOT17 --float-model yolov3_tiny_coco_01.h5 --calib-dir val500 \\
        --scheme int:8:8:16 --thresholds 0,1,2,4,6 --tiles 1,r32 --refresh 30

Quick test:  add  --seqs 09 --max-frames 100 --letterbox --min-height 24 --thresholds 0,2,6 --tiles 1,r32
Run it next to ptq_coco.py and eval_coco.py, in the folder with the yolov3_pytorch package (or pass --repo-dir).
"""
import argparse
import configparser
import csv
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout

import numpy as np

import eval_coco as E
import ptq_coco as P

# which tensor feeds convolution i (keys of the calibrated activation scales)
IN_KEY = {0: ("in", 0), 1: ("out", 0), 2: ("out", 1), 3: ("out", 2), 4: ("out", 3), 5: ("out", 4), 6: ("out", 5),
          7: ("out", 6), 8: ("out", 7), 9: ("out", 8), 10: ("out", 7), 11: ("concat", 0), 12: ("out", 11)}
IGNORE_CLASSES = {2, 7, 8, 12}          # MOT17 gt classes that are not "pedestrian" but must not count as false alarms


# ------------------------------------------------------------------------------------------------ MOT17 input
def find_sequences(mot_dir, detector, wanted):
    base = next((b for b in (os.path.join(mot_dir, "train"), os.path.join(mot_dir, "MOT17", "train")) if os.path.isdir(b)), None)
    if base is None:
        sys.exit(f"{mot_dir}/train not found. Unzip MOT17.zip so that {mot_dir}/train/MOT17-02-FRCNN/ exists.")
    seqs = []
    for d in sorted(os.listdir(base)):
        if d.startswith("MOT17-") and d.endswith("-" + detector):
            num = d.split("-")[1]
            if not wanted or num in wanted:
                seqs.append((num, os.path.join(base, d)))
    if not seqs:
        sys.exit(f"no MOT17-XX-{detector} sequences found in {base}")
    return seqs


def read_seq(path):
    cp = configparser.ConfigParser(); cp.read(os.path.join(path, "seqinfo.ini"))
    s = cp["Sequence"]
    return {"w": int(s["imWidth"]), "h": int(s["imHeight"]), "n": int(s["seqLength"]), "ext": s.get("imExt", ".jpg"),
            "fps": float(s.get("frameRate", 30)), "dir": s.get("imDir", "img1")}


def geometry(info, size, letterbox):
    """(content width, content height, pad x, pad y) of the image inside the size x size network input."""
    if not letterbox:
        return size, size, 0, 0
    s = size / max(info["w"], info["h"])
    nw, nh = max(1, round(info["w"] * s)), max(1, round(info["h"] * s))
    return nw, nh, (size - nw) // 2, (size - nh) // 2


def build_gt(seqs, infos, min_vis, size, letterbox, min_height):
    """COCO-format ground truth for the person class. Image id = 100000 * sequence_index + frame.
    Pedestrians shorter than min_height pixels AT THE NETWORK INPUT are marked 'ignore' (neither required nor penalised)."""
    images, anns, k = [], [], 1
    for si, (num, path) in enumerate(seqs):
        info = infos[num]
        sy = geometry(info, size, letterbox)[1] / info["h"]
        gt = np.loadtxt(os.path.join(path, "gt", "gt.txt"), delimiter=",", ndmin=2)
        for f in range(1, info["n"] + 1):
            images.append({"id": 100000 * si + f, "width": info["w"], "height": info["h"]})
        for fr, _, x, y, w, h, flag, cls, vis in gt[:, :9]:
            fr, cls = int(fr), int(cls)
            x1, y1 = max(x, 0.0), max(y, 0.0)
            x2, y2 = min(x + w, info["w"]), min(y + h, info["h"])
            if x2 - x1 <= 0 or y2 - y1 <= 0 or fr > info["n"]:
                continue
            tiny = (y2 - y1) * sy < min_height
            real = flag == 1 and cls == 1 and vis >= min_vis and not tiny
            ignore = flag == 0 or cls in IGNORE_CLASSES or (flag == 1 and cls == 1 and (vis < min_vis or tiny))
            if not (real or ignore):
                continue
            anns.append({"id": k, "image_id": 100000 * si + fr, "category_id": 1, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0 if real else 1})
            k += 1
    from pycocotools.coco import COCO
    c = COCO()
    c.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}
    with redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def load_frames(path, info, max_frames, size, letterbox=False):
    """All frames of a sequence as uint8 [N,3,size,size]: plain resize to the network input (as for COCO), or with
    letterbox keep the aspect ratio and pad with grey."""
    nw, nh, px, py = geometry(info, size, letterbox)
    from PIL import Image
    import torch
    n = min(info["n"], max_frames) if max_frames else info["n"]
    out = np.full((n, 3, size, size), 127, np.uint8)
    for f in range(1, n + 1):
        img = Image.open(os.path.join(path, info["dir"], f"{f:06d}{info['ext']}")).convert("RGB").resize((nw, nh))
        out[f - 1, :, py:py + nh, px:px + nw] = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(out)


# ------------------------------------------------------------------------------------------------ the delta gate
def parse_tile(spec):
    """'8' -> (8, 8, False); '1x8' -> (1, 8, False); 'r32' -> (32, 32, True): a block that covers 32x32 pixels of the
    INPUT image in every layer (so it is smaller, in the layer's own pixels, in the downsampled deep layers)."""
    t = str(spec).lower()
    rel = t.startswith("r")
    p = t.lstrip("r").split("x")
    th = int(p[0]); tw = int(p[1]) if len(p) > 1 else th
    if th < 1 or tw < 1:
        sys.exit(f"bad tile size '{spec}'")
    return th, tw, rel


class DeltaGate:
    """Per-convolution input gating with a counted MAC budget. See the module docstring."""

    def __init__(self, scheme, layers_q, thr, tile, size=416, content=None, unit="lsb"):
        self.unit = unit
        self.size = size
        self.content = content or (size, size, 0, 0)       # (w, h, pad x, pad y) of the real image inside the input
        self.scheme, self.layers_q, self.thr = scheme, layers_q, thr
        self.tile = parse_tile(tile)
        self.reset()
        self.frame_dens = np.ones(len(layers_q)); self.frame_macs = np.zeros(len(layers_q))

    def reset(self):
        self.prev = {}

    def lsb(self, i):
        s = self.scheme
        if s.kind == "fx":
            return 2.0 ** -(s.W - s.I)
        return s.act_scales[IN_KEY[i]] / (2 ** (s.A - 1) - 1)

    def limit(self, i):
        """Largest change of a value that still counts as 'unchanged'."""
        native = self.lsb(i)
        if self.unit == "lsb":                                   # threshold in quantization steps of this format
            return (self.thr + 0.5) * native
        if self.thr <= 0:                                        # exact: any change of at least one step counts
            return 0.5 * native
        return max(self.thr / 100.0 * self.scheme.act_scales[IN_KEY[i]], 0.5 * native)   # % of the layer input's range

    def __call__(self, i, t):
        import torch
        import torch.nn.functional as F
        w = self.layers_q[i][0]
        k, ic, oc = w.shape[-1], w.shape[1], w.shape[0]
        # only the real image counts (the grey letterbox padding never changes and is not work a design would have to do)
        H, W = t.shape[2:]
        cw, ch, px, py = self.content
        r0, r1 = int(py * H / self.size), min(H, int(np.ceil((py + ch) * H / self.size)))
        c0, c1 = int(px * W / self.size), min(W, int(np.ceil((px + cw) * W / self.size)))
        macs = k * k * ic * oc * (r1 - r0) * (c1 - c0)
        self.frame_macs[i] = macs
        if i not in self.prev:                                   # first frame / refresh: everything is computed
            self.prev[i] = t.clone()
            self.frame_dens[i] = 1.0
            return t
        changed = ((t - self.prev[i]).abs().amax(dim=1, keepdim=True) > self.limit(i)).float()
        changed = self._tiles(changed)
        t_eff = torch.where(changed > 0, t, self.prev[i])        # unchanged pixels keep their old value
        self.prev[i] = t_eff.clone()
        need = F.max_pool2d(changed, 3, 1, 1) if k == 3 else changed   # outputs whose neighbourhood changed
        need = self._tiles(need)
        self.frame_dens[i] = float(need[:, :, r0:r1, c0:c1].mean())
        return t_eff

    def _tiles(self, m):
        import torch.nn.functional as F
        th, tw, rel = self.tile
        H, W = m.shape[2:]
        if rel:                                                  # block defined in input-image pixels
            th, tw = max(1, round(th * H / self.size)), max(1, round(tw * W / self.size))
        if th == 1 and tw == 1:
            return m
        mt = F.max_pool2d(m, (th, tw), (th, tw), ceil_mode=True)
        return mt.repeat_interleave(th, 2).repeat_interleave(tw, 3)[:, :, :H, :W]

    def saving(self):
        done = float((self.frame_macs * self.frame_dens).sum())
        return 1.0 - done / float(self.frame_macs.sum())


# ------------------------------------------------------------------------------------------------ calibration cache
def get_scales(layers, a):
    def key2s(k): return f"{k[0]}:{k[1]}"
    def s2key(s): n, i = s.split(":"); return (n, int(i))
    if a.calib_cache and os.path.isfile(a.calib_cache):
        d = json.load(open(a.calib_cache))
        if d.get("method") == a.calib_method and d.get("n") == a.calib_images:
            print(f"calibration scales loaded from {a.calib_cache}")
            return {s2key(k): v for k, v in d["scales"].items()}
    pool = sorted(f for f in os.listdir(a.calib_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:a.calib_images]
    if len(pool) < 10:
        sys.exit(f"--calib-dir {a.calib_dir} has only {len(pool)} images; need at least 10 (COCO images, not MOT17 frames)")
    print(f"calibrating on {len(pool)} images from {a.calib_dir} ({a.calib_method}) ...")
    scales = P.calibrate(layers, [P.load_image(os.path.join(a.calib_dir, f), a.size) for f in pool], a.calib_method)
    if a.calib_cache:
        json.dump({"method": a.calib_method, "n": a.calib_images, "scales": {key2s(k): v for k, v in scales.items()}},
                  open(a.calib_cache, "w"), indent=1)
    return scales


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mot-dir", required=True, help="folder that contains train/MOT17-XX-FRCNN/")
    ap.add_argument("--float-model", default="./yolov3_tiny_coco_01.h5"); ap.add_argument("--repo-dir")
    ap.add_argument("--calib-dir", help="folder of COCO images for the integer scales (not needed for fx:* schemes)")
    ap.add_argument("--calib-images", type=int, default=200); ap.add_argument("--calib-method", choices=["max", "percentile"], default="percentile")
    ap.add_argument("--calib-cache", default="calib_scales.json")
    ap.add_argument("--scheme", default="int:8:8:16", help="number format of the network, e.g. int:8:8:16, fx:16:8, fx:20:9")
    ap.add_argument("--thr-unit", choices=["range", "lsb"], default="range",
                    help="unit of --thresholds: 'range' = percent of each layer input's calibrated range (comparable across number "
                         "formats and layers; needs --calib-dir), 'lsb' = quantization steps of the chosen format")
    ap.add_argument("--thresholds", default="0,1,2,4,6", help="delta thresholds in the unit of --thr-unit, comma separated")
    ap.add_argument("--tiles", default="1,2,4,8", help="tile sizes: N (NxN), HxW (e.g. 1x8), rN (N input pixels), 1 = per pixel; comma separated")
    ap.add_argument("--refresh", type=int, default=30, help="dense refresh every K frames (0 = never)")
    ap.add_argument("--detector", default="FRCNN"); ap.add_argument("--seqs", help="only these sequence numbers, e.g. 02,04")
    ap.add_argument("--static-seqs", default="02,04,09", help="sequences filmed with a fixed camera (reported separately)")
    ap.add_argument("--max-frames", type=int, help="only the first N frames of every sequence (quick test)")
    ap.add_argument("--min-vis", type=float, default=0.0, help="ground-truth pedestrians with visibility below this are ignored")
    ap.add_argument("--letterbox", action="store_true", help="keep the video's aspect ratio (grey padding) instead of squeezing it to a square")
    ap.add_argument("--min-height", type=float, default=0.0,
                    help="ignore pedestrians shorter than this many pixels at the network input (e.g. 24); they are too small for the network")
    ap.add_argument("--size", type=int, default=416, help="network input size, a multiple of 32 (e.g. 416, 608, 832)"); ap.add_argument("--threads", type=int)
    ap.add_argument("--obj-thresh", type=float, default=0.001); ap.add_argument("--min-score", type=float, default=0.005)
    ap.add_argument("--nms", type=float, default=0.45); ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--csv", default="delta_results.csv")
    a = ap.parse_args()

    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    wanted = [s.strip() for s in a.seqs.split(",")] if a.seqs else None
    seqs = find_sequences(a.mot_dir, a.detector, wanted)
    infos = {n: read_seq(p) for n, p in seqs}
    static = set(s.strip() for s in a.static_seqs.split(","))
    print("sequences: " + ", ".join(f"{n} ({infos[n]['w']}x{infos[n]['h']}, {infos[n]['n']} fr, {infos[n]['fps']:.0f} fps, "
                                    f"{'static' if n in static else 'moving'} camera)" for n, _ in seqs))
    gt = build_gt(seqs, infos, a.min_vis, a.size, a.letterbox, a.min_height)
    print(f"ground truth: {sum(1 for x in gt.dataset['annotations'] if not x['iscrowd'])} pedestrian boxes "
          f"(+{sum(1 for x in gt.dataset['annotations'] if x['iscrowd'])} ignore regions)")

    print("loading the model and folding batch-norm ...")
    _, layers = P.load_layers(a.float_model, a.repo_dir)
    fl = P.Scheme("float"); fl.prepare(layers)
    sc = P.Scheme(a.scheme)
    if sc.kind == "float":
        sys.exit("--scheme must be a quantized format (fx:W:I or int:A:W[:H]); the float network has no 'step' to count changes in")
    need_scales = sc.needs_calibration or a.thr_unit == "range"
    if need_scales and not a.calib_dir and not os.path.isfile(a.calib_cache):
        sys.exit("--calib-dir (a folder of COCO images) is needed for int:* schemes and for --thr-unit range")
    scales = get_scales(layers, a) if need_scales else None
    sc.prepare(layers, scales)

    thrs = [float(x) for x in a.thresholds.split(",")]
    tiles = [x.strip() for x in a.tiles.split(",") if x.strip()]
    for x in tiles:
        parse_tile(x)
    configs = [(t, ti) for ti in tiles for t in thrs]
    cat_ids = [1] * 80

    def detect(y0, y1, W, H, img_id, geom):
        boxes = np.array(E.decode_heads([y0[0].numpy(), y1[0].numpy()], a.obj_thresh), dtype=np.float32).reshape(-1, 7)
        boxes = boxes[boxes[:, 6] == 0]                          # person only
        nw, nh, px, py = geom
        if len(boxes) and (nw != a.size or nh != a.size):         # letterbox: network-input fractions -> fractions of the image
            boxes[:, 0] = (boxes[:, 0] * a.size - px) / nw; boxes[:, 1] = (boxes[:, 1] * a.size - py) / nh
            boxes[:, 2] = boxes[:, 2] * a.size / nw; boxes[:, 3] = boxes[:, 3] * a.size / nh
        return E.postprocess(boxes, W, H, img_id, cat_ids, a.min_score, a.nms, "per-class", a.max_det)

    # self-check: threshold 0 must reproduce the dense network exactly
    print("\nself-check: delta network with threshold 0 against the dense network ...")
    fr0 = load_frames(seqs[0][1], infos[seqs[0][0]], 6, a.size, a.letterbox)
    g = DeltaGate(sc, sc.qlayers, 0, "1", a.size, geometry(infos[seqs[0][0]], a.size, a.letterbox)); worst = 0.0
    with torch.no_grad():
        for f in fr0:
            x = f.float().unsqueeze(0) / 255.0
            d0, d1 = P.forward(sc.qlayers, sc, x)
            g0, g1 = P.forward(sc.qlayers, sc, x, gate=g)
            worst = max(worst, float((d0 - g0).abs().max()), float((d1 - g1).abs().max()))
    print(f"  max |difference| over {len(fr0)} frames = {worst:.3g}  ->  " + ("lossless, OK" if worst == 0 else "NOT identical (check!)"))

    names = ["float (dense)", "dense " + sc.spec] + [f"delta thr={t:g} tile={ti}" for t, ti in configs]
    results = {n: [] for n in names}
    saving = {c: {} for c in configs}                            # config -> seq -> list of per-frame savings
    dens_sum = {c: np.zeros(13) for c in configs}; dens_n = {c: 0 for c in configs}
    group = {}                                                   # image id -> 'static' / 'moving'
    t0 = time.time(); total = 0
    for si, (num, path) in enumerate(seqs):
        info = infos[num]
        frames = load_frames(path, info, a.max_frames, a.size, a.letterbox)
        geom = geometry(info, a.size, a.letterbox)
        n = len(frames)
        print(f"\nsequence {num}: {n} frames loaded ({time.time() - t0:.0f} s elapsed)")
        for f in range(1, n + 1):
            group[100000 * si + f] = "static" if num in static else "moving"
        gates = {c: DeltaGate(sc, sc.qlayers, c[0], c[1], a.size, geom, a.thr_unit) for c in configs}
        for c in configs:
            saving[c][num] = []
        with torch.no_grad():
            for fi in range(n):
                x = frames[fi].float().unsqueeze(0) / 255.0
                img_id = 100000 * si + fi + 1
                r0, r1 = P.forward(fl.qlayers, fl, x)
                results[names[0]] += detect(r0, r1, info["w"], info["h"], img_id, geom)
                d0, d1 = P.forward(sc.qlayers, sc, x)
                results[names[1]] += detect(d0, d1, info["w"], info["h"], img_id, geom)
                for c, nm in zip(configs, names[2:]):
                    g = gates[c]
                    if a.refresh and fi % a.refresh == 0:
                        g.reset()
                    y0, y1 = P.forward(sc.qlayers, sc, x, gate=g)
                    results[nm] += detect(y0, y1, info["w"], info["h"], img_id, geom)
                    saving[c][num].append(g.saving())
                    dens_sum[c] += g.frame_dens; dens_n[c] += 1
                total += 1
                if fi % 20 == 19:
                    el = time.time() - t0
                    print(f"  seq {num}: {fi + 1}/{n}  ({el / total:.2f} s/frame overall)", end="\r", flush=True)
        print()

    # ---- accuracy
    all_ids = [im["id"] for im in gt.dataset["images"] if im["id"] in group]
    subsets = {"all": all_ids, "static": [i for i in all_ids if group[i] == "static"], "moving": [i for i in all_ids if group[i] == "moving"]}
    stats = {}
    for nm in names:
        stats[nm] = {}
        for gname, ids in subsets.items():
            if not ids:
                continue
            with redirect_stdout(io.StringIO()):
                stats[nm][gname] = E.coco_stats(gt, results[nm], ids, nm, False)
    dense = stats["dense " + sc.spec]

    def sv(c, which):
        seqsel = [n for n, _ in seqs if which == "all" or (n in static) == (which == "static")]
        v = [x for n in seqsel for x in saving[c][n]]
        return 100 * float(np.mean(v)) if v else float("nan")

    print("\n================= ACCURACY of the baselines (person AP on MOT17, percent) =================")
    print(f"{'':28s}" + "".join(f"{g + ' AP50':>14s}" for g in subsets if g in dense))
    for nm in names[:2]:
        print(f"{nm:28s}" + "".join(f"{100 * stats[nm][g][1]:14.1f}" for g in subsets if g in stats[nm]))

    if stats[names[0]]["all"][1] < 0.05:
        print("\nWARNING: the float network itself scores AP50 below 5% here, so accuracy differences between the delta variants cannot be")
        print("  measured meaningfully. The pedestrians are probably too small at this input size. Try --letterbox, a larger --size")
        print("  (for example 608), and/or --min-height 24 so tiny pedestrians are ignored, and check the baseline row first.")
    print("\n================= TEMPORAL SPARSITY: MACs skipped vs accuracy =================")
    print(f"refresh every {a.refresh} frames; savings are the share of convolution MACs a skipping implementation would not execute;")
    print(f"thresholds: {'percent of each layer input range' if a.thr_unit == 'range' else 'quantization steps (LSB) of ' + sc.spec}; "
          f"dAP50 = AP50 - AP50 of the dense {sc.spec} network, on all sequences.\n")
    print(f"{'config':22s} {'saved all':>10s} {'static':>8s} {'moving':>8s} | {'AP':>6s} {'AP50':>6s} {'AR100':>6s} {'dAP50':>7s} | {'AP50 stat':>9s} {'AP50 mov':>9s}")
    rows = []
    for c, nm in zip(configs, names[2:]):
        s = stats[nm]["all"]
        line = (f"{nm.replace('delta ', ''):22s} {sv(c, 'all'):9.1f}% {sv(c, 'static'):7.1f}% {sv(c, 'moving'):7.1f}% | "
                f"{100 * s[0]:6.1f} {100 * s[1]:6.1f} {100 * s[8]:6.1f} {100 * (s[1] - dense['all'][1]):+7.2f} | "
                + "".join(f"{100 * stats[nm][g][1]:9.1f}" if g in stats[nm] else f"{'-':>9s}" for g in ("static", "moving")))
        print(line)
        rows.append([c[0], c[1], round(sv(c, "all"), 2), round(sv(c, "static"), 2), round(sv(c, "moving"), 2),
                     round(100 * s[0], 2), round(100 * s[1], 2), round(100 * s[8], 2), round(100 * (s[1] - dense["all"][1]), 3)])
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold_lsb", "tile", "saved_all_pct", "saved_static_pct", "saved_moving_pct", "AP", "AP50", "AR100", "dAP50"])
        w.writerows(rows)
    print(f"\nsaved to {a.csv}")

    print("\n================= per sequence: MACs skipped (%) =================")
    show = [c for c in configs if c[0] == 0] + [c for c in configs if c[0] == thrs[min(2, len(thrs) - 1)] and c[0] != 0]
    print(f"{'sequence':10s}{'camera':>8s}" + "".join(f"{'thr=%g t=%s' % c:>14s}" for c in show))
    for num, _ in seqs:
        print(f"{num:10s}{'static' if num in static else 'moving':>8s}" +
              "".join(f"{100 * float(np.mean(saving[c][num])):13.1f}%" for c in show))

    print("\n================= per layer: share of MACs still computed (%), by configuration =================")
    shown = configs if len(configs) <= 8 else [c for c in configs if c[0] in (0, thrs[min(1, len(thrs) - 1)], thrs[-1])]
    macs = gates[configs[0]].frame_macs                          # MACs per layer for one frame (same for every frame)
    print(f"{'layer':9s}{'MMACs':>8s}" + "".join(f"{'t%g/%s' % c:>9s}" for c in shown))
    for li, (nm, k, ic, oc, _) in enumerate(P.SPECS):
        print(f"{nm:9s}{macs[li] / 1e6:8.1f}" + "".join(f"{100 * dens_sum[c][li] / max(dens_n[c], 1):9.1f}" for c in shown))
    print("(column heading t<threshold>/<tile>)")
    print("\nNote: counted MACs exclude pooling/upsampling, any overhead of the change detection itself, and the letterbox padding.")


if __name__ == "__main__":
    main()
