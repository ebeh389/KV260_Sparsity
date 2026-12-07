#!/usr/bin/env python3
"""
delta_hw.py -- the two measurements for the hardware design (v4 on the KV260), person class only, MOT17 static cameras.

It is delta_mot17.py adapted to the real network input and the real engine:
  * input 1280x736 (1920x1080 letterboxed to 1280x720 + 8 grey rows top and bottom), number format int:10:8:16, threshold 8 LSB,
    refresh every 30 frames (all defaults below);
  * tiles: '1' = per pixel (ideal bound), 'r32' = changes tracked per 32x32 block of the input image,
    'r32+e' = the same, and the WORK is executed in the engine's real tiles (the R x Wt tile of every layer, taken from net_def.h's
    pick_tile: 16x16 in c0-c4, 14x14 in c5/c6/c8, 16x6 for c7 ...): a tile is skipped only if no pixel in it needs recomputing;
  * MACs and latency are counted over the WHOLE 1280x736 map (the hardware computes the grey rows too, and skips them when unchanged);
  * "estimated latency" = per-layer times measured on the board (v4: 274.4 ms total) x the share of tiles still executed.
    It assumes the time of a layer is proportional to its executed tiles, and ignores the cost of the change detection itself.

MEASUREMENT 1 (accuracy): the block "ACCURACY of the baselines" -- person AP of the float model and of the dense int:10:8:16 model.
MEASUREMENT 2 (saving):   the block "TEMPORAL SPARSITY" -- MACs skipped and estimated latency per configuration, per layer and per sequence.

    python delta_hw.py --mot-dir MOT17 --float-model yolov3_tiny_coco_01.h5 --calib-dir val500
Quick test:  add  --seqs 09 --max-frames 60
Run it next to ptq_coco.py, eval_coco.py and delta_mot17.py, in the folder with the yolov3_pytorch package (or pass --repo-dir).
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
# hardware description of the 13 convolutions (from net_def.h): (type 3 = 3x3 / 1 = 1x1, input groups, output groups, pool, shift of the input size)
ENGINE = [(3, 1, 2, 1, 0), (3, 2, 4, 1, 1), (3, 4, 8, 1, 2), (3, 8, 16, 1, 3), (3, 16, 32, 0, 4), (3, 32, 64, 0, 5), (3, 64, 128, 0, 5),
          (1, 128, 32, 0, 5), (3, 32, 64, 0, 5), (1, 64, 32, 0, 5), (1, 32, 16, 0, 5), (3, 48, 32, 0, 4), (1, 32, 32, 0, 4)]
# time of every convolution on the board (ms, v4 bitstream at 166.7 MHz, from yolo_board --per-op); the rest of the 274.38 ms (pools, upsample) is fixed
# per-layer board times (ms), v4 bitstream, person-only network (24-channel heads: head1 0.92, head2 1.44; the COCO network had 4.22 and 7.81); sum + fixed = 264.7 ms
V4_MS = [31.47, 21.88, 17.95, 16.14, 15.40, 16.38, 65.25, 9.77, 16.37, 0.92, 1.14, 45.79, 1.44]
V4_FIXED_MS = 1.53 + 2.27 + 1.01
C3_IN_WORDS, C3_MAX_OCG, C1_IN_B, C1_OUT_B = 16384, 32, 4096, 2048


def pick_tile(i, H, W):
    """Port of pick_tile() in net_def.h: the largest R x Wt tile (each <= 16) the engine buffers can hold for convolution i."""
    typ, icg, ocg, pool, _ = ENGINE[i]
    chunk = min(ocg, C3_MAX_OCG) if typ == 3 else ocg
    best, R, Wt = -1, 1, 1
    for r in range(min(H, 16), 0, -1):
        if pool and r % 2:
            continue
        for w in range(min(W, 16), 0, -1):
            if pool and w % 2:
                continue
            if typ == 3:
                ok = icg * (r + 2) * (w + 2) <= C3_IN_WORDS
            else:
                tr = (r * w + 2) // 3
                ok = icg * tr <= C1_IN_B and chunk * tr <= C1_OUT_B
            if ok and r * w > best:
                best, R, Wt = r * w, r, w
    return R, Wt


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


def geometry(info, net, letterbox):
    """(content width, content height, pad x, pad y) of the image inside the network input net = (height, width)."""
    SH, SW = net
    if not letterbox:
        return SW, SH, 0, 0
    s = min(SW / info["w"], SH / info["h"])
    nw, nh = max(1, round(info["w"] * s)), max(1, round(info["h"] * s))
    return nw, nh, (SW - nw) // 2, (SH - nh) // 2


def build_gt(seqs, infos, min_vis, net, letterbox, min_height):
    """COCO-format ground truth for the person class. Image id = 100000 * sequence_index + frame.
    Pedestrians shorter than min_height pixels AT THE NETWORK INPUT are marked 'ignore' (neither required nor penalised)."""
    images, anns, k = [], [], 1
    for si, (num, path) in enumerate(seqs):
        info = infos[num]
        sy = geometry(info, net, letterbox)[1] / info["h"]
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


def load_frames(path, info, max_frames, net, letterbox=False):
    """All frames of a sequence as uint8 [N,3,size,size]: plain resize to the network input (as for COCO), or with
    letterbox keep the aspect ratio and pad with grey."""
    nw, nh, px, py = geometry(info, net, letterbox)
    from PIL import Image
    import torch
    n = min(info["n"], max_frames) if max_frames else info["n"]
    out = np.full((n, 3, net[0], net[1]), 127, np.uint8)
    for f in range(1, n + 1):
        img = Image.open(os.path.join(path, info["dir"], f"{f:06d}{info['ext']}")).convert("RGB").resize((nw, nh))
        out[f - 1, :, py:py + nh, px:px + nw] = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(out)


# ------------------------------------------------------------------------------------------------ the delta gate
def parse_tile(spec):
    """'8' -> (8, 8, False); '1x8' -> (1, 8, False); 'r32' -> (32, 32, True): a block that covers 32x32 pixels of the
    INPUT image in every layer (so it is smaller, in the layer's own pixels, in the downsampled deep layers)."""
    t = str(spec).lower()
    k = 1                                                        # changed pixels needed in a block before the block counts as changed
    if ":k" in t:
        t, kk = t.split(":k"); k = max(1, int(kk))
    eng = t.endswith("+e")                                       # work is executed in the engine's real tiles
    t = t[:-2] if eng else t
    rel = t.startswith("r")
    p = t.lstrip("r").split("x")
    th = int(p[0]); tw = int(p[1]) if len(p) > 1 else th
    if th < 1 or tw < 1:
        sys.exit(f"bad tile size '{spec}'")
    return th, tw, rel, eng, k


class DeltaGate:
    """Per-convolution input gating with a counted MAC budget. See the module docstring."""

    def __init__(self, scheme, layers_q, thr, tile, net=(736, 1280), content=None, unit="lsb"):
        self.unit = unit
        self.net = net                                       # (height, width) of the network input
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
        # the whole map counts: the hardware computes (or skips) the grey letterbox rows like everything else
        H, W = t.shape[2:]
        macs = k * k * ic * oc * H * W
        self.frame_macs[i] = macs
        if i not in self.prev:                                   # first frame / refresh: everything is computed
            self.prev[i] = t.clone()
            self.frame_dens[i] = 1.0
            return t
        changed = ((t - self.prev[i]).abs().amax(dim=1, keepdim=True) > self.limit(i)).float()
        changed = self._blocks(changed)
        t_eff = torch.where(changed > 0, t, self.prev[i])        # unchanged pixels keep their old value
        self.prev[i] = t_eff.clone()
        need = F.max_pool2d(changed, 3, 1, 1) if k == 3 else changed   # outputs whose neighbourhood changed
        need = self._tiles(need)
        if self.tile[3]:                                         # execute in the engine's real tiles
            R, Wt = pick_tile(i, H, W)
            need = self._round(need, R, Wt)
        self.frame_dens[i] = float(need.mean())
        return t_eff

    @staticmethod
    def _round(m, th, tw):
        """Mark every th x tw tile of the mask that contains a set pixel (tiles start at 0, as the engine's tile grid does)."""
        import torch.nn.functional as F
        H, W = m.shape[2:]
        if th == 1 and tw == 1:
            return m
        mt = F.max_pool2d(m, (th, tw), (th, tw), ceil_mode=True)
        return mt.repeat_interleave(th, 2).repeat_interleave(tw, 3)[:, :, :H, :W]

    def _blocks(self, m):
        """Change decision per block: a block is 'changed' if at least K of its pixels changed (K = 1: any pixel)."""
        import torch.nn.functional as F
        th, tw, rel, _, k = self.tile
        H, W = m.shape[2:]
        if rel:
            th, tw = max(1, round(th * H / self.net[0])), max(1, round(tw * W / self.net[1]))
        if k <= 1 or th * tw == 1:
            return self._round(m, th, tw)
        cnt = F.avg_pool2d(m, (th, tw), (th, tw), ceil_mode=True, divisor_override=1)    # changed pixels per block
        blk = (cnt >= k).float()
        return blk.repeat_interleave(th, 2).repeat_interleave(tw, 3)[:, :, :H, :W]

    def _tiles(self, m):
        th, tw, rel, _, _ = self.tile
        H, W = m.shape[2:]
        if rel:                                                  # block defined in input-image pixels
            th, tw = max(1, round(th * H / self.net[0])), max(1, round(tw * W / self.net[1]))
        return self._round(m, th, tw)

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
    scales = P.calibrate(layers, [P.load_image(os.path.join(a.calib_dir, f), a.calib_size) for f in pool], a.calib_method)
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
    ap.add_argument("--scheme", default="int:10:8:16", help="number format of the network, e.g. int:8:8:16, fx:16:8, fx:20:9")
    ap.add_argument("--thr-unit", choices=["range", "lsb"], default="lsb",
                    help="unit of --thresholds: 'range' = percent of each layer input's calibrated range (comparable across number "
                         "formats and layers; needs --calib-dir), 'lsb' = quantization steps of the chosen format")
    ap.add_argument("--thresholds", default="8", help="delta thresholds in the unit of --thr-unit, comma separated")
    ap.add_argument("--tiles", default="1,r32,r32+e", help="tile sizes: N (NxN), HxW (e.g. 1x8), rN (N input pixels), 1 = per pixel; comma separated")
    ap.add_argument("--refresh", type=int, default=30, help="dense refresh every K frames (0 = never)")
    ap.add_argument("--detector", default="FRCNN"); ap.add_argument("--seqs", default="02,04,09", help="sequence numbers to run (default: the three static-camera sequences)")
    ap.add_argument("--static-seqs", default="02,04,09", help="sequences filmed with a fixed camera (reported separately)")
    ap.add_argument("--max-frames", type=int, help="only the first N frames of every sequence (quick test)")
    ap.add_argument("--min-vis", type=float, default=0.0, help="ground-truth pedestrians with visibility below this are ignored")
    ap.add_argument("--no-letterbox", action="store_true", help="squeeze the video to the input size instead of keeping its aspect ratio (not what the board does)")
    ap.add_argument("--min-height", type=float, default=24.0,
                    help="ignore pedestrians shorter than this many pixels at the network input (e.g. 24); they are too small for the network")
    ap.add_argument("--input", default="1280x736", help="network input WIDTHxHEIGHT, multiples of 32 (the board runs 1280x736)")
    ap.add_argument("--calib-size", type=int, default=416, help="square size of the COCO images used for calibration")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--obj-thresh", type=float, default=0.001); ap.add_argument("--min-score", type=float, default=0.005)
    ap.add_argument("--nms", type=float, default=0.45); ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--csv", default="delta_hw_results.csv")
    a = ap.parse_args()
    a.letterbox = not a.no_letterbox
    try:
        iw, ih = (int(v) for v in a.input.lower().split("x"))
    except ValueError:
        sys.exit("--input must look like 1280x736")
    if iw % 32 or ih % 32:
        sys.exit("--input: width and height must be multiples of 32")
    a.net = (ih, iw)

    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    wanted = [s.strip() for s in a.seqs.split(",")] if a.seqs else None
    seqs = find_sequences(a.mot_dir, a.detector, wanted)
    infos = {n: read_seq(p) for n, p in seqs}
    static = set(s.strip() for s in a.static_seqs.split(","))
    print("sequences: " + ", ".join(f"{n} ({infos[n]['w']}x{infos[n]['h']}, {infos[n]['n']} fr, {infos[n]['fps']:.0f} fps, "
                                    f"{'static' if n in static else 'moving'} camera)" for n, _ in seqs))
    gt = build_gt(seqs, infos, a.min_vis, a.net, a.letterbox, a.min_height)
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
        SH, SW = a.net
        if len(boxes) and (nw != SW or nh != SH):                # letterbox: network-input fractions -> fractions of the image
            boxes[:, 0] = (boxes[:, 0] * SW - px) / nw; boxes[:, 1] = (boxes[:, 1] * SH - py) / nh
            boxes[:, 2] = boxes[:, 2] * SW / nw; boxes[:, 3] = boxes[:, 3] * SH / nh
        return E.postprocess(boxes, W, H, img_id, cat_ids, a.min_score, a.nms, "per-class", a.max_det)

    # self-check: threshold 0 must reproduce the dense network exactly
    print("\nself-check: delta network with threshold 0 against the dense network ...")
    fr0 = load_frames(seqs[0][1], infos[seqs[0][0]], 6, a.net, a.letterbox)
    g = DeltaGate(sc, sc.qlayers, 0, "1", a.net, None, a.thr_unit); worst = 0.0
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
        frames = load_frames(path, info, a.max_frames, a.net, a.letterbox)
        geom = geometry(info, a.net, a.letterbox)
        n = len(frames)
        print(f"\nsequence {num}: {n} frames loaded ({time.time() - t0:.0f} s elapsed)")
        for f in range(1, n + 1):
            group[100000 * si + f] = "static" if num in static else "moving"
        gates = {c: DeltaGate(sc, sc.qlayers, c[0], c[1], a.net, None, a.thr_unit) for c in configs}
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
                     round(100 * s[0], 2), round(100 * s[1], 2), round(100 * s[8], 2), round(100 * (s[1] - dense["all"][1]), 3), ""])
    dense_ms = sum(V4_MS) + V4_FIXED_MS
    print(f"\n================= ESTIMATED LATENCY on the board (v4: dense = {dense_ms:.1f} ms) =================")
    print("per-layer board time x share of tiles still executed (frames of the run, dense refresh frames included); "
          "pools/upsample unchanged; change detection not counted")
    print(f"{'config':22s} {'est. ms':>9s} {'speed-up':>9s} {'ms saved':>9s}   share of tiles executed in c0-c4 / c5-c8 / heads+c10+c11")
    lat = {}
    for c, nm in zip(configs, names[2:]):
        d = dens_sum[c] / max(dens_n[c], 1)
        ms = V4_FIXED_MS + sum(t * x for t, x in zip(V4_MS, d))
        lat[c] = ms
        early = sum(V4_MS[i] * d[i] for i in range(5)) / sum(V4_MS[:5])
        mid = sum(V4_MS[i] * d[i] for i in range(5, 9)) / sum(V4_MS[5:9])
        late = sum(V4_MS[i] * d[i] for i in range(9, 13)) / sum(V4_MS[9:13])
        print(f"{nm.replace('delta ', ''):22s} {ms:9.1f} {dense_ms / ms:8.2f}x {dense_ms - ms:9.1f}   {100 * early:5.1f}% / {100 * mid:5.1f}% / {100 * late:5.1f}%")
    for row, c in zip(rows, configs):
        row[-1] = round(lat[c], 2)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold_lsb", "tile", "saved_all_pct", "saved_static_pct", "saved_moving_pct", "AP", "AP50", "AR100", "dAP50", "est_ms"])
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
