#!/usr/bin/env python3
"""
ptq_coco.py -- post-training quantization study of YOLOv3-tiny on COCO, on the PC.

It answers: "what does each number format cost in accuracy?"  Several formats are simulated ("fake quantization":
values are rounded to the format's grid and clipped to its range, the arithmetic itself runs in float32) and each is
scored with COCO AP on the same images and with the same post-processing as eval_coco.py.

Formats (--schemes, comma separated):
    float                 the float network, re-implemented here and checked against the repo's own model
    fx:W:I                fixed point like the FPGA's ap_fixed<W,I>: data, weights and biases on a grid of
                          2^-(W-I), clipped to +-2^(I-1).   fx:20:9 is the current FPGA format.
    int:A:W               integer quantization: activations A bits (per-tensor scale from calibration),
                          weights W bits (per-output-channel scale). int:8:8 is the usual "int8".
    int:A:W:H             same, but the two detection-head outputs use H bits (e.g. int:8:8:16)
Default: float,fx:20:9,fx:16:8,fx:12:6,int:8:8,int:8:8:16,int:6:8

Calibration (int:* only) uses images from --images-dir that are NOT in --list, so the scale factors are never
fitted on the images being scored.

    python ptq_coco.py --ann instances_val2017.json --list list500.txt --images-dir val2017 \\
                       --float-model yolov3_tiny_coco_01.h5 --calib-images 200

Run it from the folder that contains the yolov3_pytorch package (or pass --repo-dir), next to eval_coco.py.
Needs: torch, numpy, pillow, pycocotools.

What is and is not simulated:
  * Rounding and clipping of every layer's input/output, the weights and the biases ARE modelled.
  * Accumulation is float32 (the FPGA uses a 32-bit fixed-point accumulator, wide enough that it behaves almost
    like exact); expect tiny differences from the real hardware. The fx:20:9 row should land within ~0.1 AP of the
    FPGA result in the report (12.1 AP) -- this is the check that the simulation is trustworthy.
  * Max-pool and nearest-neighbour upsample do not change values, so they need no requantization. The concat of the
    two feature maps is requantized to its own calibrated scale (real hardware would rescale the two inputs).
  * Leaky ReLU slope: 0.1 in float; 205/2048 in the quantized formats (what the FPGA implements).
"""
import argparse
import csv
import io
import os
import sys
import time
from contextlib import redirect_stdout

import numpy as np

import eval_coco as E

SLOPE_FLOAT = 0.1
SLOPE_HW = 205.0 / 2048.0

# (name, K, in, out, act) -- same order as netref.py / export_binary.py
SPECS = [("conv0", 3, 3, 16, 1), ("conv2", 3, 16, 32, 1), ("conv4", 3, 32, 64, 1), ("conv6", 3, 64, 128, 1),
         ("conv8", 3, 128, 256, 1), ("conv10", 3, 256, 512, 1), ("conv12", 3, 512, 1024, 1),
         ("conv13", 1, 1024, 256, 1), ("conv14", 3, 256, 512, 1), ("conv15", 1, 512, 255, 0),
         ("conv17", 1, 256, 128, 1), ("conv19", 3, 384, 256, 1), ("conv20", 1, 256, 255, 0)]
HEAD_LAYERS = (9, 12)          # indices of conv15 (head0) and conv20 (head1) in SPECS


# ------------------------------------------------------------------------------------------------ model loading
def load_layers(checkpoint, repo_dir):
    """Loads the repo model, folds BN into the convs (as export_binary.py does) and returns
    (model, [ {name, act, w, b} ... ]) with float32 torch tensors."""
    import torch
    Yolov3Tiny, root = E.load_model_class(repo_dir)
    ckpt = next((c for c in (checkpoint, os.path.join(root, checkpoint), os.path.join(os.path.dirname(root), checkpoint))
                 if os.path.isfile(c)), None)
    if ckpt is None:
        sys.exit(f"checkpoint not found: {checkpoint}\n  give its full path with --float-model")
    model = Yolov3Tiny(num_classes=80)
    try:
        state = torch.load(ckpt, map_location="cpu")
    except Exception:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    registry = [("conv0", model.backbone.layers[0], True), ("conv2", model.backbone.layers[2], True),
                ("conv4", model.backbone.layers[4], True), ("conv6", model.backbone.layers[6], True),
                ("conv8", model.backbone.layers[8], True), ("conv10", model.backbone.layers[10], True),
                ("conv12", model.backbone.layers[12], True), ("conv13", model.backbone.layers[13], True),
                ("conv14", model.yolo_0_pre[0], True), ("conv15", model.yolo_0_pre[1], False),
                ("conv17", model.up_1[0], True), ("conv19", model.yolo_1_pre[0], True),
                ("conv20", model.yolo_1_pre[1], False)]
    layers = []
    for name, m, is_convbn in registry:
        if is_convbn:
            conv, bn = m.conv, m.bn
            w = conv.weight.clone()
            b = torch.zeros(conv.out_channels) if conv.bias is None else conv.bias.clone()
            std = torch.sqrt(bn.running_var + bn.eps)
            w = w * (bn.weight / std).reshape(-1, 1, 1, 1)
            b = bn.bias + (b - bn.running_mean) * (bn.weight / std)
        else:
            w, b = m.weight, m.bias
        layers.append({"name": name, "act": 1 if is_convbn else 0,
                       "w": w.detach().float().contiguous(), "b": b.detach().float().contiguous()})
    for L, spec in zip(layers, SPECS):
        assert L["name"] == spec[0] and tuple(L["w"].shape) == (spec[3], spec[2], spec[1], spec[1]), \
            f"{L['name']}: unexpected weight shape {tuple(L['w'].shape)}"
    return model, layers


# ------------------------------------------------------------------------------------------------ quantizers
def fx_quant(x, W, I):
    """ap_fixed<W,I,AP_RND,AP_SAT>: I integer bits including the sign, so W-I fractional bits
    (20,9 -> 11 fractional bits, step 1/2048, range +-256), round half up, saturate."""
    import torch
    F = W - I
    s = float(2 ** F)
    lo, hi = -(2 ** (W - 1)), 2 ** (W - 1) - 1
    return torch.clamp(torch.floor(x * s + 0.5), lo, hi) / s


def int_quant(x, scale, bits):
    """symmetric signed integer fake-quant; scale broadcastable to x (value per integer step)."""
    import torch
    qmax = 2 ** (bits - 1) - 1
    return torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale


class Scheme:
    def __init__(self, spec):
        self.spec = spec
        p = spec.split(":")
        self.kind = p[0]
        if self.kind == "float":
            self.slope = SLOPE_FLOAT
        elif self.kind == "fx":
            self.W, self.I = int(p[1]), int(p[2]); self.slope = SLOPE_HW
        elif self.kind == "int":
            self.A, self.Wb = int(p[1]), int(p[2]); self.H = int(p[3]) if len(p) > 3 else self.A
            self.slope = SLOPE_HW
        else:
            sys.exit(f"unknown scheme '{spec}' (use float, fx:W:I, int:A:W or int:A:W:H)")
        self.prepared = False

    @property
    def needs_calibration(self):
        return self.kind == "int"

    # ---- weights, prepared once
    def prepare(self, layers, act_scales=None):
        import torch
        self.qlayers, self.wsat = [], []
        for i, L in enumerate(layers):
            w, b = L["w"], L["b"]
            if self.kind == "float":
                qw, qb = w, b
            elif self.kind == "fx":
                qw, qb = fx_quant(w, self.W, self.I), fx_quant(b, self.W, self.I)
            else:
                qmax = 2 ** (self.Wb - 1) - 1
                ws = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / qmax
                qw = int_quant(w, ws, self.Wb)
                qb = b                                    # bias is kept at full precision (int32 in real hardware)
            self.qlayers.append((qw, qb, L["act"]))
        self.act_scales = act_scales
        self.prepared = True

    # ---- activations
    def q_act(self, x, key, is_head=False):
        if self.kind == "float":
            return x
        if self.kind == "fx":
            return fx_quant(x, self.W, self.I)
        bits = self.H if is_head else self.A
        return int_quant(x, self.act_scales[key] / (2 ** (bits - 1) - 1), bits)


def forward(layers_q, scheme, x, record=None, gate=None):
    """Whole network. layers_q: list of (w, b, act). Returns (head0, head1). If record is a dict, per-tensor
    absolute-value statistics (max, 99.99th percentile) of the float tensors are stored in it (for calibration).
    gate(i, t) -> t', if given, is applied to the (already quantized) input of convolution i (used by delta_mot17.py)."""
    import torch
    import torch.nn.functional as F
    slope = scheme.slope

    def stat(key, t):
        if record is not None:
            a = t.abs().reshape(-1)
            k = max(1, int(a.numel() * 0.9999))
            record.setdefault(key, []).append((float(a.max()), float(a.kthvalue(k).values)))

    def cv(i, t):
        w, b, act = layers_q[i]
        t = scheme.q_act(t, ("in", i), False) if i == 0 else t
        if gate is not None:
            t = gate(i, t)
        y = F.conv2d(t, w, b, padding=w.shape[-1] // 2)
        if act and getattr(scheme, "hw_leaky", False):
            # hardware order: the accumulator is saturated/rounded to 10 bit FIRST, then the integer leaky ReLU is applied (and rounded again)
            y = scheme.q_act(y, ("out", i), is_head=False)
            y = torch.where(y >= 0, y, y * slope)
            return scheme.q_act(y, ("out", i), is_head=False)
        if act:
            y = torch.where(y >= 0, y, y * slope)
        stat(("out", i), y)
        return scheme.q_act(y, ("out", i), is_head=(i in HEAD_LAYERS))

    def pool2(t): return F.max_pool2d(t, 2, 2)
    def pool_s1(t): return F.max_pool2d(F.pad(t, (0, 1, 0, 1), mode="replicate"), 2, 1)

    stat(("in", 0), x)
    s0 = cv(0, x); s1 = pool2(s0)
    s2 = cv(1, s1); s3 = pool2(s2)
    s4 = cv(2, s3); s5 = pool2(s4)
    s6 = cv(3, s5); s7 = pool2(s6)
    s8 = cv(4, s7); s9 = pool2(s8)
    s10 = cv(5, s9); s11 = pool_s1(s10)
    s12 = cv(6, s11)
    s13 = cv(7, s12)
    s14 = cv(8, s13)
    s15 = cv(9, s14)                                   # head0
    s16 = cv(10, s13)
    s17 = F.interpolate(s16, scale_factor=2, mode="nearest")
    s18 = torch.cat([s17, s8], dim=1)
    stat(("concat", 0), s18)
    s18 = scheme.q_act(s18, ("concat", 0), False)
    s19 = cv(11, s18)
    s20 = cv(12, s19)                                  # head1
    return s15, s20


# ------------------------------------------------------------------------------------------------ calibration
def calibrate(layers, imgs, method):
    """Runs the float network on the calibration images and returns {tensor key: max-abs value to map to the
    top integer} for every quantized tensor."""
    import torch
    fs = Scheme("float"); fs.prepare(layers)
    rec = {}
    with torch.no_grad():
        for x in imgs:
            forward(fs.qlayers, fs, x, record=rec)
    out = {}
    for k, v in rec.items():
        mx = max(a for a, _ in v); pc = float(np.mean([b for _, b in v]))
        out[k] = max(pc if method == "percentile" else mx, 1e-6)
    return out


def load_image(path, size):
    from PIL import Image
    import torch
    img = Image.open(path).convert("RGB").resize((size, size))
    return torch.from_numpy(np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True); ap.add_argument("--list", required=True)
    ap.add_argument("--images-dir", required=True, help="folder with the COCO images (the eval list AND calibration images)")
    ap.add_argument("--float-model", default="./yolov3_tiny_coco_01.h5")
    ap.add_argument("--repo-dir")
    ap.add_argument("--schemes", default="float,fx:20:9,fx:16:8,fx:12:6,int:8:8,int:8:8:16,int:6:8")
    ap.add_argument("--calib-images", type=int, default=200, help="number of calibration images (not in --list)")
    ap.add_argument("--calib-method", choices=["max", "percentile"], default="percentile",
                    help="activation range: absolute maximum, or the 99.99th percentile (clips rare outliers; usually better)")
    ap.add_argument("--max-images", type=int, help="only use the first N images of --list (quick test)")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--size", type=int, default=416)
    ap.add_argument("--obj-thresh", type=float, default=0.001); ap.add_argument("--min-score", type=float, default=0.005)
    ap.add_argument("--nms", type=float, default=0.45); ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--csv", default="ptq_results.csv")
    a = ap.parse_args()

    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    from pycocotools.coco import COCO
    with redirect_stdout(io.StringIO()):
        coco = COCO(a.ann)
    cat_ids, _ = E.class_map(coco)

    paths = E.read_list(a.list)
    if a.max_images:
        paths = paths[:a.max_images]
    ids = [E.image_id_of(p) for p in paths]
    usable = [i for i, im in enumerate(ids) if im is not None and im in coco.imgs]
    img_ids = [ids[i] for i in usable]
    names = [os.path.basename(p) for p in paths]
    for n in names[:1]:
        if not os.path.isfile(os.path.join(a.images_dir, n)):
            sys.exit(f"{os.path.join(a.images_dir, n)} not found; check --images-dir")

    print("loading the model and folding batch-norm ...")
    model, layers = load_layers(a.float_model, a.repo_dir)

    # ---- check that this script's re-implementation of the network equals the repo's model
    x0 = load_image(os.path.join(a.images_dir, names[0]), a.size)
    fs = Scheme("float"); fs.prepare(layers)
    with torch.no_grad():
        r0, r1 = model.forward_yolo(model.backbone(x0))
        m0, m1 = forward(fs.qlayers, fs, x0)
    d = max(float((r0 - m0).abs().max()), float((r1 - m1).abs().max()))
    ref = max(float(r0.abs().max()), float(r1.abs().max()))
    print(f"check: re-implemented float network vs the repo's model: max |difference| = {d:.2e} (outputs up to {ref:.1f})")
    if d > 1e-2 * max(ref, 1.0):
        sys.exit("the re-implementation does not match the repo's model -- stopping (layer order or folding differs)")

    schemes = [Scheme(s.strip()) for s in a.schemes.split(",") if s.strip()]
    act_scales = None
    if any(s.needs_calibration for s in schemes):
        eval_names = set(os.path.basename(p) for p in E.read_list(a.list))
        pool = sorted(f for f in os.listdir(a.images_dir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png")) and f not in eval_names)
        if len(pool) < 10:
            sys.exit(f"only {len(pool)} images in {a.images_dir} are outside --list; calibration needs more "
                     f"(point --images-dir at the full val2017, or use --calib-images with fewer)")
        calib = pool[:a.calib_images]
        print(f"calibrating on {len(calib)} images that are not in the evaluation list ({a.calib_method}) ...")
        act_scales = calibrate(layers, [load_image(os.path.join(a.images_dir, f), a.size) for f in calib], a.calib_method)
    for s in schemes:
        s.prepare(layers, act_scales)

    cands = {s.spec: {} for s in schemes}
    t_start = time.time()
    with torch.no_grad():
        for n, i in enumerate(usable):
            x = load_image(os.path.join(a.images_dir, names[i]), a.size)
            for s in schemes:
                y0, y1 = forward(s.qlayers, s, x)
                boxes = E.decode_heads([y0[0].numpy(), y1[0].numpy()], a.obj_thresh)
                cands[s.spec][i] = np.array(boxes, dtype=np.float32).reshape(-1, 7)
            if (n + 1) % 10 == 0:
                el = time.time() - t_start
                print(f"  {n + 1}/{len(usable)} images  ({el / (n + 1):.2f} s/image, about {el / (n + 1) * (len(usable) - n - 1) / 60:.0f} min left)",
                      end="\r", flush=True)
    print()

    stats = {}
    for s in schemes:
        res = []
        for i in usable:
            im = coco.imgs[ids[i]]
            res += E.postprocess(cands[s.spec].get(i, np.zeros((0, 7))), im["width"], im["height"], ids[i], cat_ids,
                                 a.min_score, a.nms, "per-class", a.max_det)
        stats[s.spec] = E.coco_stats(coco, res, img_ids, s.spec, False)

    base = stats.get("float")
    pick = lambda v: [v[0], v[1], v[2], v[3], v[4], v[5], v[8]]
    cols = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR100"]
    print(f"\n=========== ACCURACY by number format ({len(img_ids)} COCO images, percent) ===========")
    print(f"{'format':14s}" + "".join(f"{c:>8s}" for c in cols) + (f"{'dAP':>8s}" if base else ""))
    for s in schemes:
        v = pick(stats[s.spec])
        line = f"{s.spec:14s}" + "".join(f"{100 * x:8.1f}" if x >= 0 else f"{'n/a':>8s}" for x in v)
        if base:
            line += f"{100 * (stats[s.spec][0] - base[0]):+8.2f}"
        print(line)
    print("dAP = AP minus the float AP. fx:W:I = fixed point (W bits, I integer bits); int:A:W[:H] = A-bit activations, "
          "W-bit weights, H-bit head outputs.")
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["format", "images"] + cols)
        for s in schemes:
            w.writerow([s.spec, len(img_ids)] + [round(100 * x, 3) for x in pick(stats[s.spec])])
    print(f"results saved to {a.csv}")

    if act_scales:
        print("\ncalibrated activation ranges (value mapped to the largest integer), per tensor:")
        for k in sorted(act_scales, key=lambda k: (k[0], k[1])):
            print(f"  {k[0]}{k[1]:<3d} {act_scales[k]:10.3f}")


if __name__ == "__main__":
    main()
