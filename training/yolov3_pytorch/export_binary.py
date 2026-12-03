#!/usr/bin/env python3
"""
export_binary.py -- export REAL trained YOLOv3-tiny weights, an input image, and PyTorch's own
outputs for it, in the compact binary format the board loads (see model_io.h).

Run it where export_full_network.py ran (needs torch, the yolov3_pytorch package next to it, and the
checkpoint). It writes three files into --out-dir:
    weights_q.bin        13 conv layers, BN already fused, quantized to the kernel's number format
    input_<S>.bin        the input image, quantized
    golden_<S>.bin       PyTorch float outputs: route8 (layer 8), route13 (layer 13), head0, head1

Examples:
    python export_binary.py                              # 416x416, a seeded random test input
    python export_binary.py --image ./tests/mocks/dog.jpg  # 416x416 real image (resized, /255 as the repo does)
    python export_binary.py --size 128                   # smaller test case

QUANTIZATION (done once, here, for weights and input -- the board contains no float->fixed code):
    raw = clip(floor(x * 2048 + 0.5), -524288, 524287)       i.e. ap_fixed<20,9,AP_RND,AP_SAT>
    (11 fractional bits, round half toward +infinity, saturating at +-256)
"""
import argparse
import os
import struct
import sys

import numpy as np

FRAC_SCALE = 2048.0                      # 2^11
RAW_MIN, RAW_MAX = -524288, 524287       # signed 20-bit


def quantize(x):
    """float -> raw ap_fixed<20,9,AP_RND,AP_SAT> as int32. Returns (raw, number_of_clipped_values)."""
    v = np.floor(np.asarray(x, dtype=np.float64) * FRAC_SCALE + 0.5)
    clipped = int(((v < RAW_MIN) | (v > RAW_MAX)).sum())
    return np.clip(v, RAW_MIN, RAW_MAX).astype(np.int32), clipped


def write_weights(path, layers):
    """layers: list of dicts with 'name', 'act' (0/1), 'w' float [out][in][k][k], 'b' float [out]."""
    report = []
    with open(path, "wb") as f:
        f.write(b"YTQ1")
        f.write(struct.pack("<I", len(layers)))
        for L in layers:
            oc, ic, k, k2 = L["w"].shape
            assert k == k2 and L["b"].shape == (oc,)
            wq, wclip = quantize(L["w"])
            bq, bclip = quantize(L["b"])
            f.write(struct.pack("<IIII", k, ic, oc, int(L["act"])))
            f.write(wq.astype("<i4").tobytes())
            f.write(bq.astype("<i4").tobytes())
            werr = float(np.abs(wq / FRAC_SCALE - L["w"]).max()) if wq.size else 0.0
            report.append((L["name"], k, ic, oc, int(L["act"]), float(L["w"].min()), float(L["w"].max()),
                           float(L["b"].min()), float(L["b"].max()), wclip, bclip, werr))
    return report


def write_input(path, x):
    """x: float [3][H][W] in [0,1]."""
    q, clipped = quantize(x)
    c, h, w = q.shape
    assert c == 3
    with open(path, "wb") as f:
        f.write(b"YTIN")
        f.write(struct.pack("<II", h, w))
        f.write(q.astype("<i4").tobytes())
    return clipped


def write_golden(path, tensors):
    """tensors: 4 float arrays [c][h][w]: route8, route13, head0, head1."""
    assert len(tensors) == 4
    with open(path, "wb") as f:
        f.write(b"YTGD")
        f.write(struct.pack("<I", 4))
        for t in tensors:
            c, h, w = t.shape
            f.write(struct.pack("<III", c, h, w))
            f.write(np.ascontiguousarray(t, dtype="<f4").tobytes())


def fold_bn_into_conv(conv, bn):
    """Same fusion as export_full_network.py:  w' = w*gamma/std ;  b' = beta + (b - mean)*gamma/std."""
    import torch
    w = conv.weight.clone()
    b = torch.zeros(conv.out_channels) if conv.bias is None else conv.bias.clone()
    std = torch.sqrt(bn.running_var + bn.eps)
    w_fused = w * (bn.weight / std).reshape(-1, 1, 1, 1)
    b_fused = bn.bias + (b - bn.running_mean) * (bn.weight / std)
    return w_fused.detach(), b_fused.detach()


def torch_part(checkpoint, size, image_path):
    """The only torch-dependent code. Module paths and execution structure are exactly those
    confirmed in export_full_network.py. Returns (layers, input_float, golden_tensors)."""
    import torch
    sys.path.append(os.path.abspath("./"))
    from yolov3_pytorch.yolov3_tiny import Yolov3Tiny

    model = Yolov3Tiny(num_classes=80)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    registry = [  # (name, module, is_convbn)   is_convbn=False -> plain Conv2d with real bias, no activation
        ("conv0", model.backbone.layers[0], True), ("conv2", model.backbone.layers[2], True),
        ("conv4", model.backbone.layers[4], True), ("conv6", model.backbone.layers[6], True),
        ("conv8", model.backbone.layers[8], True), ("conv10", model.backbone.layers[10], True),
        ("conv12", model.backbone.layers[12], True), ("conv13", model.backbone.layers[13], True),
        ("conv14", model.yolo_0_pre[0], True), ("conv15", model.yolo_0_pre[1], False),
        ("conv17", model.up_1[0], True), ("conv19", model.yolo_1_pre[0], True),
        ("conv20", model.yolo_1_pre[1], False),
    ]
    layers = []
    for name, module, is_convbn in registry:
        if is_convbn:
            w, b = fold_bn_into_conv(module.conv, module.bn)
        else:
            w, b = module.weight.detach(), module.bias.detach()
        layers.append({"name": name, "act": 1 if is_convbn else 0,
                       "w": w.numpy().astype(np.float64), "b": b.numpy().astype(np.float64)})

    if image_path:
        from PIL import Image
        img = Image.open(image_path).convert("RGB").resize((size, size))      # as run_yolov3_tiny.py does
        x = (np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    else:
        x = np.random.RandomState(2026).rand(3, size, size).astype(np.float32)

    with torch.no_grad():
        xt = torch.from_numpy(x).unsqueeze(0)
        x_b_0, x_b_full = model.backbone(xt)
        y0, y1 = model.forward_yolo((x_b_0, x_b_full))
    golden = [t[0].numpy() for t in (x_b_0, x_b_full, y0, y1)]
    return layers, x, golden


def print_report(report, input_clipped):
    print(f"\n{'layer':8s} {'K':>2s} {'in':>5s} {'out':>5s} {'act':>3s}   {'weight range':>22s} {'bias range':>22s}   "
          f"{'clipped w/b':>11s}  {'max w quant err':>15s}")
    problems = 0
    for name, k, ic, oc, act, wmin, wmax, bmin, bmax, wclip, bclip, werr in report:
        flag = "   <-- CLIPPED" if (wclip or bclip) else ""
        problems += bool(wclip or bclip)
        print(f"{name:8s} {k:2d} {ic:5d} {oc:5d} {act:3d}   [{wmin:9.4f},{wmax:9.4f}]  [{bmin:9.4f},{bmax:9.4f}]   "
              f"{wclip:5d}/{bclip:<5d}  {werr:15.2e}{flag}")
    print(f"\ninput values clipped: {input_clipped}")
    if problems:
        print("WARNING: some weights/biases exceed the +-256 range of the 20-bit format and were clipped.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="./yolov3_tiny_coco_01.h5")
    ap.add_argument("--size", type=int, default=416, help="input height = width, multiple of 32 (default 416)")
    ap.add_argument("--image", default=None, help="optional image file; default is a seeded random [0,1) input")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    if a.size % 32:
        sys.exit("--size must be a multiple of 32")
    os.makedirs(a.out_dir, exist_ok=True)

    print(f"Loading {a.checkpoint} and running PyTorch at {a.size}x{a.size} ...")
    layers, x, golden = torch_part(a.checkpoint, a.size, a.image)

    wpath = os.path.join(a.out_dir, "weights_q.bin")
    ipath = os.path.join(a.out_dir, f"input_{a.size}.bin")
    gpath = os.path.join(a.out_dir, f"golden_{a.size}.bin")
    report = write_weights(wpath, layers)
    clipped = write_input(ipath, x)
    write_golden(gpath, golden)

    print_report(report, clipped)
    names = ["route8", "route13", "head0", "head1"]
    for n, t in zip(names, golden):
        print(f"golden {n:8s} shape={tuple(t.shape)}  range=[{t.min():.4f}, {t.max():.4f}]")
    print(f"\nwrote {wpath} ({os.path.getsize(wpath) / 1048576:.1f} MB), {ipath}, {gpath}")
    print("copy all three to the board and run:  sudo ./test_real hw weights_q.bin "
          f"input_{a.size}.bin golden_{a.size}.bin")


if __name__ == "__main__":
    main()
