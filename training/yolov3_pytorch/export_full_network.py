"""
export_full_network.py — Exports REAL trained weights for all 13
conv-type layers in the network, plus a genuine golden reference
computed by calling the model's OWN forward() methods directly
(model.backbone(x) and model.forward_yolo(...)) -- not a hand-rolled
reimplementation, avoiding any risk of us subtly misreplicating the
real architecture (as happened with MaxPoolStride1's padding mode and
the concat order, both confirmed and fixed only after checking the
real source directly).

Confirmed real module paths (from user-provided print(model) output
and the real yolov3_tiny.py source):
  Layer 0,2,4,6,8,10,12,13  -> model.backbone.layers[i]   (ConvBN, fused)
  Layer 14                  -> model.yolo_0_pre[0]         (ConvBN, fused)
  Layer 15                  -> model.yolo_0_pre[1]         (plain Conv2d, real bias, NO BN/activation)
  Layer 17                  -> model.up_1[0]                (ConvBN, fused)
  Layer 19                  -> model.yolo_1_pre[0]          (ConvBN, fused)
  Layer 20                  -> model.yolo_1_pre[1]          (plain Conv2d, real bias, NO BN/activation)

Confirmed real execution structure (from model.backbone.forward() and
model.forward_yolo()):
  x_b_0    = backbone.layers[:9](x)          # layer 8's output (before 9_max)
  x_b_full = backbone.layers[9:](x_b_0)      # layer 13's output (branch point)
  y0 = yolo_0_pre(x_b_full)                   # YOLO output #1 (layers 14,15)
  x_up = up_1(x_b_full)                       # layers 17,18
  x_up = torch.cat((x_up, x_b_0), 1)          # CONFIRMED ORDER: x_up first
  y1 = yolo_1_pre(x_up)                       # YOLO output #2 (layers 19,20)

Test image size: 128x128 -- matches the reduced-but-structurally-
faithful size already used and verified in the software orchestrator
(5 clean halvings, non-degenerate 4x4 at the branch point, 8x8 at the
final layer). Real per-layer numerical correctness at true 416x416
scale is already separately established (b1, L2, K1 real-weight
tests); this export is specifically for verifying the FULL PIPELINE
with genuine trained weights together, not re-proving per-layer math.
"""

import torch
import torch.nn.functional as F
import sys, os
sys.path.append(os.path.abspath("./"))

from yolov3_pytorch.yolov3_tiny import Yolov3Tiny

device = "cpu"
TEST_IMG_H = 128
TEST_IMG_W = 128

model = Yolov3Tiny(num_classes=80)
model.load_state_dict(torch.load("./yolov3_tiny_coco_01.h5", map_location=device))
model.eval()


def fold_bn_into_conv(conv, bn):
    w = conv.weight.clone()
    b = torch.zeros(conv.out_channels) if conv.bias is None else conv.bias.clone()
    gamma, beta = bn.weight, bn.bias
    mean, var, eps = bn.running_mean, bn.running_var, bn.eps
    std = torch.sqrt(var + eps)
    w_fused = w * (gamma / std).reshape(-1, 1, 1, 1)
    b_fused = beta + (b - mean) * (gamma / std)
    return w_fused.detach(), b_fused.detach()


def write_c_array(f, name, tensor, dtype="float"):
    flat = tensor.detach().cpu().numpy().flatten()
    f.write(f"const {dtype} {name}[{flat.size}] = {{\n")
    values = [f"{v:.8f}" for v in flat]
    for i in range(0, len(values), 16):
        f.write(",".join(values[i:i+16]))
        if i + 16 < len(values):
            f.write(",")
        f.write("\n")
    f.write("};\n\n")


# ---------------------------------------------------------------------
# Layer registry: (label, module, is_convbn, K)
# is_convbn=True  -> module has .conv/.bn, needs BN fusion, real conv activation=True
# is_convbn=False -> module IS the Conv2d directly (real bias, no BN, activation=False)
# ---------------------------------------------------------------------
layers = [
    ("L0",  model.backbone.layers[0],  True,  3),
    ("L2",  model.backbone.layers[2],  True,  3),
    ("L4",  model.backbone.layers[4],  True,  3),
    ("L6",  model.backbone.layers[6],  True,  3),
    ("L8",  model.backbone.layers[8],  True,  3),
    ("L10", model.backbone.layers[10], True,  3),
    ("L12", model.backbone.layers[12], True,  3),
    ("L13", model.backbone.layers[13], True,  1),
    ("L14", model.yolo_0_pre[0],       True,  3),
    ("L15", model.yolo_0_pre[1],       False, 1),
    ("L17", model.up_1[0],             True,  1),
    ("L19", model.yolo_1_pre[0],       True,  3),
    ("L20", model.yolo_1_pre[1],       False, 1),
]

print("Exporting real weights for all 13 conv layers...")
with open("weights_full_network.h", "w") as f:
    f.write("#ifndef WEIGHTS_FULL_NETWORK_H\n#define WEIGHTS_FULL_NETWORK_H\n\n")
    for label, module, is_convbn, k in layers:
        if is_convbn:
            conv, bn = module.conv, module.bn
            w_fused, b_fused = fold_bn_into_conv(conv, bn)
        else:
            w_fused, b_fused = module.weight.detach(), module.bias.detach()

        in_ch = w_fused.shape[1]
        out_ch = w_fused.shape[0]
        print(f"  {label}: in_ch={in_ch} out_ch={out_ch} k={k} "
              f"(activation={'ON' if is_convbn else 'OFF'}) "
              f"w_range=[{w_fused.min():.4f},{w_fused.max():.4f}] "
              f"b_range=[{b_fused.min():.4f},{b_fused.max():.4f}]")

        f.write(f"#define {label}_IN_CH {in_ch}\n")
        f.write(f"#define {label}_OUT_CH {out_ch}\n")
        f.write(f"#define {label}_K {k}\n\n")
        write_c_array(f, f"WEIGHTS_{label}", w_fused)
        write_c_array(f, f"BIAS_{label}", b_fused)
    f.write("#endif\n")

print("\nWrote weights_full_network.h")

# ---------------------------------------------------------------------
# Golden reference: computed via the model's OWN real forward logic,
# not a hand-rolled reimplementation.
# ---------------------------------------------------------------------
torch.manual_seed(2026)
golden_input = torch.randn(1, 3, TEST_IMG_H, TEST_IMG_W)

with torch.no_grad():
    x_b_0, x_b_full = model.backbone(golden_input)   # real backbone.forward()
    y0, y1 = model.forward_yolo((x_b_0, x_b_full))    # real forward_yolo()

print(f"\nx_b_0    (layer 8  output): shape={tuple(x_b_0.shape)}  range=[{x_b_0.min():.4f},{x_b_0.max():.4f}]")
print(f"x_b_full (layer 13 output): shape={tuple(x_b_full.shape)}  range=[{x_b_full.min():.4f},{x_b_full.max():.4f}]")
print(f"y0 (YOLO output #1, from layer 15): shape={tuple(y0.shape)}  range=[{y0.min():.4f},{y0.max():.4f}]")
print(f"y1 (YOLO output #2, from layer 20): shape={tuple(y1.shape)}  range=[{y1.min():.4f},{y1.max():.4f}]")

with open("golden_full_network.h", "w") as f:
    f.write("#ifndef GOLDEN_FULL_NETWORK_H\n#define GOLDEN_FULL_NETWORK_H\n\n")
    f.write(f"#define GOLDEN_IMG_H {TEST_IMG_H}\n#define GOLDEN_IMG_W {TEST_IMG_W}\n\n")
    write_c_array(f, "GOLDEN_INPUT", golden_input)
    write_c_array(f, "GOLDEN_LAYER8_OUTPUT", x_b_0)      # useful checkpoint for debugging
    write_c_array(f, "GOLDEN_LAYER13_OUTPUT", x_b_full)  # useful checkpoint for debugging
    write_c_array(f, "GOLDEN_YOLO_OUTPUT_0", y0)
    write_c_array(f, "GOLDEN_YOLO_OUTPUT_1", y1)
    f.write("#endif\n")

print("\nWrote golden_full_network.h")
print("\nIMPORTANT: weights_full_network.h will be LARGE (layer 12 alone")
print("has ~4.7M weight values) -- this is an inherent property of the")
print("real network's real layer sizes, not an export issue. Expect the")
print("file to take a noticeable moment to write and to compile.")
