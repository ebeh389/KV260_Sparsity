"""
export_hls_weights.py — Extracts the trained weights from Yolov3Tiny's
first ConvBN block (conv + BatchNorm, fused into a single conv weight/bias,
same math as fold_bn_into_conv from the earlier DeltaCNN work), plus a
golden input/output pair, and writes them out as C headers ready to drop
into the Vitis HLS testbench.

Run this from wherever your Yolov3Tiny checkpoint lives (same environment
you used to run detection successfully).
"""

import torch
import numpy as np

import sys, os
sys.path.append(os.path.abspath("./"))  # adjust if yolov3_pytorch isn't already on the path

from yolov3_pytorch.yolov3_tiny import Yolov3Tiny

device = "cpu"  # no need for GPU for a one-off export

# ---------------------------------------------------------------------
# Load the trained model (same as your working detection script)
# ---------------------------------------------------------------------
model = Yolov3Tiny(num_classes=80)
model.load_state_dict(torch.load("./yolov3_tiny_coco_01.h5", map_location=device))
model.eval()

first_block = model.backbone.layers[0]   # '0_convbatch': ConvBN(3, 16, 3, stride=1, padding=1)
conv = first_block.conv                   # bias=False
bn = first_block.bn

print("conv weight shape:", conv.weight.shape)   # expect [16, 3, 3, 3]
print("LeakyReLU slope used by this model: 0.1")  # from ConvBN's definition in the repo


# ---------------------------------------------------------------------
# Fold BatchNorm into the conv (same math as fold_bn_into_conv from the
# earlier DeltaCNN work)
# ---------------------------------------------------------------------
def fold_bn_into_conv(conv, bn):
    w = conv.weight.clone()
    b = torch.zeros(conv.out_channels) if conv.bias is None else conv.bias.clone()

    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps

    std = torch.sqrt(var + eps)
    w_fused = w * (gamma / std).reshape(-1, 1, 1, 1)
    b_fused = beta + (b - mean) * (gamma / std)
    return w_fused.detach(), b_fused.detach()


w_fused, b_fused = fold_bn_into_conv(conv, bn)
print("w_fused range:", w_fused.min().item(), w_fused.max().item())
print("b_fused range:", b_fused.min().item(), b_fused.max().item())
print("Fused weight shape:", w_fused.shape, " Fused bias shape:", b_fused.shape)


# ---------------------------------------------------------------------
# Generate a golden input/output pair by running ONLY this first block
# (matching conv_bn_leaky_tb.cpp's IMG_H/IMG_W -- 16x16 for now).
# Fixed seed for reproducibility.
# ---------------------------------------------------------------------
torch.manual_seed(0)
IMG_H, IMG_W = 16, 16
golden_input = torch.randn(1, 3, IMG_H, IMG_W)

with torch.no_grad():
    golden_output = first_block(golden_input)   # runs conv -> bn -> leakyrelu(0.1) as one block

print("golden_input shape:", golden_input.shape)
print("golden_output shape:", golden_output.shape)   # expect [1, 16, 16, 16]
print("golden_output range:", golden_output.min().item(), golden_output.max().item())

# ---------------------------------------------------------------------
# Write out as C headers
# ---------------------------------------------------------------------
def write_c_array(f, name, tensor, dtype="float"):
    flat = tensor.detach().cpu().numpy().flatten()
    f.write(f"const {dtype} {name}[{flat.size}] = {{\n")
    f.write(",".join(f"{v:.8f}" for v in flat))
    f.write("\n};\n\n")


with open("weights_b1.h", "w") as f:
    f.write("#ifndef WEIGHTS_B1_H\n#define WEIGHTS_B1_H\n\n")
    f.write("// Fused conv+BN weights/bias for Yolov3Tiny's first block\n")
    f.write("// (backbone.layers[0], '0_convbatch': ConvBN(3, 16, 3, stride=1, padding=1))\n")
    f.write("// Layout: weights[OUT_CH][IN_CH][K][K] flattened, bias[OUT_CH]\n\n")
    write_c_array(f, "WEIGHTS_B1", w_fused)
    write_c_array(f, "BIAS_B1", b_fused)
    f.write("#endif\n")

with open("golden_b1.h", "w") as f:
    f.write("#ifndef GOLDEN_B1_H\n#define GOLDEN_B1_H\n\n")
    f.write("// Golden input/output for Yolov3Tiny's first block, from the real\n")
    f.write("// trained model -- use this in the testbench instead of random values\n")
    f.write("// to validate against the REAL trained weights.\n\n")
    write_c_array(f, "GOLDEN_INPUT_B1", golden_input)     # layout: [1][3][16][16] flattened
    write_c_array(f, "GOLDEN_OUTPUT_B1", golden_output)   # layout: [1][16][16][16] flattened
    f.write("#endif\n")

print("\nWrote weights_b1.h and golden_b1.h")
print(f"IMPORTANT: update conv_bn_leaky.h -- OUT_CH must be 16 (not 32), "
      f"LEAKY_SLOPE must be 0.1 (not 0.01) for this model.")
