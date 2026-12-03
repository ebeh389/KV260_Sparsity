"""
export_hls_weights_K1.py — Exports backbone.layers[13] ('13_convbatch':
ConvBN(1024, 256, 1, 1, 0)) from your trained Yolov3Tiny checkpoint.
K=1, IN_CH=1024 (the largest IN_CH of any real layer) -- a combined
test of real K=1 structure AND real large-scale multi-pass
accumulation (256 groups at IC_PARALLEL=4) together.

Requires the HLS component this data is used in to be compiled with
K=1 (see conv_bn_leaky_stream.h for this build) -- WEIGHTS_K1 is
flattened assuming K=1; using it against a K=3 build silently reads
out of bounds (this bit us once already -- double check the component
you're loading this into actually has #define K 1).
"""

import torch
import sys, os
sys.path.append(os.path.abspath("./"))

from yolov3_pytorch.yolov3_tiny import Yolov3Tiny

device = "cpu"

LAYER_INDEX = 13       # backbone.layers[13] = '13_convbatch': ConvBN(1024, 256, 1, 1, 0)
TEST_IMG_H = 10         # kept small for fast simulation -- not the real 13x13
TEST_IMG_W = 10

# Optional: slice down to fewer real channels for a faster/smaller test.
# None = export the full real layer (1024 in, 256 out).
SLICE_IN_CH = None
SLICE_OUT_CH = None

model = Yolov3Tiny(num_classes=80)
model.load_state_dict(torch.load("./yolov3_tiny_coco_01.h5", map_location=device))
model.eval()

layer_block = model.backbone.layers[LAYER_INDEX]
conv = layer_block.conv
bn = layer_block.bn

in_ch = conv.in_channels
out_ch = conv.out_channels
kernel_size = conv.kernel_size
print(f"Layer {LAYER_INDEX}: in_ch={in_ch}, out_ch={out_ch}, kernel={kernel_size}, padding={conv.padding}")
assert kernel_size == (1, 1), f"Expected a 1x1 kernel for the K=1 test, got {kernel_size}"

if SLICE_IN_CH is not None:
    in_ch = min(in_ch, SLICE_IN_CH)
if SLICE_OUT_CH is not None:
    out_ch = min(out_ch, SLICE_OUT_CH)
print(f"Exporting: in_ch={in_ch}, out_ch={out_ch}")
print(f"NUM_IC_GROUPS at IC_PARALLEL=4 will be: {(in_ch + 3) // 4}")


def fold_bn_into_conv(conv, bn):
    w = conv.weight.clone()
    b = torch.zeros(conv.out_channels) if conv.bias is None else conv.bias.clone()
    gamma, beta = bn.weight, bn.bias
    mean, var, eps = bn.running_mean, bn.running_var, bn.eps
    std = torch.sqrt(var + eps)
    w_fused = w * (gamma / std).reshape(-1, 1, 1, 1)
    b_fused = beta + (b - mean) * (gamma / std)
    return w_fused.detach(), b_fused.detach()


w_fused_full, b_fused_full = fold_bn_into_conv(conv, bn)
w_fused = w_fused_full[:out_ch, :in_ch, :, :]
b_fused = b_fused_full[:out_ch]

print("w_fused range:", w_fused.min().item(), w_fused.max().item())
print("b_fused range:", b_fused.min().item(), b_fused.max().item())
print("w_fused shape:", w_fused.shape)

torch.manual_seed(13)
golden_input = torch.randn(1, in_ch, TEST_IMG_H, TEST_IMG_W)

import torch.nn.functional as F
with torch.no_grad():
    conv_out = F.conv2d(golden_input, w_fused, b_fused, stride=1, padding=0)
    golden_output = F.leaky_relu(conv_out, negative_slope=0.1)

print("golden_output range:", golden_output.min().item(), golden_output.max().item())


def write_c_array(f, name, tensor, dtype="float"):
    flat = tensor.detach().cpu().numpy().flatten()
    f.write(f"const {dtype} {name}[{flat.size}] = {{\n")
    # 16 values per line -- avoids one massive single line, which is
    # fragile for some compiler/tooling code paths at large sizes.
    values = [f"{v:.8f}" for v in flat]
    for i in range(0, len(values), 16):
        f.write(",".join(values[i:i+16]))
        if i + 16 < len(values):
            f.write(",")
        f.write("\n")
    f.write("};\n\n")


with open("weights_K1.h", "w") as f:
    f.write("#ifndef WEIGHTS_K1_H\n#define WEIGHTS_K1_H\n\n")
    f.write(f"#define K1_IN_CH {in_ch}\n#define K1_OUT_CH {out_ch}\n")
    f.write(f"#define K1_IMG_H {TEST_IMG_H}\n#define K1_IMG_W {TEST_IMG_W}\n\n")
    write_c_array(f, "WEIGHTS_K1", w_fused)   # layout: [OUT_CH][IN_CH][1][1] flattened == [OUT_CH][IN_CH]
    write_c_array(f, "BIAS_K1", b_fused)
    f.write("#endif\n")

with open("golden_K1.h", "w") as f:
    f.write("#ifndef GOLDEN_K1_H\n#define GOLDEN_K1_H\n\n")
    write_c_array(f, "GOLDEN_INPUT_K1", golden_input)    # [1][IN_CH][H][W] flattened
    write_c_array(f, "GOLDEN_OUTPUT_K1", golden_output)  # [1][OUT_CH][H][W] flattened (oc-major)
    f.write("#endif\n")

print("\nWrote weights_K1.h and golden_K1.h")
print("IMPORTANT: only valid for an HLS component compiled with #define K 1.")
