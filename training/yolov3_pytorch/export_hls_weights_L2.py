"""
export_hls_weights_L2.py — Exports backbone.layers[2] ('2_convbatch':
ConvBN(16, 32, 3, stride=1, padding=1)) from your trained Yolov3Tiny
checkpoint. IN_CH=16 with IC_PARALLEL=4 means NUM_IC_GROUPS=4 -- this
is the first real-weights test that genuinely exercises multi-pass
accumulation (b1's test only ever needed 1 pass, since its IN_CH=3
fit within IC_PARALLEL=4).

Same method as export_hls_weights.py, generalized to a chosen layer
index. Uses a small random input (not a real image) at this layer's
real channel count -- consistent with how b1 was tested.
"""

import torch
import sys, os
sys.path.append(os.path.abspath("./"))

from yolov3_pytorch.yolov3_tiny import Yolov3Tiny

device = "cpu"

LAYER_INDEX = 2       # backbone.layers[2] = '2_convbatch': ConvBN(16, 32, 3, 1, 1)
TEST_IMG_H = 12        # kept small for fast simulation -- not the real 208x208
TEST_IMG_W = 12

model = Yolov3Tiny(num_classes=80)
model.load_state_dict(torch.load("./yolov3_tiny_coco_01.h5", map_location=device))
model.eval()

layer_block = model.backbone.layers[LAYER_INDEX]
conv = layer_block.conv
bn = layer_block.bn

in_ch = conv.in_channels
out_ch = conv.out_channels
print(f"Layer {LAYER_INDEX}: in_ch={in_ch}, out_ch={out_ch}, kernel={conv.kernel_size}")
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


w_fused, b_fused = fold_bn_into_conv(conv, bn)
print("w_fused range:", w_fused.min().item(), w_fused.max().item())
print("b_fused range:", b_fused.min().item(), b_fused.max().item())

torch.manual_seed(2)
golden_input = torch.randn(1, in_ch, TEST_IMG_H, TEST_IMG_W)

with torch.no_grad():
    golden_output = layer_block(golden_input)

print("golden_output range:", golden_output.min().item(), golden_output.max().item())


def write_c_array(f, name, tensor, dtype="float"):
    flat = tensor.detach().cpu().numpy().flatten()
    f.write(f"const {dtype} {name}[{flat.size}] = {{\n")
    f.write(",".join(f"{v:.8f}" for v in flat))
    f.write("\n};\n\n")


with open("weights_L2.h", "w") as f:
    f.write("#ifndef WEIGHTS_L2_H\n#define WEIGHTS_L2_H\n\n")
    f.write(f"#define L2_IN_CH {in_ch}\n#define L2_OUT_CH {out_ch}\n")
    f.write(f"#define L2_IMG_H {TEST_IMG_H}\n#define L2_IMG_W {TEST_IMG_W}\n\n")
    write_c_array(f, "WEIGHTS_L2", w_fused)   # layout: [OUT_CH][IN_CH][K][K] flattened
    write_c_array(f, "BIAS_L2", b_fused)
    f.write("#endif\n")

with open("golden_L2.h", "w") as f:
    f.write("#ifndef GOLDEN_L2_H\n#define GOLDEN_L2_H\n\n")
    write_c_array(f, "GOLDEN_INPUT_L2", golden_input)    # [1][IN_CH][H][W] flattened
    write_c_array(f, "GOLDEN_OUTPUT_L2", golden_output)  # [1][OUT_CH][H][W] flattened (oc-major)
    f.write("#endif\n")

print("\nWrote weights_L2.h and golden_L2.h")
