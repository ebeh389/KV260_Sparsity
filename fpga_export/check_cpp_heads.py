"""check_cpp_heads.py <blob_dir> -- compares head1.bin/head2.bin written by the C++ yolo_net (run_net_real.tcl) with head*_expected.bin from export_fpga.py."""
import sys, numpy as np
d = sys.argv[1]
H, W = map(int, open(f"{d}/size_hw.txt").read().split())
import os
def shape(k, h, w):   # channels (padded to 8) follow from the file size: 256 for COCO, 24 for the person-only network
    return (os.path.getsize(f"{d}/head{k}_expected.bin") // 2 // (h * w), h, w)
shapes = [shape(1, H // 32, W // 32), shape(2, H // 16, W // 16)]
ok = True
for k, s in enumerate(shapes, 1):
    a = np.fromfile(f"{d}/head{k}.bin", "<i2").reshape(s); b = np.fromfile(f"{d}/head{k}_expected.bin", "<i2").reshape(s)
    n = int((a != b).sum()); ok &= n == 0
    print(f"head{k}: {n} differing values of {a.size}" + ("" if n == 0 else f", max |diff| {int(np.abs(a.astype(int) - b).max())}"))
print("IDENTICAL" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
