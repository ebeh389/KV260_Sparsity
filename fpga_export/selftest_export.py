"""selftest_export.py -- no model needed: random float layers -> quantise -> integer model -> blobs -> (optional) C++ yolo_net must give identical heads.
  python selftest_export.py [--cpp ./net_real_bin]   (the C++ binary is built by the commands in README.md)"""
import argparse, os, subprocess, sys
import numpy as np
import fpga_quant as Q

ap = argparse.ArgumentParser(); ap.add_argument("--cpp"); ap.add_argument("--out", default="selftest_blobs")
a = ap.parse_args()
rng = np.random.default_rng(5)
H0, W0 = 64, 96

layers = []
for name, K, cin, cout, leaky in Q.SPECS:                       # He-style init, so activations stay O(1) through the depth
    w = rng.normal(0, np.sqrt(2.0 / (cin * K * K)), (cout, cin, K, K)).astype(np.float32)
    b = rng.normal(0, 0.05, cout).astype(np.float32)
    layers.append(dict(w=w, b=b, act=leaky))

def img():
    y, x = np.mgrid[0:H0, 0:W0]
    base = 0.5 + 0.3 * np.sin(x / 7.0 + rng.uniform(0, 6)) * np.cos(y / 5.0)
    return np.clip(np.stack([base + rng.normal(0, 0.05, base.shape) for _ in range(3)]), 0, 1).astype(np.float32)

calib = [img() for _ in range(6)]
ranges = Q.calibrate(layers, calib)
q, info = Q.quantise_network(layers, ranges)
print("warnings:", info["warnings"] or "none")
for L in q: print(f"  {L['name']:7s} mult {L['mult_min']:5d}..{L['mult_max']:5d}  rel. rounding error up to {100*L['mult_rel_err']:.2f}%")

x = img()
fh = Q.float_forward(layers, x)
xi = Q.quantise_input(x, info["s_img"])
hi = Q.hw_forward(q, xi)
for k, m in enumerate(Q.head_metrics(fh, Q.dequant_heads(q, hi))):
    print(f"head{k+1}: SQNR {m['sqnr_db']:.1f} dB, max |err| {m['max_abs_err']:.4f} (signal rms {m['rms_signal']:.3f})")

os.makedirs(a.out, exist_ok=True)
Q.write_blobs(q, info, a.out); Q.write_input(xi, os.path.join(a.out, "input.bin"))
open(os.path.join(a.out, "size_hw.txt"), "w").write(f"{H0} {W0}\n")
if a.cpp:
    env = dict(os.environ, FPGA_BLOBS=a.out)
    r = subprocess.run([a.cpp], env=env, capture_output=True, text=True); print(r.stdout.strip()); 
    if r.returncode: sys.exit("C++ run failed: " + r.stderr)
    ch = Q.read_heads(os.path.join(a.out, "head1.bin"), os.path.join(a.out, "head2.bin"), H0, W0)
    ok = all(np.array_equal(c, h) for c, h in zip(ch, hi))
    print("C++ yolo_net vs python integer model:", "IDENTICAL" if ok else "MISMATCH", [int(np.abs(c - h).max()) for c, h in zip(ch, hi)])
    sys.exit(0 if ok else 1)
