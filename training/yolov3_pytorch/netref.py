#!/usr/bin/env python3
"""Independent bit-exact reference for the full YOLOv3-tiny dense network with synthetic
weights. Mirrors test_network.c / network.c. Writes expected_net.h (one row per input size).
usage: netref.py [size ...]      (sizes are multiples of 32; default 64 96)
"""
import sys, math, time
import numpy as np

# ---- counter-based generator, identical to test_network.c ----
def fmix32(x):
    x = x ^ (x >> np.uint32(16)); x = x * np.uint32(0x85EBCA6B)
    x = x ^ (x >> np.uint32(13)); x = x * np.uint32(0xC2B2AE35)
    return x ^ (x >> np.uint32(16))
def hash32(seed, n):
    idx = np.arange(n, dtype=np.uint32)
    return fmix32(idx * np.uint32(0x9E3779B1) + np.uint32(seed))

SPECS = [  # name, K, in, out, act  -- same order as NET_SPECS in network.c
    ("conv0", 3, 3, 16, 1), ("conv2", 3, 16, 32, 1), ("conv4", 3, 32, 64, 1), ("conv6", 3, 64, 128, 1),
    ("conv8", 3, 128, 256, 1), ("conv10", 3, 256, 512, 1), ("conv12", 3, 512, 1024, 1),
    ("conv13", 1, 1024, 256, 1), ("conv14", 3, 256, 512, 1), ("conv15", 1, 512, 255, 0),
    ("conv17", 1, 256, 128, 1), ("conv19", 3, 384, 256, 1), ("conv20", 1, 256, 255, 0)]
STAGES = ["conv0","pool1","conv2","pool3","conv4","pool5","conv6","pool7","conv8","pool9","conv10",
          "pool11(s1)","conv12","conv13","conv14","conv15(head0)","conv17","upsample18","concat19","conv19","conv20(head1)"]

def synth_layer(i):
    _, K, ic, oc, _ = SPECS[i]
    scale = max(1, 1448 // math.isqrt(ic * K * K))                 # ~ 1/sqrt(fan_in), integer-only
    n = oc * ic * K * K
    w = ((((hash32(1000 + 10 * i + 1, n) >> np.uint32(8)) % np.uint32(5)).astype(np.int64)) - 2) * scale
    b = ((((hash32(1000 + 10 * i + 2, oc) >> np.uint32(8)) % np.uint32(9)).astype(np.int64)) - 4) * 64
    return w.reshape(oc, ic, K, K), b
def synth_input(H, W):
    n = 3 * H * W
    return ((((hash32(7, n) >> np.uint32(8)) % np.uint32(17)).astype(np.int64)) - 8).reshape(3, H, W) * 512

def sat20(v): return np.clip(v, -524288, 524287)
def conv(x, w, b, act):
    oc, ic, k, _ = w.shape; p = (k - 1) // 2; h, wd = x.shape[1:]
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    acc = np.zeros((oc, h, wd), np.int64)
    chunk = max(1, 6_000_000 // (ic * h * wd))
    for o0 in range(0, oc, chunk):
        wc = w[o0:o0 + chunk]
        for ky in range(k):
            for kx in range(k):
                win = xp[:, ky:ky + h, kx:kx + wd]
                acc[o0:o0 + chunk] += ((win[None] * wc[:, :, ky, kx][:, :, None, None]) >> 2).sum(axis=1)
    val = sat20((acc + b[:, None, None] * 512 + 256) >> 9)
    if act: val = np.where(val >= 0, val, sat20((val * 205 + 1024) >> 11))
    return val
def pool2x2(x): c, h, w = x.shape; return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))
def pool_s1(x):
    c, h, w = x.shape
    xp = np.concatenate([x, x[:, -1:, :]], axis=1); xp = np.concatenate([xp, xp[:, :, -1:]], axis=2)
    return np.maximum(np.maximum(xp[:, :h, :w], xp[:, :h, 1:w+1]), np.maximum(xp[:, 1:h+1, :w], xp[:, 1:h+1, 1:w+1]))
upsample = lambda x: np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)

def poschk(t):                                                      # same definition as fmap_poschk()
    v = (t.astype(np.int64).reshape(-1) & 0xFFFFFFFF).astype(np.uint32)
    idx = np.arange(v.size, dtype=np.uint32)
    return int(fmix32(v + idx * np.uint32(0x9E3779B1)).astype(np.uint64).sum())

def forward(H, W, P=None, x0=None):
    """Integer reference of the whole network. P = list of (w_raw, b_raw) per conv layer and x0 = raw input
    [3][H][W]; both default to the synthetic network."""
    if P is None: P = [synth_layer(i) for i in range(len(SPECS))]
    if x0 is None: x0 = synth_input(H, W)
    cv = lambda i, x: conv(x, P[i][0], P[i][1], SPECS[i][4])
    s = []
    s.append(cv(0, x0));                 s.append(pool2x2(s[-1]))        # conv0, pool1
    s.append(cv(1, s[-1]));              s.append(pool2x2(s[-1]))        # conv2, pool3
    s.append(cv(2, s[-1]));              s.append(pool2x2(s[-1]))        # conv4, pool5
    s.append(cv(3, s[-1]));              s.append(pool2x2(s[-1]))        # conv6, pool7
    s.append(cv(4, s[-1]));              s.append(pool2x2(s[-1]))        # conv8 (route8), pool9
    s.append(cv(5, s[-1]));              s.append(pool_s1(s[-1]))        # conv10, pool11
    s.append(cv(6, s[-1]))                                               # conv12
    s.append(cv(7, s[-1]))                                               # conv13 (route13)
    s.append(cv(8, s[13]))                                               # conv14
    s.append(cv(9, s[14]))                                               # conv15 (head0)
    s.append(cv(10, s[13]))                                              # conv17
    s.append(upsample(s[16]))                                            # upsample18
    s.append(np.concatenate([s[17], s[8]], axis=0))                      # concat19: upsampled first, then route8
    s.append(cv(11, s[18]))                                              # conv19
    s.append(cv(12, s[19]))                                              # conv20 (head1)
    assert len(s) == len(STAGES)
    return s

def main():
    sizes = [int(a) for a in sys.argv[1:]] or [64, 96]
    rows = []
    for H in sizes:
        t0 = time.time(); s = forward(H, H); dt = time.time() - t0
        hs = [poschk(t) for t in s]; rows.append((H, hs))
        print(f"--- size {H}x{H}  ({dt:.1f}s) ---", file=sys.stderr)
        for name, t, h in zip(STAGES, s, hs):
            print(f"  {name:14s} shape={str(t.shape):18s} min={int(t.min()):8d} max={int(t.max()):8d} "
                  f"saturated={int((np.abs(t) >= 524287).sum()):4d} zeros={float((t == 0).mean()):5.1%}  chk={h:016x}", file=sys.stderr)
    with open("expected_net.h", "w") as f:
        f.write("// GENERATED by netref.py -- independent numpy reference (position-sensitive checksums). Do not edit.\n")
        f.write("typedef struct { int size; uint64_t h[NSTAGES]; } net_expect_t;\nstatic const net_expect_t NET_EXPECT[] = {\n")
        for H, hs in rows:
            f.write(f"    {{ {H}, {{\n" + "".join(f"        0x{h:016x}ULL,\n" for h in hs) + "    } },\n")
        f.write("};\n")
    print("wrote expected_net.h for sizes", sizes)


if __name__ == "__main__":
    main()
