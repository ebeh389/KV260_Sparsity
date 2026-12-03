#!/usr/bin/env python3
"""
check_real.py -- is the FPGA computing exactly what the fixed-point integer model says?

Reads the SAME exported files the board used (weights_q.bin, input_<S>.bin), runs the independent
bit-exact integer model (netref.py) on them, and prints the checksum of every stage. If you save the
board's output of test_real, it also compares the two automatically:

    sudo ./test_real hw weights_q.bin input_416.bin golden_416.bin | tee board_log.txt     (on the board)
    python3 check_real.py weights_q.bin input_416.bin board_log.txt                        (on a PC, numpy only)

If every stage matches, the hardware reproduces the integer model exactly on the real weights, so any
difference to PyTorch is down to fixed-point numerics (weight/activation quantization), not the hardware.
"""
import os
import re
import struct
import sys

import numpy as np
import netref as nr


def read_weights(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"YTQ1", "not a weights file"
        n, = struct.unpack("<I", f.read(4))
        assert n == len(nr.SPECS), f"file has {n} layers, network has {len(nr.SPECS)}"
        P = []
        for i, (name, K, ic, oc, act) in enumerate(nr.SPECS):
            k, i_, o_, a_ = struct.unpack("<IIII", f.read(16))
            assert (k, i_, o_, a_) == (K, ic, oc, act), f"layer {name}: file has K={k} in={i_} out={o_} act={a_}"
            w = np.frombuffer(f.read(4 * oc * ic * K * K), dtype="<i4").astype(np.int64).reshape(oc, ic, K, K)
            b = np.frombuffer(f.read(4 * oc), dtype="<i4").astype(np.int64)
            P.append((w, b))
    return P


def read_input(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"YTIN", "not an input file"
        h, w = struct.unpack("<II", f.read(8))
        x = np.frombuffer(f.read(4 * 3 * h * w), dtype="<i4").astype(np.int64).reshape(3, h, w)
    return h, w, x


def parse_board_log(path):
    got = {}
    for line in open(path, errors="replace"):
        tok = line.split()
        if len(tok) >= 3 and tok[0] in nr.STAGES:
            m = [t for t in tok[1:] if re.fullmatch(r"[0-9a-f]{16}", t)]
            if m:
                got[tok[0]] = int(m[0], 16)
    return got


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    P = read_weights(sys.argv[1])
    h, w, x = read_input(sys.argv[2])
    print(f"running the integer model at {h}x{w} on the exported files ...")
    stages = nr.forward(h, w, P, x)
    expected = {name: nr.poschk(t) for name, t in zip(nr.STAGES, stages)}

    board = None
    if len(sys.argv) > 3:
        if os.path.isfile(sys.argv[3]):
            board = parse_board_log(sys.argv[3])
        else:
            print(f"\nNOTE: board log '{sys.argv[3]}' not found in {os.getcwd()}.")
            print("      It is created ON THE BOARD (sudo ./test_real hw ... | tee board_log.txt). Copy it here first, e.g.:")
            print("          scp ubuntu@<board-ip>:~/orch/board_log.txt .")
            print("      Showing the integer-model checksums only (you can compare them with the board's by eye).")
    if board is not None and len(board) != len(nr.STAGES):
        print(f"WARNING: found only {len(board)} of {len(nr.STAGES)} stage checksums in the board log")
    print(f"\n{'stage':14s} {'integer-model checksum':24s}" + (f" {'board checksum':18s} result" if board else ""))
    bad = 0
    for name in nr.STAGES:
        line = f"{name:14s} {expected[name]:016x}"
        if board is not None:
            g = board.get(name)
            ok = (g == expected[name])
            bad += (not ok)
            line += f"{'':8s}{(f'{g:016x}' if g is not None else 'missing'):18s} {'MATCH' if ok else 'DIFFERENT'}"
        print(line)
    if board is not None:
        print("\n" + ("=== ALL STAGES MATCH: the hardware reproduces the integer model bit-for-bit on these files ==="
                      if bad == 0 else f"=== {bad} STAGE(S) DIFFER: the first DIFFERENT stage above is where hardware and model diverge ==="))
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
