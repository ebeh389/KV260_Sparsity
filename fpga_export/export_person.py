#!/usr/bin/env python3
"""export_person.py -- fine-tuned person-only network (best.pt from train_person.py) -> blobs for the hls_top network.

  python3 export_person.py --ckpt ../models/person_dense/best.pt --out-dir ../runs/fpga_blobs_person --mot17 ../data/MOT17 --mot20 ../data/MOT20 --seq MOT17-09-FRCNN

Run from the folder training/ (WSL; it finds ptq_coco.py, eval_coco.py, train_person.py there and fpga_quant.py next to this script; needs torch, numpy, pycocotools).
Writes into --out-dir: weights.bin bias.bin mult.bin size_hw.txt quant_info.json input.bin head1_expected.bin head2_expected.bin
(same file names as export_fpga.py) and person_decode.json / person_decode.h (anchors, strides, head scales for the ARM decode).

The activation scales are the ones the network was trained with (fixed during QAT).  Then the bit-exact integer model of the hardware
(10-bit tensors INCLUDING the two heads, per-channel int8 weights, int16 mult, concat scales folded into conv19) is run on --eval-frames
frames of --seq and scored; next to it the training-time model (16-bit heads) on the same frames, so the cost of 10-bit heads is visible.
"""
import argparse, io, json, os, sys
from contextlib import redirect_stdout
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import torch.nn.functional as F
import fpga_quant as Q
import eval_coco as E
import train_person as T


def torch_hw_forward(q, x_int, dev, exact_heads=None, capture=None):
    """the integer network of fpga_quant.hw_forward on torch (float64 holds every intermediate exactly: |acc*mult| < 2^53)."""
    W = [torch.from_numpy(L["w"].astype(np.float64)).to(dev) for L in q]
    B = [torch.from_numpy(L["bias"].astype(np.float64)).view(1, -1, 1, 1).to(dev) for L in q]
    M = [torch.from_numpy(L["mult"].astype(np.float64)).view(1, -1, 1, 1).to(dev) for L in q]

    def cv(i, t):
        if capture is not None:
            capture[i] = t
        acc = F.conv2d(t, W[i], padding=q[i]["K"] // 2)
        if exact_heads is not None and i in exact_heads:       # diagnostic: output with an exact (float) multiplier and `bits` bits
            ws, s_head, bits = exact_heads[i]
            m = torch.from_numpy(ws / s_head).view(1, -1, 1, 1).to(dev)
            r = torch.clamp(torch.floor((acc + B[i]) * m + 0.5), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
        else:
            r = torch.clamp(torch.floor(((acc + B[i]) * M[i] + 32768.0) / 65536.0), -512, 511)
        if q[i]["leaky"]:
            r = torch.where(r < 0, torch.floor((r * Q.LEAKY_NUM + (1 << (Q.LEAKY_SH - 1))) / (1 << Q.LEAKY_SH)), r)
        return r
    pool1 = lambda t: F.max_pool2d(F.pad(t, (0, 1, 0, 1), mode="replicate"), 2, 1)
    x = x_int.double().to(dev)
    s0 = cv(0, x); s1 = F.max_pool2d(s0, 2); s2 = cv(1, s1); s3 = F.max_pool2d(s2, 2); s4 = cv(2, s3); s5 = F.max_pool2d(s4, 2)
    s6 = cv(3, s5); s7 = F.max_pool2d(s6, 2); s8 = cv(4, s7); s9 = F.max_pool2d(s8, 2); s10 = cv(5, s9); s11 = pool1(s10)
    s12 = cv(6, s11); s13 = cv(7, s12); h0 = cv(9, cv(8, s13)); s16 = cv(10, s13)
    h1 = cv(12, cv(11, torch.cat([s16.repeat_interleave(2, 2).repeat_interleave(2, 3), s8], 1)))
    return h0, h1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out-dir", default="fpga_blobs_person")
    ap.add_argument("--mot17", default="MOT17"); ap.add_argument("--mot20", default="MOT20")
    ap.add_argument("--seq", default="MOT17-09-FRCNN"); ap.add_argument("--min-height", type=float, default=24)
    ap.add_argument("--test-frame", type=int, default=100, help="frame written as input.bin / head*_expected.bin")
    ap.add_argument("--eval-frames", type=int, default=130, help="frames of --seq scored (every k-th so that about this many are used)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu")
    anchors, scales = ck["anchors"], ck["scales"]
    layers = [dict(w=L["w"].numpy(), b=L["b"].numpy(), act=L["act"]) for L in ck["layers"]]
    ranges = {"in0": scales[("in", 0)], **{f"out{i}": scales[("out", i)] for i in range(13)}}
    q, info = Q.quantise_network(layers, ranges)
    meta = Q.write_blobs(q, info, a.out_dir)
    H0, W0 = T.NET
    open(os.path.join(a.out_dir, "size_hw.txt"), "w").write(f"{H0} {W0}\n")
    print(f"wrote {a.out_dir}: {meta['weights_words']} weight words, {meta['bias_entries']} bias/mult entries; heads {q[9]['cout']} -> {q[9]['cout_p']} channels")
    for L in q:
        print(f"  {L['name']:7s} range {L['s_out'] * 511:8.3f}   mult {L['mult_min']:5d}..{L['mult_max']:5d}")
    for w in info["warnings"]:
        print("WARNING:", w)

    seq = T.load_seqs(a.seq, a)[0]
    to_in = lambda f: Q.quantise_input(seq.image(f).astype(np.float32) / 255.0, info["s_img"])

    # ---- test frame -> input.bin, expected heads (numpy model, written for the C++ csim and the board), and the torch model must agree
    xi = to_in(a.test_frame)
    Q.write_input(xi, os.path.join(a.out_dir, "input.bin"))
    hi = Q.hw_forward(q, xi)
    for k, h in enumerate(hi):
        h.astype("<i2").tofile(os.path.join(a.out_dir, f"head{k + 1}_expected.bin"))
    th = torch_hw_forward(q, torch.from_numpy(xi).unsqueeze(0), dev)
    same = all(np.array_equal(t[0].cpu().numpy().astype(np.int64), h) for t, h in zip(th, hi))
    print(f"torch integer model == numpy integer model on frame {a.test_frame}: {'IDENTICAL' if same else 'MISMATCH (!)'}")

    # ---- where do the training model and the hardware model diverge?  compare the input of every conv on the test frame
    sc0 = T.QScheme(ck["scheme"]); sc0.act_scales = scales; sc0.hw_leaky = ck.get("hw_leaky", False)
    dq = [(L["w"].to(dev), L["b"].to(dev)) for L in ck["layers"]]
    ql0 = T.quant_layers(dq, [L["act"] for L in ck["layers"]], sc0.Wb)
    qin = {}

    class Cap:
        def __call__(self, i, t):
            qin[i] = t.detach().double().cpu(); return t
    with torch.no_grad():
        P_forward(ql0, sc0, torch.from_numpy(seq.image(a.test_frame)).to(dev).float().unsqueeze(0) / 255.0, gate=Cap())
        hin = {}
        torch_hw_forward(q, torch.from_numpy(xi).unsqueeze(0), dev, capture=hin)
    so = [L["s_out"] for L in q]
    prev = {0: None, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 7, 12: 11}
    print("\ninput of each conv: hardware (integer * scale) vs training model:   rms error / rms signal,  max |diff| in steps of that tensor")
    for i in range(13):
        h = hin[i].cpu()
        if i == 11:
            ref = qin[11]; c1 = q[10]["cout"]
            hw = torch.cat([h[:, :128] * so[10], h[:, 128:] * so[4]], 1)[:, :ref.shape[1]]
            ref = torch.cat([ref[:, :128], ref[:, 128:]], 1)
            step = scales[("concat", 0)] / 511
        else:
            sc = info["s_img"] if i == 0 else so[prev[i]]
            hw = (h * sc)[:, :qin[i].shape[1]]; ref = qin[i]; step = sc
        d = hw - ref
        print(f"  conv{[0,2,4,6,8,10,12,13,14,15,17,19,20][i]:<3d} in   rel.rms {float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-12)):7.4f}   max {float(d.abs().max()) / step:7.1f} steps")

    # ---- accuracy: hardware integer network vs the training-time (QAT, 16-bit heads) network on the same frames
    sc = T.QScheme(ck["scheme"]); sc.act_scales = scales; sc.hw_leaky = ck.get("hw_leaky", False)
    ql = T.quant_layers([(L["w"].to(dev), L["b"].to(dev)) for L in ck["layers"]], [L["act"] for L in ck["layers"]], sc.Wb)
    step = max(1, seq.n // a.eval_frames)
    frames = list(range(1, seq.n + 1, step))
    res = {"QAT model (16-bit heads)": [], "hardware integer (10-bit heads)": [],
           "  same, exact head multiplier (10 bit)": [], "  same, exact head multiplier, 16-bit heads": [],
           "  exact multiplier in ALL layers (10 bit)": []}
    ws_all = [np.concatenate([w, np.ones(L["cout_p"] - len(w))]) for w, L in zip(info["ws"], q)]
    ex10 = {i: (ws_all[i], q[i]["s_out"], 10) for i in (9, 12)}
    exall = {i: (ws_all[i], q[i]["s_out"], 10) for i in range(13)}
    ex16 = {i: (ws_all[i], q[i]["s_out"] * 511 / 32767, 16) for i in (9, 12)}
    s_h = [q[9]["s_out"], q[12]["s_out"]]
    with torch.no_grad():
        for f in frames:
            x = torch.from_numpy(seq.image(f)).to(dev).float().unsqueeze(0) / 255.0
            heads = {"QAT model (16-bit heads)": [y for y in P_forward(ql, sc, x)]}
            hh = torch_hw_forward(q, torch.from_numpy(to_in(f)).unsqueeze(0), dev)
            heads["hardware integer (10-bit heads)"] = [(h[:, :q[i]["cout"]] * s).float() for h, i, s in zip(hh, (9, 12), s_h)]
            xin = torch.from_numpy(to_in(f)).unsqueeze(0)
            for name, ex in (("  same, exact head multiplier (10 bit)", ex10), ("  same, exact head multiplier, 16-bit heads", ex16),
                             ("  exact multiplier in ALL layers (10 bit)", exall)):
                hx = torch_hw_forward(q, xin, dev, exact_heads=ex)
                heads[name] = [(h[:, :q[i]["cout"]] * ex[i][1]).float() for h, i in zip(hx, (9, 12))]
            for name, ys in heads.items():
                d = T.decode(ys, anchors, 0.005)
                if len(d):
                    nb = np.stack([((d[:, 0] + d[:, 2]) / 2 - seq.px) / seq.nw, ((d[:, 1] + d[:, 3]) / 2 - seq.py) / seq.nh,
                                   (d[:, 2] - d[:, 0]) / seq.nw, (d[:, 3] - d[:, 1]) / seq.nh, d[:, 4], np.ones(len(d)), np.zeros(len(d))], 1)
                    res[name] += E.postprocess(nb, seq.w, seq.h, 100000 * seq.sid + f, [1], 0.005, 0.45, "per-class", 100)
    print(f"\n{seq.name}: {len(frames)} frames (every {step}th)           AP50     AP")
    for name, r in res.items():
        with redirect_stdout(io.StringIO()):
            st = E.coco_stats(seq.coco_gt(), r, [100000 * seq.sid + f for f in frames], name, False)
        print(f"  {name:44s} {100 * st[1]:6.1f} {100 * st[0]:6.1f}")

    # ---- what the ARM decode needs
    dec = {"net_height": H0, "net_width": W0, "classes": 1, "values_per_anchor": 6,
           "head1": {"stride": 32, "anchors_px": anchors[0], "scale": s_h[0], "channels_padded": q[9]["cout_p"]},
           "head2": {"stride": 16, "anchors_px": anchors[1], "scale": s_h[1], "channels_padded": q[12]["cout_p"]},
           "layout": "channel = anchor*6 + [tx, ty, tw, th, objectness, class]; box: cx=(sigmoid(tx)+gx)*stride, w=exp(tw)*anchor_w; score=sigmoid(obj)*sigmoid(cls); logit = int16 * scale"}
    json.dump(dec, open(os.path.join(a.out_dir, "person_decode.json"), "w"), indent=1)
    with open(os.path.join(a.out_dir, "person_decode.h"), "w") as f:
        f.write("// generated by export_person.py\n#pragma once\nstatic const int   PERSON_NET_H = %d, PERSON_NET_W = %d;\n" % (H0, W0))
        for k, name in enumerate(("HEAD1", "HEAD2")):
            f.write("static const float PERSON_%s_STRIDE = %.1ff, PERSON_%s_SCALE = %.9gf;\n" % (name, dec[f"head{k + 1}"]["stride"], name, s_h[k]))
            f.write("static const float PERSON_%s_ANCHORS[3][2] = {%s};\n" % (name, ", ".join("{%.2ff, %.2ff}" % tuple(x) for x in anchors[k])))
    print(f"\nwrote person_decode.json / person_decode.h to {a.out_dir}")


from ptq_coco import forward as P_forward   # noqa: E402

if __name__ == "__main__":
    main()
