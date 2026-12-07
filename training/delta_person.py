#!/usr/bin/env python3
"""
delta_person.py -- temporal-sparsity measurement for the fine-tuned person network (best.pt from train_person.py).
Same gate as delta_hw.py (block / engine-tile / K / refresh, MAC counting, latency estimate from the v4 board times) but with
the person heads, the new anchors and the same frames for the dense and the gated runs (consecutive frames from --start).

    python3 delta_person.py --ckpt ../models/person_dense/best.pt --mot17 ../data/MOT17 --mot20 ../data/MOT20 --seqs MOT17-09-FRCNN --max-frames 300 \
        --thresholds 16,32,64 --tiles r16+e,r16+e:k4
"""
import argparse, io, os, sys, time
from contextlib import redirect_stdout
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import eval_coco as E
import ptq_coco as P
import delta_hw as D
import train_person as T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mot17", default="MOT17"); ap.add_argument("--mot20", default="MOT20")
    ap.add_argument("--seqs", default="MOT17-09-FRCNN"); ap.add_argument("--min-height", type=float, default=24)
    ap.add_argument("--max-frames", type=int, default=300); ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--thresholds", default="16,32,64"); ap.add_argument("--tiles", default="r16+e,r16+e:k4")
    ap.add_argument("--refresh", type=int, default=30)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    anchors = ck["anchors"]
    sc = T.QScheme(ck["scheme"]); sc.act_scales = ck["scales"]; sc.hw_leaky = ck.get("hw_leaky", False)
    params = [(L["w"].to(dev), L["b"].to(dev)) for L in ck["layers"]]
    sc.qlayers = T.quant_layers(params, [L["act"] for L in ck["layers"]], sc.Wb)
    sc.qlayers = [(w.detach(), b.detach(), act) for w, b, act in sc.qlayers]
    seqs = T.load_seqs(a.seqs, a)
    thrs = [float(x) for x in a.thresholds.split(",")]
    tiles = [x.strip() for x in a.tiles.split(",") if x.strip()]
    configs = [(t, ti) for ti in tiles for t in thrs]
    names = ["dense"] + [f"thr={t:g} tile={ti}" for t, ti in configs]
    res = {n: [] for n in names}
    saving = {c: [] for c in configs}; dens = {c: np.zeros(13) for c in configs}; nfr = 0
    ids = []
    t0 = time.time()
    with torch.no_grad():
        for seq in seqs:
            frames = list(range(a.start, min(seq.n, a.start + a.max_frames - 1) + 1))
            gates = {c: D.DeltaGate(sc, sc.qlayers, c[0], c[1], T.NET, None, "lsb") for c in configs}
            for k, f in enumerate(frames):
                x = torch.from_numpy(seq.image(f)).to(dev).float().unsqueeze(0) / 255.0
                iid = 100000 * seq.sid + f; ids.append(iid)

                def det(ys):
                    d = T.decode(ys, anchors, 0.005)
                    if not len(d):
                        return []
                    nb = np.stack([((d[:, 0] + d[:, 2]) / 2 - seq.px) / seq.nw, ((d[:, 1] + d[:, 3]) / 2 - seq.py) / seq.nh,
                                   (d[:, 2] - d[:, 0]) / seq.nw, (d[:, 3] - d[:, 1]) / seq.nh, d[:, 4], np.ones(len(d)), np.zeros(len(d))], 1)
                    return E.postprocess(nb, seq.w, seq.h, iid, [1], 0.005, 0.45, "per-class", 100)
                res["dense"] += det(P.forward(sc.qlayers, sc, x))
                for c, nm in zip(configs, names[1:]):
                    g = gates[c]
                    if a.refresh and k % a.refresh == 0:
                        g.reset()
                    res[nm] += det(P.forward(sc.qlayers, sc, x, gate=g))
                    saving[c].append(g.saving()); dens[c] += g.frame_dens
                nfr += 1
                if k % 20 == 19:
                    print(f"  {seq.name}: {k + 1}/{len(frames)} ({(time.time() - t0) / nfr:.2f} s/frame)", end="\r", flush=True)
            print()
    gts = [s.coco_gt() for s in seqs]
    if len(seqs) > 1:
        sys.exit("run one sequence at a time (the COCO ground truth is per sequence)")
    gt = gts[0]
    st = {}
    for nm in names:
        with redirect_stdout(io.StringIO()):
            st[nm] = E.coco_stats(gt, res[nm], ids, nm, False)
    dense_ms = sum(D.V4_MS) + D.V4_FIXED_MS
    print(f"\n{a.seqs}: {len(ids)} consecutive frames from {a.start}, refresh every {a.refresh}; person network {ck['scheme']}, iteration {ck.get('iter')}")
    print(f"{'config':26s} {'AP50':>6s} {'dAP50':>7s} {'AP':>6s} {'MACs saved':>11s} {'est. ms':>8s} {'speed-up':>9s}")
    print(f"{'dense':26s} {100 * st['dense'][1]:6.1f} {'':>7s} {100 * st['dense'][0]:6.1f} {'':>11s} {dense_ms:8.1f} {1.0:8.2f}x")
    for c, nm in zip(configs, names[1:]):
        d = dens[c] / nfr
        ms = D.V4_FIXED_MS + sum(t * x for t, x in zip(D.V4_MS, d))
        print(f"{nm:26s} {100 * st[nm][1]:6.1f} {100 * (st[nm][1] - st['dense'][1]):+7.2f} {100 * st[nm][0]:6.1f} "
              f"{100 * np.mean(saving[c]):10.1f}% {ms:8.1f} {dense_ms / ms:8.2f}x")
    print("\n(latency = v4 per-layer board times x share of tiles executed; change-detection overhead not counted)")


if __name__ == "__main__":
    main()
