#!/usr/bin/env python3
"""Score the detections made on the board, and make the demo video (run on the PC / WSL).

  python3 demo/eval_video.py --run demo_run/MOT17-09 --results board_out/MOT17-09 --thr 0.3

--run      folder made by prep_frames.py (meta.json, frames.txt)
--results  folder with detections.csv and timings.csv copied back from the board
Writes into --results: summary.txt, per_frame.csv, latency.png, demo.mp4 and a few stills (stills/).
Accuracy: AP50 / AP with the same COCOeval code as training (ignore regions as crowd); per frame: TP / FP / FN / precision / recall / F1
at score >= --thr and IoU >= 0.5.  Latency: accelerator time and decode time per frame as measured on the board.
"""
import argparse, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "training"))
import train_person as T            # noqa: E402
import eval_coco as E               # noqa: E402


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9), inter / np.maximum(aa[:, None], 1e-9)


def match(det, real, ign, iou_thr=0.5):
    """det [n,5] sorted by score (net coordinates) vs real / ignore boxes -> (tp, fp, fn, tp_flags)"""
    if len(det) == 0: return 0, 0, len(real), np.zeros(0, bool)
    used = np.zeros(len(real), bool); flags = np.zeros(len(det), bool); ignored = np.zeros(len(det), bool)
    if len(real):
        iou, _ = iou_matrix(det[:, :4], real)
        for i in range(len(det)):
            c = np.where(~used & (iou[i] >= iou_thr))[0]
            if len(c): j = c[np.argmax(iou[i, c])]; used[j] = True; flags[i] = True
    if len(ign):
        _, ioa = iou_matrix(det[:, :4], ign)
        ignored = ~flags & (ioa.max(1) > 0.5)               # a detection that sits on an ignore region is neither TP nor FP
    tp = int(flags.sum()); fp = int((~flags & ~ignored).sum()); fn = int((~used).sum())
    return tp, fp, fn, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--mot17", default="MOT17"); ap.add_argument("--mot20", default="MOT20")
    ap.add_argument("--thr", type=float, default=0.3, help="score threshold for the per-frame counts and the video")
    ap.add_argument("--fps", type=float, default=10, help="frame rate of demo.mp4")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.run, "meta.json")))
    root = a.mot17 if meta["seq"].startswith("MOT17") else a.mot20
    seq = T.Seq(T.find_seq_dir(root, meta["seq"]), 24)
    frames = meta["frames"]
    dets = {k: [] for k in range(len(frames))}
    for r in csv.DictReader(open(os.path.join(a.results, "detections.csv"))):
        dets[int(r["frame"])].append([float(r[k]) for k in ("x1", "y1", "x2", "y2", "score")])
    tim = {int(r["frame"]): r for r in csv.DictReader(open(os.path.join(a.results, "timings.csv")))}
    n = len(tim); frames = frames[:n]

    # ---- AP50 / AP (dataset level, original image coordinates)
    results = []; ids = []
    for k, f in enumerate(frames):
        iid = 100000 * seq.sid + f; ids.append(iid)
        for x1, y1, x2, y2, s in dets[k]:
            if s < 0.005: continue
            bx = [(x1 - seq.px) / seq.sx, (y1 - seq.py) / seq.sy, (x2 - seq.px) / seq.sx, (y2 - seq.py) / seq.sy]
            bx = [min(max(bx[0], 0), seq.w), min(max(bx[1], 0), seq.h), min(max(bx[2], 0), seq.w), min(max(bx[3], 0), seq.h)]
            results.append({"image_id": iid, "category_id": 1, "bbox": [bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1]], "score": s})
    st = E.coco_stats(seq.coco_gt(), results, ids, meta["seq"], False)

    # ---- per frame counts
    rows = []
    for k, f in enumerate(frames):
        d = np.array(sorted([x for x in dets[k] if x[4] >= a.thr], key=lambda x: -x[4])).reshape(-1, 5)
        real, ign = seq.frame_boxes(f)
        tp, fp, fn, _ = match(d, real, ign)
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f1 = 2 * p * r / max(p + r, 1e-9)
        t = tim[k]
        rows.append(dict(frame=f, gt=len(real), tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f1,
                         accel_ms=float(t["accel_ms"]), decode_ms=float(t["decode_ms"]), load_ms=float(t["load_ms"])))
    with open(os.path.join(a.results, "per_frame.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    TP, FP, FN = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1); F1 = 2 * P * R / max(P + R, 1e-9)
    f1s = np.array([r["f1"] for r in rows]); acc = np.array([r["accel_ms"] for r in rows]); dec = np.array([r["decode_ms"] for r in rows])
    tot = acc + dec
    warm = acc[1:] if len(acc) > 1 else acc
    out = [f"sequence {meta['seq']}: {n} frames (frame {frames[0]} ... {frames[-1]})",
           f"ACCURACY (hardware network on the board, COCOeval, same code as training)",
           f"  AP50 {100 * st[1]:.1f}   AP {100 * st[0]:.1f}   AR100 {100 * st[8]:.1f}",
           f"PER FRAME at score >= {a.thr}, IoU >= 0.5:  TP {TP}  FP {FP}  FN {FN}   precision {100 * P:.1f}%  recall {100 * R:.1f}%  F1 {100 * F1:.1f}%",
           f"  per-frame F1: mean {100 * f1s.mean():.1f}%  median {100 * np.median(f1s):.1f}%  worst {100 * f1s.min():.1f}%",
           f"LATENCY per frame (ms)            mean   median      p95      min      max",
           f"  accelerator              {acc.mean():9.2f}{np.median(acc):9.2f}{np.percentile(acc, 95):9.2f}{acc.min():9.2f}{acc.max():9.2f}",
           f"  decode + NMS (ARM)       {dec.mean():9.2f}{np.median(dec):9.2f}{np.percentile(dec, 95):9.2f}{dec.min():9.2f}{dec.max():9.2f}",
           f"  accelerator + decode     {tot.mean():9.2f}{np.median(tot):9.2f}{np.percentile(tot, 95):9.2f}{tot.min():9.2f}{tot.max():9.2f}",
           f"  throughput (accelerator + decode, frames processed one after the other): {1000 / tot.mean():.2f} fps",
           f"  (frame loading/conversion on the ARM, not counted above: mean {np.mean([r['load_ms'] for r in rows]):.1f} ms)"]
    open(os.path.join(a.results, "summary.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

    # ---- plot
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
        ax[0].plot(frames, acc, label="accelerator"); ax[0].plot(frames, dec, label="decode + NMS"); ax[0].set_ylabel("ms per frame"); ax[0].legend(); ax[0].set_ylim(bottom=0)
        ax[1].plot(frames, 100 * f1s, color="tab:green"); ax[1].set_ylabel(f"F1 % (score>={a.thr})"); ax[1].set_xlabel("frame"); ax[1].set_ylim(0, 100)
        fig.suptitle(f"{meta['seq']}: per-frame latency and accuracy on the KV260"); fig.tight_layout(); fig.savefig(os.path.join(a.results, "latency.png"), dpi=130)
    except Exception as e:
        print("plot skipped:", e)

    # ---- video
    if a.no_video: return
    import cv2
    stills = os.path.join(a.results, "stills"); os.makedirs(stills, exist_ok=True)
    vw = None; mark = set(np.linspace(0, n - 1, min(n, 6)).astype(int).tolist())
    for k, f in enumerate(frames):
        img = cv2.imread(os.path.join(seq.path, seq.dir, f"{f:06d}{seq.ext}"))
        real, ign = seq.frame_boxes(f)
        d = np.array(sorted([x for x in dets[k] if x[4] >= a.thr], key=lambda x: -x[4])).reshape(-1, 5)
        _, _, _, flags = match(d, real, ign)
        inv = lambda b: [(b[0] - seq.px) / seq.sx, (b[1] - seq.py) / seq.sy, (b[2] - seq.px) / seq.sx, (b[3] - seq.py) / seq.sy]
        th = max(1, round(seq.w / 960))
        for i, x in enumerate(d):
            b = [int(round(v)) for v in inv(x[:4])]
            col = (60, 200, 60) if flags[i] else (40, 40, 230)       # green = matches a ground-truth person, red = no match
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, th)
        r = rows[k]; fs = max(0.6, seq.w / 1920 * 1.0)
        txt = f"{meta['seq']}  frame {f}  accel {r['accel_ms']:.0f} ms  persons {len(d)}  TP {r['tp']} FP {r['fp']} FN {r['fn']}  F1 {100 * r['f1']:.0f}%"
        cv2.rectangle(img, (0, 0), (img.shape[1], int(42 * fs) + 8), (0, 0, 0), -1)
        cv2.putText(img, txt, (10, int(30 * fs) + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, int(fs * 2)), cv2.LINE_AA)
        if vw is None:
            vw = cv2.VideoWriter(os.path.join(a.results, "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (img.shape[1], img.shape[0]))
        vw.write(img)
        if k in mark: cv2.imwrite(os.path.join(stills, f"frame_{f:06d}.jpg"), img)
    vw.release(); print(f"video: {os.path.join(a.results, 'demo.mp4')} ({n} frames at {a.fps} fps; green = correct detection, red = no matching person)")


if __name__ == "__main__":
    main()
