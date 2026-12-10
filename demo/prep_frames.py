#!/usr/bin/env python3
"""Prepare the frames of one MOT sequence for the board (run on the PC / WSL).

  python3 demo/prep_frames.py --seq MOT17-09-FRCNN --mot17 /path/MOT17 --out demo_run/MOT17-09 --count 200

Writes into --out:
  frames/000001.raw ...   letterboxed 1280x736 frames, uint8 RGB [3][736][1280] (2.8 MB each; the board converts them to the network input)
  frames.txt              file names, one per line (the order the board processes them)
  input_lut.bin           256 int16 values: pixel value -> network input (exactly fpga_quant.quantise_input), used by yolo_board
  decode.txt              strides / output scales / anchors of the two heads (from models/person_dense/fpga_blobs/person_decode.json)
  meta.json               sequence name, frame numbers, letterbox geometry (used by eval_video.py)
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "training")); sys.path.insert(0, os.path.join(REPO, "fpga_export"))
import train_person as T            # noqa: E402
import fpga_quant as Q              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="e.g. MOT17-09-FRCNN or MOT20-05")
    ap.add_argument("--mot17", default="MOT17"); ap.add_argument("--mot20", default="MOT20")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=1, help="first frame (1-based)")
    ap.add_argument("--count", type=int, default=200, help="number of frames (0 = to the end of the sequence)")
    ap.add_argument("--step", type=int, default=1, help="use every N-th frame")
    ap.add_argument("--blobs", default=os.path.join(REPO, "models", "person_dense", "fpga_blobs"))
    a = ap.parse_args()

    root = a.mot17 if a.seq.startswith("MOT17") else a.mot20
    seq = T.Seq(T.find_seq_dir(root, a.seq), 24)
    last = seq.n if a.count == 0 else min(seq.n, a.start + (a.count - 1) * a.step)
    frames = list(range(a.start, last + 1, a.step))
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    names = []
    for k, f in enumerate(frames):
        nm = f"frames/{f:06d}.raw"
        seq.image(f).tofile(os.path.join(a.out, nm)); names.append(nm)
        if k % 50 == 0: print(f"frame {f} ({k + 1}/{len(frames)})", flush=True)
    open(os.path.join(a.out, "frames.txt"), "w").write("\n".join(names) + "\n")

    s_img = json.load(open(os.path.join(a.blobs, "quant_info.json")))["s_img"]
    lut = np.array([Q.quantise_input(np.full((3, 1, 1), v / 255.0, np.float32), s_img)[0, 0, 0] for v in range(256)], "<i2")
    lut.tofile(os.path.join(a.out, "input_lut.bin"))

    d = json.load(open(os.path.join(a.blobs, "person_decode.json")))
    with open(os.path.join(a.out, "decode.txt"), "w") as fh:
        for k in ("head1", "head2"):
            h = d[k]; an = h["anchors_px"]
            fh.write(f"{h['stride']} {h['scale']:.9g} " + " ".join(f"{an[i][0]:.9g} {an[i][1]:.9g}" for i in range(3)) + "\n")
    json.dump({"seq": a.seq, "path": seq.path, "frames": frames, "w": seq.w, "h": seq.h, "nw": seq.nw, "nh": seq.nh, "px": seq.px, "py": seq.py,
               "sx": seq.sx, "sy": seq.sy}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"wrote {len(frames)} frames to {a.out}  ({len(frames) * 2.83:.0f} MB)")


if __name__ == "__main__":
    main()
