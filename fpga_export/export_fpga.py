#!/usr/bin/env python3
"""export_fpga.py -- trained YOLOv3-tiny (.h5 checkpoint)  ->  integer network for the FPGA (weights.bin, bias.bin, mult.bin, input.bin).
Run on the PC next to ptq_coco.py and eval_coco.py (needs torch, numpy, pillow; pycocotools only for --ann).

  python export_fpga.py --float-model yolov3_tiny_coco_01.h5 --repo-dir /home/ehsan/yolov3_pytorch \\
         --size 1280 --height 736 --calib-dir val2017 --exclude-list list400.txt --calib-images 200 \\
         --test-image some.jpg --out-dir fpga_blobs

Writes into --out-dir: weights.bin  bias.bin  mult.bin  quant_info.json  size_hw.txt  input.bin (test image as 10-bit ints)  head1_expected.bin  head2_expected.bin
The weights do not depend on the input size; only the calibration images' size does (calibrate at the size you will run).
Prints the accuracy of the integer network against the float network (head SQNR); with --ann/--list/--images-dir (square --size) also COCO AP.
"""
import argparse, os, sys
import numpy as np
import fpga_quant as Q


def load_img(path, W, H):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB").resize((W, H)), dtype=np.float32).transpose(2, 0, 1) / 255.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--float-model", default="yolov3_tiny_coco_01.h5"); ap.add_argument("--repo-dir")
    ap.add_argument("--size", type=int, default=416, help="input width")
    ap.add_argument("--height", type=int, help="input height (default = width); multiples of 32")
    ap.add_argument("--calib-dir", required=True); ap.add_argument("--calib-images", type=int, default=200)
    ap.add_argument("--exclude-list", help="evaluation image list (excluded from calibration)")
    ap.add_argument("--calib-method", choices=["max", "percentile"], default="percentile")
    ap.add_argument("--test-image"); ap.add_argument("--out-dir", default="fpga_blobs")
    ap.add_argument("--ann"); ap.add_argument("--list"); ap.add_argument("--images-dir"); ap.add_argument("--max-images", type=int, default=200)
    a = ap.parse_args()
    W = a.size; H = a.height or a.size
    if W % 32 or H % 32: sys.exit("width and height must be multiples of 32")

    import ptq_coco as P
    _, tl = P.load_layers(a.float_model, a.repo_dir)
    layers = [dict(w=L["w"].numpy(), b=L["b"].numpy(), act=L["act"]) for L in tl]

    excl = set()
    if a.exclude_list:
        import eval_coco as E
        excl = set(os.path.basename(p) for p in E.read_list(a.exclude_list))
    files = sorted(f for f in os.listdir(a.calib_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")) and f not in excl)[:a.calib_images]
    if len(files) < 10: sys.exit(f"only {len(files)} calibration images found in {a.calib_dir}")
    print(f"calibrating on {len(files)} images at {W}x{H} ({a.calib_method}) ...")
    ranges = Q.calibrate(layers, (load_img(os.path.join(a.calib_dir, f), W, H) for f in files), a.calib_method)
    q, info = Q.quantise_network(layers, ranges)
    meta = Q.write_blobs(q, info, a.out_dir)
    open(os.path.join(a.out_dir, "size_hw.txt"), "w").write(f"{H} {W}\n")
    print(f"wrote {a.out_dir}: {meta['weights_words']} weight words, {meta['bias_entries']} bias/mult entries")
    for L in q:
        print(f"  {L['name']:7s} output range {L['s_out'] * 511:8.3f}   mult {L['mult_min']:5d}..{L['mult_max']:5d}")
    for w in info["warnings"]: print("WARNING:", w)

    if a.test_image:
        x = load_img(a.test_image, W, H)
        xi = Q.quantise_input(x, info["s_img"]); Q.write_input(xi, os.path.join(a.out_dir, "input.bin"))
        hi = Q.hw_forward(q, xi)
        for k, h in enumerate(hi): h.astype("<i2").tofile(os.path.join(a.out_dir, f"head{k + 1}_expected.bin"))
        fh = Q.float_forward(layers, x)
        for k, m in enumerate(Q.head_metrics(fh, Q.dequant_heads(q, hi))):
            print(f"head{k + 1}: integer vs float  SQNR {m['sqnr_db']:.1f} dB, max |err| {m['max_abs_err']:.3f}, rms {m['rms_err']:.4f} (signal rms {m['rms_signal']:.3f})")
        print("input.bin and head*_expected.bin written; run the C++ check (run_net_real.tcl) and compare with check_cpp_heads.py")

    if a.ann:
        if W != H: sys.exit("--ann evaluation expects a square --size")
        import io
        from contextlib import redirect_stdout
        import eval_coco as E
        from pycocotools.coco import COCO
        with redirect_stdout(io.StringIO()): coco = COCO(a.ann)
        cat_ids, _ = E.class_map(coco)
        paths = E.read_list(a.list)[:a.max_images]
        ids = [E.image_id_of(p) for p in paths]
        keep = [i for i, im in enumerate(ids) if im is not None and im in coco.imgs]
        img_ids = [ids[i] for i in keep]
        res = {"float": [], "integer": []}
        for n, i in enumerate(keep):
            x = load_img(os.path.join(a.images_dir, os.path.basename(paths[i])), W, H)
            fh = Q.float_forward(layers, x)
            dh = Q.dequant_heads(q, Q.hw_forward(q, Q.quantise_input(x, info["s_img"])))
            im = coco.imgs[ids[i]]
            for name, heads in (("float", fh), ("integer", dh)):
                boxes = np.array(E.decode_heads([heads[0], heads[1]], 0.001), dtype=np.float32).reshape(-1, 7)
                res[name] += E.postprocess(boxes, im["width"], im["height"], ids[i], cat_ids, 0.005, 0.45, "per-class", 100)
            if (n + 1) % 10 == 0: print(f"  {n + 1}/{len(keep)} images", end="\r", flush=True)
        print()
        st = {k: E.coco_stats(coco, v, img_ids, k, False) for k, v in res.items()}
        print(f"\nCOCO on {len(img_ids)} images (percent):        AP    AP50")
        for k in st: print(f"  {k:8s}                          {100 * st[k][0]:6.2f}  {100 * st[k][1]:6.2f}")
        print(f"  integer - float                  {100 * (st['integer'][0] - st['float'][0]):+6.2f}  {100 * (st['integer'][1] - st['float'][1]):+6.2f}")


if __name__ == "__main__":
    main()
