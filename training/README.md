# training/ — person-only YOLOv3-tiny: QAT fine-tuning and temporal-sparsity measurements

Everything here runs on a PC (tested: WSL2 Ubuntu 20.04, NVIDIA T400 4 GB). Nothing here needs the FPGA board.

## 1. What you need

**Software** (Python 3.8+): `pip install -r requirements.txt`. For training, PyTorch must be a CUDA build (`python3 -c "import torch; print(torch.cuda.is_available())"` must print `True`; without a GPU it still runs, but about 50x slower).

**Data and model files.** Put them all in ONE working folder (below: `~`), together with the scripts of this folder. All commands are run from that folder.

```
~/                                   <- working folder; run every command from here
├── train_person.py  delta_person.py  delta_hw.py  delta_mot17.py  ptq_coco.py  eval_coco.py   (this folder)
├── yolov3_pytorch/                  PyTorch YOLOv3-tiny code; must contain yolov3_tiny.py   [see 1a]
├── yolov3_tiny_coco_01.h5           its COCO-trained checkpoint (80 classes)                 [see 1a]
├── MOT17/train/MOT17-02-FRCNN/      MOT17 training sequences, each with img1/ gt/gt.txt seqinfo.ini   [1b]
│        train/MOT17-04-FRCNN/ ... 05, 09, 10, 11, 13   (the DPM/SDP copies are not used: same frames, same ground truth)
├── MOT20/train/MOT20-01/            MOT20 training sequences 01, 02, 03, 05, each with img1/ gt/gt.txt seqinfo.ini   [1b]
├── val2017/                         COCO val2017 images                                       [1c, optional]
├── instances_val2017.json           COCO annotations                                          [1c, optional]
└── val500/                          500 of the val2017 images (a plain folder of .jpg)       [1c, optional]
```

1a. `yolov3_pytorch/` and `yolov3_tiny_coco_01.h5`: the PyTorch YOLOv3-tiny implementation and COCO checkpoint this project started from
    (the repo with `yolov3_pytorch/yolov3_tiny.py`; add the link/source here: _______). If it lives elsewhere, pass `--repo-dir <folder that CONTAINS yolov3_pytorch/>` and `--float-model <path to the .h5>`.

1b. MOTChallenge data (free, registration not needed for the train split): https://motchallenge.net/data/MOT17/ and https://motchallenge.net/data/MOT20/ (zip files, several GB each; unzip so that `MOT17/train/MOT17-02-FRCNN/seqinfo.ini` and `MOT20/train/MOT20-01/seqinfo.ini` exist; `MOT17/MOT17/train/...` is also accepted).
    Only the `train/` folders are used (the test split has no public ground truth). Only the first-level layout matters; the `det/` folders and the `*:Zone.Identifier` files that Windows adds can stay.

1c. COCO val2017 (https://cocodataset.org/#download: `val2017.zip` and `annotations_trainval2017.zip` → `instances_val2017.json`). Used only for (i) the optional COCO-person replay during training (`--coco-replay`), (ii) calibration/evaluation of the original COCO model in `ptq_coco.py` / `delta_hw.py`. `val500/` = any 500 val2017 images; they are never used for replay.

## 2. Train the person-only network  (`train_person.py`)

What it does: loads the COCO weights, folds batch-norm, replaces both detection heads by person-only heads (3 anchors x (4 box + objectness + class) = 18 channels, new k-means anchors), calibrates fixed activation scales on 120 MOT frames, then fine-tunes with the hardware arithmetic in the loop (**int:10:8:16**: 10-bit activations, 8-bit per-channel weights, 16-bit head outputs, leaky slope 205/2048) using straight-through gradients. From half-way on, half of the batches use a stale-activation gate (the input of every conv is replaced by that of a frame 1–30 frames earlier where it changed by <= 16/32/64 LSB), so the network tolerates temporal skipping. Letterboxed 1280x736 frames, random 640x384 crops.

Data split used for the reported results: **train** MOT17-02, -04, MOT20-01, -02, -03 (+ COCO person replay); **validation** MOT17-09 (picks `best.pt`); **final test** MOT20-05. Pedestrians shorter than 24 px at the network input are "ignore" regions (neither required nor penalised), as are distractors/reflections/occluders.

Quick check (about 3 min, proves the setup):
```bash
cd ~
python3 train_person.py --iters 40 --batch 2 --accum 1 --val-every 20 --val-stride 40 --test-stride 400 --gate-frames 20 --out ~/train_test
```
Real run (6000 iterations, about 1 h on a T400; peak GPU memory 1.9 GB; if you run out of memory use `--batch 1 --accum 8`):
```bash
python3 train_person.py --iters 6000 --coco-replay 0.15 --gate-prob 0.5 --out ~/train_person_run 2>&1 | tee ~/train_person_run.log
```
Useful options: `--train a,b,c` / `--val` / `--test` (sequence names, e.g. `MOT17-02-FRCNN,MOT20-01`), `--crop 640x384`, `--lr 2e-4`, `--resume <last.pt>`, `--workers 4` (CPU data-loading processes), `--gate-prob 0` (no gate in the loop), `--coco-replay 0` (no COCO images).
Run `python3 train_person.py -h` for all.

Outputs in `--out`: `best.pt` (best validation AP50; float weights + anchors + activation scales; this is what the next steps use), `last.pt`, `anchors.json`, `calib_scales_person.json`, `history.json`. The log ends with a table: dense AP50/AP on the validation and test sequence and with the pixel-wise gate at 16/32/64 LSB (first 150 frames).

Results we got (run 1 above): MOT17-09 AP50 70.0 (starting point with only the converted heads: 56.1), MOT20-05 AP50 44.1. A second run with the moving-camera sequences added (MOT17-05/10/11/13, 10000 iterations) was not better (test 43.6). Validation AP50 fluctuates by about ±2.5 between checkpoints (525 frames only).

## 3. Temporal-sparsity measurement on the fine-tuned network  (`delta_person.py`)

Runs the dense network and every gate configuration on the **same consecutive frames** and prints AP50 change, share of MACs skipped, and the estimated board latency (per-layer times measured on the KV260, v4 bitstream, times the share of tiles still executed; the cost of the change detection itself is NOT included).
```bash
python3 delta_person.py --ckpt ~/train_person_run/best.pt --seqs MOT17-09-FRCNN --max-frames 300 --thresholds 16,32,64 --tiles r16+e,r16+e:k4 2>&1 | tee ~/delta_person_09.log
python3 delta_person.py --ckpt ~/train_person_run/best.pt --seqs MOT20-05      --max-frames 300 --thresholds 16,32,64 --tiles r16+e,r16+e:k4 2>&1 | tee ~/delta_person_05.log
```
Run one sequence per call. Tile syntax: `r16` = blocks that cover 16x16 input pixels in every layer, `+e` = work executed in the engine's real tiles, `:k4` = a block counts as changed only if at least 4 of its pixels changed. Thresholds are in quantisation steps (LSB) of each layer's input. Dense frame refresh every 30 frames (`--refresh`).

## 4. Measurements on the original COCO model (the earlier study; not needed for the person-only flow)

* `ptq_coco.py` — accuracy of number formats (float, fixed point, int8/int10 …) on COCO val images:
  `python3 ptq_coco.py --ann instances_val2017.json --list list500.txt --images-dir val2017 --float-model yolov3_tiny_coco_01.h5 --calib-images 200` (`list500.txt` = the names of the 500 evaluation images, one per line).
* `eval_coco.py` — COCO AP of the float model and decode/NMS helpers used by the other scripts (see its header for its own command line).
* `delta_hw.py` — temporal-sparsity measurement for the COCO-weight model on MOT17 (person AP): `python3 delta_hw.py --mot-dir MOT17 --float-model yolov3_tiny_coco_01.h5 --calib-dir val500 --seqs 02,04,09 --thresholds 16,32,64 --tiles r16+e`. `delta_mot17.py` is its older, simpler version.

## 5. Next step: export to the FPGA
See `../fpga_export/export_person.py` (blobs for the board from `best.pt`) — `python3 ../fpga_export/export_person.py --ckpt ~/train_person_run/best.pt --out-dir ~/fpga_blobs_person` (copy `fpga_quant.py` next to it or run it from this folder with `fpga_export/` on the path).

## Notes
* Scripts import each other (`train_person` ← `ptq_coco`, `eval_coco`; `delta_person` ← `delta_hw`, `train_person`), so keep them in the same folder and run them from the folder that holds the data (the current folder is put on `sys.path`).
* Input size is fixed to 1280x736 (the board's size). Frames of other aspect ratios are letterboxed with grey padding (MOT20-03 and -05 are padded left/right).
* Everything is seeded (`--seed 0`) but GPU kernels are not bit-deterministic, so expect ±1 AP50 between repeated runs.
