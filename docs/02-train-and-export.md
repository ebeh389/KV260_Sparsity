# 02 — Data, training, sparsity measurement, export (WSL)

All commands run in WSL, in the virtual environment of docs/01 (`source ~/venv/bin/activate`), from the folder **`training/`** unless stated.
The scripts import each other and look for the COCO starting weights (`yolov3_tiny_coco_01.h5`) and the PyTorch code (`yolov3_pytorch/`) in the folder you run them from,
so always `cd` there first. Datasets live in `data/` (see `data/README.md`) and are passed with `--mot17 ../data/MOT17 --mot20 ../data/MOT20`.

**You can skip steps 1-3 and 5**: the trained network of the paper is in `models/person_dense/best.pt` and its board files are in `models/person_dense/fpga_blobs/`.
Start at step 4 (export) to reproduce the board files from `best.pt`, or go to docs/04 to use them directly.

## Step 1. Check the starting point
```bash
$ cd ~/kv260_person_fpga/training
$ ls                                   # train_person.py delta_person.py ... yolov3_tiny_coco_01.h5 yolov3_pytorch requirements.txt
$ python3 train_person.py -h | head    # prints the options without a Traceback
```

## Step 2. Download MOT17 and MOT20 (needed for steps 3-6, about 10 GB)
```bash
$ cd ~/kv260_person_fpga/data
$ wget https://motchallenge.net/data/MOT17.zip           # about 5 GB; or download in the browser from https://motchallenge.net/data/MOT17/
$ wget https://motchallenge.net/data/MOT20.zip           # about 5 GB;  https://motchallenge.net/data/MOT20/
$ unzip -q MOT17.zip && unzip -q MOT20.zip
$ ls MOT17/train MOT20/train                              # MOT17-02-FRCNN ... and MOT20-01 MOT20-02 MOT20-03 MOT20-05
$ rm MOT17.zip MOT20.zip
```
After unzipping, `data/MOT17/train/MOT17-02-FRCNN/seqinfo.ini` and `data/MOT20/train/MOT20-01/seqinfo.ini` must exist. If the zip creates an extra level (`MOT17/MOT17/train`), the scripts accept that too.
Optional, only for `--coco-replay` (COCO person images mixed into training): from https://cocodataset.org/#download get `val2017.zip` and `annotations_trainval2017.zip`, put `val2017/` and
`instances_val2017.json` into `data/coco/`, and make `data/coco/val500/` = any 500 images of `val2017` (e.g. `ls val2017 | head -500 | xargs -I{} cp val2017/{} val500/`).

## Step 3. Train the person-only network (about 1 h on an NVIDIA T400 4 GB)
What it does: loads the COCO weights, folds batch-norm, replaces both detection heads by person-only heads (3 anchors x (4 box + objectness + class) = 18 channels, new k-means anchors),
calibrates fixed activation scales on 120 MOT frames, then fine-tunes with the **hardware arithmetic in the loop** (`int:10:8:16`: 10-bit activations, 8-bit per-channel weights, 16-bit heads;
saturate to 10 bit, then integer leaky ReLU with slope 205/2048 = `--hw-leaky 1`, the default). In the second half half of the batches use a stale-activation gate (temporal sparsity); with `--gate-prob 0` this is switched off.
```bash
$ cd ~/kv260_person_fpga/training
# 3-minute check that data and GPU work (results are meaningless, only the absence of errors matters):
$ python3 train_person.py --mot17 ../data/MOT17 --mot20 ../data/MOT20 --iters 40 --batch 2 --accum 1 \
      --val-every 20 --val-stride 40 --test-stride 400 --gate-frames 20 --out ../runs/train_test
# real run: 6000 iterations (add --batch 1 --accum 8 if the GPU runs out of memory)
$ python3 train_person.py --mot17 ../data/MOT17 --mot20 ../data/MOT20 --iters 6000 --gate-prob 0.5 \
      --out ../runs/person_run 2>&1 | tee ../runs/person_run.log
```
Optional COCO person replay (what the paper's run used): add `--coco-replay 0.15 --coco-ann ../data/coco/instances_val2017.json --coco-images ../data/coco/val2017 --coco-exclude ../data/coco/val500`.
Results land in `runs/person_run/`: `best.pt` (best validation AP50; this is what the next steps use), `last.pt`, `anchors.json`, `calib_scales_person.json`, `history.json`; the log ends with a table of dense and gated AP50/AP.

Expected (paper checkpoint): validation MOT17-09 AP50 about 69, test MOT20-05 AP50 about 44. GPU kernels are not bit-deterministic: expect a difference of about 1 AP50 between repeated runs, and validation AP50 moves by about 2.5 between checkpoints.
`models/person_dense/best.pt` is the checkpoint behind all numbers in the README: it came from a first run in the older "leaky-before-saturate" order, fine-tuned for 2500 iterations in the hardware order.
A fresh run with the current default should give a similar network, but it will not be bit-identical to the shipped one.

## Step 4. Export the network to integer files for the FPGA
```bash
$ cd ~/kv260_person_fpga/training
$ python3 ../fpga_export/export_person.py --ckpt ../models/person_dense/best.pt --out-dir ../runs/fpga_blobs_person \
      --mot17 ../data/MOT17 --mot20 ../data/MOT20 --seq MOT17-09-FRCNN 2>&1 | tee ../runs/export_person.log
```
(Use `--ckpt ../runs/person_run/best.pt` for your own training run.) It needs MOT17-09 for the test frame and the accuracy check.
It writes `weights.bin bias.bin mult.bin input.bin size_hw.txt quant_info.json head1_expected.bin head2_expected.bin person_decode.json person_decode.h`
and prints (1) per layer the output range and the 16-bit multiplier range, (2) a per-layer error table (training model vs hardware model), (3) a table of AP50/AP:
the training model, the hardware integer model with 10-bit heads, and two diagnostic rows. Expected with the shipped checkpoint: about 69.0 AP50 (training) and 68.6 AP50 / 30.2 AP (hardware).
Check that you reproduced the shipped files:
```bash
$ cd ~/kv260_person_fpga
$ for f in weights.bin bias.bin mult.bin; do cmp runs/fpga_blobs_person/$f models/person_dense/fpga_blobs/$f && echo "$f identical"; done
```
(The three files are identical when the checkpoint is `models/person_dense/best.pt`; `input.bin` and the `head*_expected.bin` depend on the test frame.)
Head layout: 18 channels per head padded to 24 (`HEAD_G = 3` in `hls_top/net_def.h`); the accelerator reads the group count from its descriptors, so the same bitstream also runs the 80-class COCO network (`HEAD_G = 32`).

## Step 5. Measure temporal sparsity (optional; estimate, not a board measurement)
Runs the dense network and several gate settings on the **same consecutive frames** and prints AP50 change, the share of MACs skipped and an estimated latency (per-layer times from the v4 board run; the cost of change detection is **not** included).
```bash
$ cd ~/kv260_person_fpga/training
$ python3 delta_person.py --ckpt ../models/person_dense/best.pt --mot17 ../data/MOT17 --mot20 ../data/MOT20 \
      --seqs MOT17-09-FRCNN --max-frames 300 --thresholds 16,32,64 --tiles r16+e,r16+e:k4 2>&1 | tee ../runs/delta_09.log
$ python3 delta_person.py --ckpt ../models/person_dense/best.pt --mot17 ../data/MOT17 --mot20 ../data/MOT20 \
      --seqs MOT20-05 --max-frames 300 --thresholds 16,32,64 --tiles r16+e,r16+e:k4 2>&1 | tee ../runs/delta_05.log
```
One sequence per call. Thresholds are in quantisation steps (LSB) of each layer's input; `r16` = 16x16-pixel blocks, `+e` = executed in the engine's real tiles, `:k4` = a block counts as changed only if >= 4 pixels changed; dense refresh every 30 frames.
Result of the paper checkpoint: at most about 1.2-1.3x on MOT17-09 (static camera), about 1.0x on crowded MOT20-05.

## Other scripts in `training/`
`ptq_coco.py` (accuracy of number formats on the original COCO model), `eval_coco.py` (COCO AP, decode/NMS helpers used by the others), `delta_hw.py` (library of the gate + sparsity measurement; also runs the COCO-weight model), `delta_mot17.py` (older version of delta_hw). Not needed for the person-only flow.

Next: docs/03-fpga-build.md (rebuild the hardware) or docs/04-board.md (run on the board).
