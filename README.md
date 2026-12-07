# Quantised YOLOv3-tiny (person only) on the Kria KV260 — dense FPGA baseline

Branch `dense_fpga`: the **dense** (no temporal skipping) FPGA implementation of a quantised YOLOv3-tiny for pedestrian detection, 1280x736 input, on the Kria KV260 (Zynq UltraScale+ XCK26).
This is the reference ("baseline") for the temporal-sparsity design that builds on it. Quantisation: 10-bit activations, 8-bit per-channel weights, 10-bit head outputs in the hardware (16-bit in training), computed bit-exactly like the training model.

## Results (v4 bitstream, 166.7 MHz, person-only network)

| | value |
|---|---|
| Latency per 1280x736 frame | **264.7 ms** (3.78 fps), spread over 20 runs 0.01 ms |
| Board power | idle 3.50 W, running 4.15 W: **+0.65 W** above idle |
| Energy per frame above idle | **173.2 mJ** (total board energy 1099.5 mJ) |
| Accuracy MOT17-09 (AP50 / AP) | 68.6 / 30.2 (hardware integer model); 69.0 / 30.2 (training model) |
| Accuracy MOT20-05 (AP50) | about 44 (training model) |
| Output of the board vs. Python/C++ model | bit-identical |
| FPGA resources (whole system) | 45 079 LUT (38.5 %), 52 183 FF (22.3 %), 994 DSP (79.7 %), 48 URAM (75 %), 16 BRAM tiles; timing met at 6.000 ns (WNS +0.019 ns) |

Time per layer on the board (ms): c0 31.5, c1 21.9, c2 17.9, c3 16.1, c4 15.4, c5 16.4, c6 65.3, c7 9.8, c8 16.4, head1 0.9, c10 1.1, c11 45.8, head2 1.4, pooling and up-sampling about 4.8.
The same bitstream running the original 80-class network takes 274.4 ms (+0.68 W, 185.7 mJ). Temporal sparsity, as estimated with `training/delta_person.py` (change-detection cost not included): at most about 1.2-1.3x on a static scene (MOT17-09), about 1.0x on a crowded one (MOT20-05).
Not in this branch yet: the ARM int8 baseline and the sparse FPGA design; the source of the kernel module (`board_bringup/kmod/`).

## Repository layout

```
README.md                    this file
docs/
  01-setup-pc.md             Windows 11 + WSL2 + Python + Vitis/Vivado + KV260 board: what to install
  02-train-and-export.md     data, training, sparsity estimate, export to FPGA files   (WSL)
  03-fpga-build.md           Vitis HLS, Vivado, bitstream, C++ check on the real network (Windows)
  04-board.md                load the accelerator, run, latency, power, decode          (KV260)
models/person_dense/         THE TRAINED NETWORK
  best.pt                    checkpoint behind all results (float weights, anchors, fixed activation scales)
  anchors.json  calib_scales_person.json  history.json
  fpga_blobs/                files for the board exported from best.pt (weights, bias, multipliers, one test frame, expected output)
training/                    PyTorch: QAT fine-tuning (train_person.py), sparsity estimate (delta_person.py), COCO starting weights, yolov3_pytorch/ code
fpga_export/                 best.pt -> integer files; bit-exact Python model of the hardware; csim test bench for the real network
hls_top/                     Vitis HLS source of the accelerator `yolo_net` (v4) and its scripts
board_bringup/
  vivado/build_bd.tcl        block design (PS + yolo_net + AXI) and bitstream
  yolo_net_v4.dts            device-tree overlay (PL clock, AFI ports)
  host/                      Linux program `yolo_board` (latency, per-layer time, power, bit-exact check)
  kmod/                      kernel module for the DMA buffer (source still to be added)
releases/v4/                 ready-made build: bitstream, HLS IP, .xsa, synthesis/timing/utilisation/power reports
data/                        datasets go here (not in git): MOT17, MOT20
runs/                        outputs of your own runs (not in git)
```

## Where do I start?

| I want to... | do this | needs |
|---|---|---|
| run the network on the board with the ready-made files | docs/01 section 5, then docs/04 | KV260, a PC with ssh/scp |
| reproduce the board files from `best.pt`, check accuracy | docs/01 sections 1-3, docs/02 steps 2 and 4 | WSL2, MOT17-09 |
| retrain the network | docs/02 steps 2-4 | WSL2, NVIDIA GPU (4 GB), MOT17 + MOT20 (about 10 GB) |
| rebuild the hardware | docs/03, then docs/04 | Windows, Vitis HLS + Vivado 2025.2 |
| everything from scratch | read docs/01, 02, 03, 04 in this order | all of the above |

## The whole flow

```
MOT17 + MOT20 + COCO starting weights
   |  docs/02 step 3   training/train_person.py            WSL2, GPU            -> models/person_dense/best.pt
   v
best.pt
   |  docs/02 step 4   fpga_export/export_person.py        WSL2                 -> fpga_blobs/ (integer network + one test frame)
   |  docs/02 step 5   training/delta_person.py            WSL2                 -> temporal-sparsity estimate (optional)
   v
hls_top/*.cpp
   |  docs/03 steps 1-3  Vitis HLS (csim, csynth, IP export)       Windows      -> export.zip
   |  docs/03 step 4     Vivado (block design, implementation)     Windows      -> yolo_net.bit, reports
   |  docs/03 step 5     bootgen                                   Windows      -> yolo_net_v4.bit.bin
   |  docs/03 step 6     C++ model on the real blobs == Python model ("IDENTICAL")
   v
KV260: docs/04  load bitstream (xmutil) -> insmod kernel module -> yolo_board -> "RESULT OK (bit-identical)", ms, W, mJ
```

## Start here: the first commands

```powershell
PS> wsl --install -d Ubuntu-20.04          # Administrator PowerShell, then reboot (details: docs/01)
```
```bash
$ sudo apt update && sudo apt install -y git python3 python3-venv python3-pip build-essential unzip wget
$ git clone -b dense_fpga https://github.com/<user>/<repo>.git ~/kv260_person_fpga
$ cd ~/kv260_person_fpga && python3 -m venv ~/venv && source ~/venv/bin/activate
$ pip install -r training/requirements.txt && pip install torch --index-url https://download.pytorch.org/whl/cu121
$ cd fpga_export && python3 selftest_export.py       # works without data; a first check that the scripts run
```
Continue with docs/01.

## Notes on versions and numbers
* Tool versions used: Vitis HLS and Vivado 2025.2, Ubuntu 20.04 on WSL2, Python 3.8+, KV260 Ubuntu image, part `xck26-sfvc784-2LV-c`.
* Accelerator history: v1 371 ms -> v2 340.6 ms -> v3 342.7 ms (no gain) -> **v4 274.4 ms** (COCO network) / **264.7 ms** (person-only heads, same bitstream). Details in `hls_top/README.md`.
* Per-layer times used by the sparsity estimator (`training/delta_hw.py`, `V4_MS`) are these person-only board times.
* `models/person_dense/best.pt` came from a first training run in the older "leaky-before-saturate" order, fine-tuned for 2500 iterations in the hardware order (`--hw-leaky 1`). Retraining with the current defaults gives a similar but not identical network.
