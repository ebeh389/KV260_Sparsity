# Quantised YOLOv3-tiny (person only) on the Kria KV260 — dense FPGA baseline

Branch `dense_fpga`: the **dense** (no temporal skipping) FPGA implementation of a quantised YOLOv3-tiny for pedestrian detection, 1280x736 input, on the Kria KV260 (Zynq UltraScale+ XCK26).
It is the reference ("baseline") for the temporal-sparsity design that builds on it. Quantisation: 10-bit activations, 8-bit per-channel weights, 10-bit head outputs in the hardware (16-bit in training), computed bit-exactly like the training model.

This README is the complete guide: **Steps 1-19 take you from an empty PC to measured latency and power on the board; Step 20 adds detections on a video sequence with accuracy and latency per frame.** Every step says where to run it, the exact commands, what you should see, and what to do if it fails.

## Contents
1. [Results](#results)
2. [What is in the repository](#what-is-in-the-repository)
3. [Choose your path](#choose-your-path)
4. **Part A, one-time setup:** [Step 1 WSL2](#step-1--install-wsl2-with-ubuntu-2004-windows) · [2 clone](#step-2--clone-the-repository-wsl-and-windows) · [3 Python](#step-3--python-environment-wsl) · [4 Vitis/Vivado](#step-4--install-vitis-hls-and-vivado-windows-only-to-rebuild-the-hardware) · [5 board](#step-5--prepare-the-kv260-board)
5. **Part B, the network (WSL):** [6 data](#step-6--download-the-datasets-wsl) · [7 train](#step-7--train-the-person-only-network-wsl) · [8 export](#step-8--export-the-network-to-integer-files-wsl)
6. **Part C, the hardware (Windows):** [9 csim + synthesis](#step-9--vitis-hls-csim-and-c-synthesis) · [10 IP export](#step-10--export-the-ip-with-place-and-route) · [11 Vivado](#step-11--vivado-block-design-implementation-bitstream) · [12 bootgen](#step-12--make-the-file-the-board-loads) · [13 C++ check](#step-13--check-the-real-network-in-c-before-the-board)
7. **Part D, the board (KV260):** [14 copy](#step-14--copy-the-files-to-the-board) · [15 load](#step-15--load-the-accelerator) · [16 kernel module](#step-16--contiguous-dma-buffer) · [17 run](#step-17--build-the-host-program-and-run-the-network) · [18 power](#step-18--measure-power-and-energy) · [19 decode](#step-19--decode-the-detections-arm) · [20 video demo](#step-20--detect-people-in-a-video-sequence-accuracy-and-latency-per-frame)
8. [Troubleshooting](#troubleshooting) · [Notes](#notes)

---

## Results

v4 bitstream, 166.7 MHz, person-only network, 1280x736:

| | value |
|---|---|
| Latency per frame | **264.7 ms** (3.78 fps), spread over 20 runs 0.01 ms |
| Board power | idle 3.50 W, running 4.15 W: **+0.65 W** above idle |
| Energy per frame above idle | **173.2 mJ** (total board energy 1099.5 mJ) |
| Accuracy MOT17-09 (AP50 / AP) | 68.6 / 30.2 (hardware integer model); 69.0 / 30.2 (training model) |
| Accuracy MOT20-05 (AP50) | about 44 (training model) |
| Board output vs. Python/C++ model | bit-identical |
| FPGA resources (whole system) | 45 079 LUT (38.5 %), 52 183 FF (22.3 %), 994 DSP (79.7 %), 48 URAM (75 %), 16 BRAM tiles; timing met at 6.000 ns (WNS +0.019 ns) |

Time per layer on the board (ms): c0 31.5, c1 21.9, c2 17.9, c3 16.1, c4 15.4, c5 16.4, c6 65.3, c7 9.8, c8 16.4, head1 0.9, c10 1.1, c11 45.8, head2 1.4, pooling and up-sampling about 4.8.
The same bitstream running the original 80-class COCO network takes 274.4 ms (+0.68 W, 185.7 mJ per frame). Temporal sparsity, estimated with `training/delta_person.py` (cost of change detection not included): at most about 1.2-1.3x on a static scene (MOT17-09), about 1.0x on a crowded one (MOT20-05).
Not in this branch yet: the ARM int8 baseline, the sparse FPGA design.

## What is in the repository

```
README.md                    this guide
models/person_dense/         THE TRAINED NETWORK
  best.pt                    checkpoint behind all results (float weights, anchors, fixed activation scales)
  anchors.json  calib_scales_person.json  history.json
  fpga_blobs/                files for the board exported from best.pt (weights, bias, multipliers, one test frame, expected output)
training/                    PyTorch: QAT fine-tuning (train_person.py), sparsity estimate (delta_person.py), COCO starting weights, yolov3_pytorch/ code
fpga_export/                 best.pt -> integer files; bit-exact Python model of the hardware; csim test bench for the real network
hls_top/                     Vitis HLS source of the accelerator `yolo_net` (v4) and its scripts; design notes in hls_top/README.md
board_bringup/
  vivado/build_bd.tcl        block design (PS + yolo_net + AXI) and bitstream
  yolo_net_v4.dts            device-tree overlay (PL clock, AFI ports)
  host/                      Linux program `yolo_board` (latency, per-layer time, power, bit-exact check, detection of frame sequences); decode_person.h = decode + NMS
  kmod/                      kernel module for the DMA buffer
demo/                        video demo: frames for the board (prep_frames.py), accuracy/latency/video (eval_video.py), decode test
releases/v4/                 ready-made build: bitstream, HLS IP, .xsa, synthesis/timing/utilisation/power reports
data/                        datasets go here (not in git): MOT17, MOT20
runs/                        outputs of your own runs (not in git)
```

How the pieces connect:
```
MOT17 + MOT20 + COCO starting weights
   |  Step 7   training/train_person.py            WSL2, GPU            -> best.pt
   v
best.pt
   |  Step 8   fpga_export/export_person.py        WSL2                 -> fpga_blobs/ (integer network + one test frame)
   v
hls_top/*.cpp
   |  Steps 9-10   Vitis HLS (csim, csynth, IP export)        Windows   -> export.zip
   |  Step 11      Vivado (block design, implementation)      Windows   -> design_1_wrapper.bit -> yolo_net.bit, reports
   |  Step 12      bootgen                                    Windows   -> yolo_net_v4.bit.bin
   |  Step 13      C++ model on the real blobs == Python model ("IDENTICAL")
   v
KV260: Steps 14-18, 20  load bitstream (xmutil) -> kernel module -> yolo_board -> "RESULT OK (bit-identical)", ms, W, mJ
```

## Choose your path

| I want to... | do these steps | needs |
|---|---|---|
| run the network on the board with the ready-made files | 5, then 14-19 (use `releases/v4/` and `models/person_dense/fpga_blobs/`) | KV260, a PC with ssh/scp |
| reproduce the board files from `best.pt`, check accuracy | 1-3, 6 (only MOT17-09 is needed), 8 | WSL2 |
| retrain the network | 1-3, 6, 7, 8 | WSL2, NVIDIA GPU (4 GB), MOT17 + MOT20 (about 10 GB) |
| rebuild the hardware | 4, 9-13, then 14-19 | Windows, Vitis HLS + Vivado 2025.2 |
| see detections and per-frame accuracy/latency on a real sequence | 6, 8, then 14-17 and 20 | WSL2 + KV260 |
| everything from scratch | 1 to 20 in order | all of the above |

Conventions: `PS>` = Windows PowerShell, `$` = bash inside WSL, `board$` = shell on the KV260 (over ssh). `<ip>` = the board's IP address.

---

# Part A — One-time setup

## Step 1 — Install WSL2 with Ubuntu 20.04 (Windows)
```powershell
PS> wsl --install -d Ubuntu-20.04        # PowerShell as Administrator; reboot when asked, then create the Linux user name and password
PS> wsl -l -v                            # must list Ubuntu-20.04 with VERSION 2
```
Open the Ubuntu shell (Start menu > Ubuntu 20.04, or `wsl -d Ubuntu-20.04`) and install the basics:
```bash
$ sudo apt update && sudo apt install -y git python3 python3-venv python3-pip build-essential unzip wget
```
For GPU training install the current **NVIDIA driver on Windows** (not inside WSL), then check inside WSL:
```bash
$ nvidia-smi          # must list your GPU (tested: NVIDIA T400 4 GB)
```
Without a GPU everything still runs, but training is about 50x slower; export and the sparsity estimate are fine on the CPU.

## Step 2 — Clone the repository (WSL and Windows)
WSL copy, for training and export. Keep it in the Linux home, not under `/mnt/c` (reading thousands of images from `/mnt/c` is very slow):
```bash
$ cd ~
$ git clone -b dense_fpga https://github.com/ebeh389/KV260_Sparsity.git kv260_person_fpga
$ cd kv260_person_fpga && ls          # README.md  board_bringup  data  fpga_export  hls_top  models  releases  runs  training
```
Windows copy, for Vitis/Vivado (only needed for Part C):
```powershell
PS> cd C:\code
PS> git clone -b dense_fpga https://github.com/ebeh389/KV260_Sparsity.git kv260_person_fpga
PS> $REPO = "C:\code\kv260_person_fpga"        # used in the commands below; set it again in every new PowerShell window
```
If you keep the repository somewhere else, put that folder in `$REPO`. The two copies are independent; Step 13 shows how to move files from WSL to Windows.

## Step 3 — Python environment (WSL)
```bash
$ cd ~/kv260_person_fpga
$ python3 -m venv ~/venv
$ source ~/venv/bin/activate                   # repeat in every new WSL terminal
$ pip install --upgrade pip
$ pip install -r training/requirements.txt
$ pip install torch --index-url https://download.pytorch.org/whl/cu121     # CUDA build; pip picks the newest one that supports your Python
$ python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # True = GPU usable; False = CPU only (see Step 1)
```
First check that the scripts work (seconds, no data needed):
```bash
$ cd ~/kv260_person_fpga/fpga_export && python3 selftest_export.py     # prints SQNR/error figures and ends without a Traceback
```

## Step 4 — Install Vitis HLS and Vivado (Windows, only to rebuild the hardware)
1. **AMD Vitis HLS 2025.2 and Vivado 2025.2** (same version for both; select the device support for Zynq UltraScale+ MPSoC, which contains the XCK26 of the KV260). Installer: https://www.xilinx.com/support/download.html (AMD account needed). Typical install folder: `C:\AMD\2025.2` (or `C:\Xilinx\...`).
2. **Kria KV260 board files** in Vivado (needed for the PS/DDR preset): in Vivado, Tools > Settings > Board Repository, or in the Tcl console `xhub::refresh_catalog [xhub::get_xstores xilinx_board_store]` then `xhub::install [xhub::get_xitems *kv260*]`. Board part used: `xilinx.com:kv260_som:part0:1.4`.
3. Put the tools on the PATH (adapt the install folder) and check:
```powershell
PS> & "C:\AMD\2025.2\Vivado\settings64.bat"      # or open "Vivado 2025.2 Tcl Shell" / "Vitis HLS 2025.2 Command Prompt" from the Start menu
PS> vivado -version ; vitis-run --version ; bootgen -help | Select-Object -First 1
```
All three must answer. If `settings64.bat` does not carry over to PowerShell, use the Start-menu command prompts instead (they are `cmd.exe`: write `set NAME=value` where this guide has `$env:NAME = "value"`).
4. Python for Windows (only for `check_cpp_heads.py`): `PS> py -m pip install numpy`.

## Step 5 — Prepare the KV260 board
1. Flash the **Ubuntu image for Kria KV260** (Canonical, "Ubuntu for AMD Kria", Ubuntu 22.04 image) to a 32 GB or larger microSD card with balenaEtcher or Raspberry Pi Imager. Boot the board with Ethernet connected.
2. First login (serial USB or ssh): user `ubuntu`; you are asked to set a password. Find the board's IP address (router page, or `ip a` on the board).
3. From the PC: `PS> ssh ubuntu@<ip>`.
4. On the board, install what later steps need and check the Kria tools:
```bash
board$ sudo apt update && sudo apt install -y gcc g++ make device-tree-compiler linux-headers-$(uname -r)
board$ sudo xmutil listapps          # lists the Kria apps; if this runs the board is ready
```
5. Power is measured with the on-board INA260 sensor (no extra hardware): `board$ grep . /sys/class/hwmon/*/name` shows `ina260_u14`; the folder it is in (for example `/sys/class/hwmon/hwmon2`) is used in Step 18.

---

# Part B — The network (WSL)

All commands run in WSL in the virtual environment (`source ~/venv/bin/activate`), from the folder **`training/`** unless stated. The scripts import each other and find the COCO starting weights (`yolov3_tiny_coco_01.h5`) and the PyTorch code (`yolov3_pytorch/`) in the folder you run them from, so always `cd` there first. Datasets live in `data/` and are passed with `--mot17 ../data/MOT17 --mot20 ../data/MOT20`.

**The trained network of the results is already in the repository** (`models/person_dense/best.pt` and its board files in `models/person_dense/fpga_blobs/`). You can skip Steps 7 and 9, or go straight to Part D.

## Step 6 — Download the datasets (WSL)
Needed for Steps 7-8 (about 10 GB). Step 8 alone needs only MOT17-09.
```bash
$ cd ~/kv260_person_fpga/data
$ wget https://motchallenge.net/data/MOT17.zip           # about 5 GB; or download in the browser from https://motchallenge.net/data/MOT17/
$ wget https://motchallenge.net/data/MOT20.zip           # about 5 GB;  https://motchallenge.net/data/MOT20/
$ unzip -q MOT17.zip && unzip -q MOT20.zip
$ ls MOT17/train MOT20/train                              # MOT17-02-FRCNN ...   and   MOT20-01 MOT20-02 MOT20-03 MOT20-05
$ rm MOT17.zip MOT20.zip
```
Required layout (the scripts also accept one extra level, `MOT17/MOT17/train`):
```
data/MOT17/train/MOT17-02-FRCNN/{img1/, gt/gt.txt, seqinfo.ini}     also -04, -05, -09, -10, -11, -13 (FRCNN copies only)
data/MOT20/train/MOT20-01/{img1/, gt/gt.txt, seqinfo.ini}           also -02, -03, -05
```
Split used for the results: train MOT17-02, MOT17-04, MOT20-01, MOT20-02, MOT20-03; validation MOT17-09 (chooses `best.pt`); final test MOT20-05. Only the `train/` folders are used (the test splits have no public ground truth); the `-DPM`/`-SDP` copies are not used.
**COCO person images (needed to reproduce the accuracy of the results; Step 7 uses them as replay).** Without them the network overfits the MOT sequences and its validation AP50 falls from about 60 to about 48 during training.
```bash
$ mkdir -p ~/kv260_person_fpga/data/coco && cd ~/kv260_person_fpga/data/coco
$ wget http://images.cocodataset.org/zips/val2017.zip                                   # about 0.8 GB, 5000 images
$ wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip          # about 0.25 GB
$ unzip -q val2017.zip && unzip -q annotations_trainval2017.zip annotations/instances_val2017.json
$ mv annotations/instances_val2017.json . && rmdir annotations && rm *.zip
$ mkdir val500 && ls val2017 | head -500 | xargs -I{} cp val2017/{} val500/            # these 500 images are never used for replay
$ ls                                                                                      # instances_val2017.json  val2017  val500
```

## Step 7 — Train the person-only network (WSL, about 1 h on an NVIDIA T400 4 GB)
What it does: loads the COCO weights, folds batch-norm, replaces both detection heads by person-only heads (3 anchors x (4 box + objectness + class) = 18 channels, new k-means anchors), calibrates fixed activation scales on 120 MOT frames, then fine-tunes with the **hardware arithmetic in the loop** (`int:10:8:16`: 10-bit activations, 8-bit per-channel weights, 16-bit heads; saturate to 10 bit, then integer leaky ReLU with slope 205/2048 = `--hw-leaky 1`, the default). In the second half of the run half of the batches use a stale-activation gate (temporal sparsity); `--gate-prob 0` switches this off.
```bash
$ cd ~/kv260_person_fpga/training
# 3-minute check that data and GPU work (the accuracy it prints is meaningless; only "no error" matters):
$ python3 train_person.py --mot17 ../data/MOT17 --mot20 ../data/MOT20 --iters 40 --batch 2 --accum 1 \
      --val-every 20 --val-stride 40 --test-stride 400 --gate-frames 20 --out ../runs/train_test
# real run: 6000 iterations, with COCO person replay (add --batch 1 --accum 8 if the GPU runs out of memory)
$ python3 train_person.py --mot17 ../data/MOT17 --mot20 ../data/MOT20 --iters 6000 --coco-replay 0.15 --gate-prob 0.5 \
      --coco-ann ../data/coco/instances_val2017.json --coco-images ../data/coco/val2017 --coco-exclude ../data/coco/val500 \
      --out ../runs/person_run 2>&1 | tee ../runs/person_run.log
```
`--coco-replay 0.15` mixes 15 % COCO person images into every batch. **Do not leave it out:** with MOT data alone the validation AP50 peaks early (about 60 at iteration 500) and then falls to about 48, because the network overfits the training sequences. With replay the shipped network reached about 69-70.
Output in `runs/person_run/`: `best.pt` (best validation AP50; this is what Step 8 uses), `last.pt`, `anchors.json`, `calib_scales_person.json`, `history.json`. The log ends with a table of dense and gated AP50/AP.
Expected (shipped checkpoint): validation MOT17-09 AP50 about 69, test MOT20-05 AP50 about 44. Watch the `[it N] val ...` lines: with replay the validation AP50 should rise to the high 60s and stay there, not fall. GPU kernels are not bit-deterministic: repeated runs differ by about 1 AP50, and validation AP50 moves by about 2.5 between checkpoints.
`models/person_dense/best.pt` came from a first run in the older "leaky-before-saturate" order, fine-tuned for 2500 iterations in the hardware order. A fresh run with the current defaults gives a similar network, not a bit-identical one.
If memory runs out: `--batch 1 --accum 8`; if data loading is the problem: `--workers 2`.

## Step 8 — Export the network to integer files (WSL)
```bash
$ cd ~/kv260_person_fpga/training
$ python3 ../fpga_export/export_person.py --ckpt ../models/person_dense/best.pt --out-dir ../runs/fpga_blobs_person \
      --mot17 ../data/MOT17 --mot20 ../data/MOT20 --seq MOT17-09-FRCNN 2>&1 | tee ../runs/export_person.log
```
(For your own training run use `--ckpt ../runs/person_run/best.pt`.) It needs MOT17-09 for the test frame and the accuracy check. It writes `weights.bin bias.bin mult.bin input.bin size_hw.txt quant_info.json head1_expected.bin head2_expected.bin person_decode.json person_decode.h` and prints:
1. per layer the output range and the 16-bit multiplier range (warnings if a multiplier is small),
2. a per-layer error table (training model vs hardware model on the test frame),
3. a table of AP50/AP: the training model, the hardware integer model with 10-bit heads, and diagnostic rows (exact head multiplier at 10 and 16 bit, exact multipliers everywhere).
Expected with the shipped checkpoint: about 69.0 AP50 (training) and 68.6 AP50 / 30.2 AP (hardware).
Check that you reproduced the shipped files (identical when the checkpoint is `models/person_dense/best.pt`; `input.bin` and `head*_expected.bin` depend on the test frame):
```bash
$ cd ~/kv260_person_fpga
$ for f in weights.bin bias.bin mult.bin; do cmp runs/fpga_blobs_person/$f models/person_dense/fpga_blobs/$f && echo "$f identical"; done
```
Head layout: 18 channels per head padded to 24 (`HEAD_G = 3` in `hls_top/net_def.h`); the accelerator reads the group count from its descriptors, so the same bitstream also runs the 80-class COCO network (`HEAD_G = 32`).
If it stops with `KeyError: 'ws'`, an old `fpga_quant.py` is on the Python path; use the one in `fpga_export/`.

Other scripts in `training/` (not needed for the person-only flow): `delta_person.py` (estimate of the temporal-sparsity gain on consecutive frames; not a board measurement), `ptq_coco.py` (accuracy of number formats on the original COCO model), `eval_coco.py` (COCO AP, decode/NMS helpers used by the others), `delta_hw.py` (the gate and sparsity-measurement library; also runs the COCO-weight model), `delta_mot17.py` (older version).

---

# Part C — The hardware (Windows)

Only needed to **rebuild** the accelerator. The result is already in `releases/v4/` (bitstream, exported IP, reports); with it you can skip to Part D. All commands run in PowerShell, with Vitis HLS and Vivado 2025.2 on the PATH (Step 4) and `$REPO` set (Step 2).

What is built: one HLS component `yolo_net` that reads a table of 16 descriptors from DDR and runs the whole quantised YOLOv3-tiny (backbone and both heads) with a 3x3 engine, a 1x1 engine and a resample unit; the Arm only starts it, once per frame. Design notes: `hls_top/README.md`.

| step | tool | time | result |
|---|---|---|---|
| 9 csim with random weights + C synthesis | Vitis HLS | 15-30 min | csynth report |
| 10 IP export with place and route | Vitis HLS + Vivado | 30-60 min | `export.zip` |
| 11 block design, implementation, bitstream | Vivado | 30-60 min | `design_1_wrapper.bit` (-> `yolo_net.bit`), `.xsa`, reports |
| 12 loadable file | bootgen | seconds | `yolo_net_v4.bit.bin` |
| 13 csim on the real network | Vitis HLS | about 30 min | `IDENTICAL` |

## Step 9 — Vitis HLS csim and C synthesis
```powershell
PS> cd $REPO\hls_top
PS> vitis-run --mode hls --tcl run_net.tcl
```
`run_net.tcl` creates the component `net_comp`, runs the C simulation (64x96 input, random weights, every layer compared with an integer reference) and the C synthesis with a 5.6 ns target (166.7 MHz system clock).
Expected: csim without errors; estimated clock 5.08 ns; HLS estimate about 948 DSP, 48 URAM, 91 BRAM_18K (v4 report: `releases/v4/reports/hls_csynth_yolo_net.rpt`; the report is in `net_comp\hls\syn\report\yolo_net_csynth.rpt`). There is no cosim: the two AXI masters alias the same DDR, which the cosim wrapper cannot model.

## Step 10 — Export the IP with place and route
```powershell
PS> vitis-run --mode hls --tcl run_impl_net.tcl
PS> dir net_comp\hls\impl\export.zip           # about 1.5 MB
```

## Step 11 — Vivado block design, implementation, bitstream
```powershell
PS> cd $REPO
PS> mkdir ip_yolo_net
PS> Expand-Archive hls_top\net_comp\hls\impl\export.zip -DestinationPath ip_yolo_net
PS> vivado -mode batch -source board_bringup\vivado\build_bd.tcl -tclargs $REPO\ip_yolo_net $REPO\yolo_bd_proj_v4
```
`build_bd.tcl` creates: the Zynq UltraScale+ PS with PL clock `pl_clk0` = 166.667 MHz (IOPLL 1000 MHz / 6); `yolo_net` with control registers at `0xA0000000` (64 KB); SmartConnects from the three data ports to the PS HP ports (gmem0 feature-map reads -> HP0; gmem1 weights/bias/multipliers and gmem3 descriptor table -> HP1; gmem2 writes -> HP2); then synthesis, implementation and the bitstream.
Outputs in `yolo_bd_proj_v4\`: `yolo_bd.xsa`, `timing_summary.rpt`, `utilization.rpt` and the bitstream. Vivado writes the bitstream to `yolo_bd_proj_v4\yolo_bd.runs\impl_1\design_1_wrapper.bit` (7.8 MB); the script then copies it to `yolo_bd_proj_v4\yolo_net.bit`. If that copy is missing, make it yourself (the next step needs this exact name):
```powershell
PS> Copy-Item $REPO\yolo_bd_proj_v4\yolo_bd.runs\impl_1\design_1_wrapper.bit $REPO\yolo_bd_proj_v4\yolo_net.bit
```

**Check the timing before you continue:**
```powershell
PS> Select-String -Path $REPO\yolo_bd_proj_v4\timing_summary.rpt -Pattern "constraints are met|WNS\(ns\)" -Context 0,2
```
You must see `All user specified timing constraints are met.` v4: WNS +0.019 ns, WHS +0.010 ns; 45 079 LUT, 52 183 FF, 994 DSP, 48 URAM, 16 BRAM tiles. The slack is tiny, so a different tool version or a small source change can fail timing. If it does, lower the clock (`CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ` in `board_bringup\vivado\build_bd.tcl` and `assigned-clock-rates` in `board_bringup\yolo_net_v4.dts`, in Hz) and rebuild.
If Vivado prints "KV260 board files not found": install them (Step 4, item 2).

## Step 12 — Make the file the board loads
```powershell
PS> cd $REPO\yolo_bd_proj_v4
PS> dir yolo_net.bit                                          # must exist (see the previous step); otherwise bootgen says "Cannot read file - yolo_net.bit"
PS> Copy-Item $REPO\releases\v4\yolo.bif .                  # its one line is:  all:{ yolo_net.bit }
PS> bootgen -arch zynqmp -image yolo.bif -w -o yolo_net_v4.bit.bin
```
The device-tree overlay (`board_bringup\yolo_net_v4.dts`) is compiled on the board in Step 15; `releases\v4\shell.json` is the Kria app descriptor (the same for every app). Your `yolo_net_v4.bit.bin` should behave like the ready-made `releases\v4\yolo_net_v4.bit.bin`.

## Step 13 — Check the real network in C++ before the board
The C++ model of the accelerator (the HLS code itself, run on the PC) must reproduce the Python integer model **bit for bit** on the real blobs. This catches export and descriptor errors in minutes instead of on the board.
Copy the blobs to Windows. Use the shipped ones, or your own from Step 8 (from WSL: `$ cp -r ~/kv260_person_fpga/runs/fpga_blobs_person /mnt/c/code/blobs_csim`):
```powershell
PS> mkdir $REPO\runs\blobs_csim
PS> Copy-Item $REPO\models\person_dense\fpga_blobs\* $REPO\runs\blobs_csim        # shipped blobs
PS> $env:FPGA_BLOBS = "$REPO\runs\blobs_csim"
PS> cd $REPO\fpga_export
PS> vitis-run --mode hls --tcl run_net_real.tcl            # about 30 min at 1280x736; ends with "CSim done with 0 errors"
PS> py check_cpp_heads.py $env:FPGA_BLOBS
```
Expected output:
```
head1: 0 differing values of 22080
head2: 0 differing values of 88320
IDENTICAL
```
The test bench writes `head1.bin` and `head2.bin` into the blob folder (next to the `*_expected.bin` files). The folder `net_real_comp` created in `fpga_export` is scratch and can be deleted. If the result is not IDENTICAL, do not go to the board.
If csim stops with `'yolo_net.h' file not found`, the `hls_top` folder next to `fpga_export` is incomplete (the csim script adds its files from `..\hls_top`).

---

# Part D — The board (KV260)

## Step 14 — Copy the files to the board
```powershell
PS> cd $REPO
PS> scp releases\v4\yolo_net_v4.bit.bin releases\v4\shell.json board_bringup\yolo_net_v4.dts ubuntu@<ip>:~/
PS> scp -r models\person_dense\fpga_blobs ubuntu@<ip>:~/fpga_blobs_person
PS> scp -r board_bringup\host ubuntu@<ip>:~/host
```
For your own build use `yolo_bd_proj_v4\yolo_net_v4.bit.bin` (Step 12) and your own blobs (Step 8). The blob folder holds the network (`weights.bin`, `bias.bin`, `mult.bin`), one test frame (`input.bin`) and the expected result (`head1_expected.bin`, `head2_expected.bin`).

## Step 15 — Load the accelerator
```bash
board$ dtc -@ -I dts -O dtb -o ~/yolo_net_v4.dtbo ~/yolo_net_v4.dts            # once
board$ sudo mkdir -p /lib/firmware/xilinx/yolo_net_v4                            # once
board$ sudo cp ~/yolo_net_v4.bit.bin ~/yolo_net_v4.dtbo ~/shell.json /lib/firmware/xilinx/yolo_net_v4/    # once
board$ sudo xmutil listapps                        # before: yolo_net_v4 is listed; the Active_slot column shows which app is loaded (-1 = none)
board$ sudo xmutil unloadapp                       # unload the app that is loaded (the Kria default app)
board$ sudo xmutil loadapp yolo_net_v4             # repeat after every reboot, together with the unloadapp line
board$ sudo xmutil listapps                        # after: yolo_net_v4 must now show as the active app (slot 0)
board$ sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate          # must print 166666665
```
The folder name `yolo_net_v4` must match the name in the overlay's `firmware-name` and the `.bit.bin` file name. The overlay sets the PL clock (a 167 MHz request gives 166666665 Hz) and configures the AFI ports of the three HP masters.
If `xmutil loadapp` fails: the folder name differs from the file names, or not all three files are in `/lib/firmware/xilinx/yolo_net_v4/`. If the clock is not 166666665: the overlay was not applied (the app is not loaded).

## Step 16 — Contiguous DMA buffer
The accelerator reads and writes DDR by physical address, so the host needs a physically contiguous buffer. It is provided by a small kernel module, `fpga_dma_buf` (source: `board_bringup/kmod/`), which creates `/dev/fpga_dma_buf` and `/sys/class/misc/fpga_dma_buf/{phys_addr,size}`. You build it once on the board and load it once per boot.

Copy the source to the board (Windows):
```powershell
PS> scp -r $REPO\board_bringup\kmod ubuntu@<ip>:~/kmod
```
Build it on the board (needs the kernel headers of the running kernel and internet access for apt):
```bash
board$ sudo apt update && sudo apt install -y build-essential linux-headers-$(uname -r)
board$ cd ~/kmod && make                                   # creates fpga_dma_buf.ko
board$ ls -l fpga_dma_buf.ko
```
If apt cannot find `linux-headers-$(uname -r)`: list the available ones with `apt-cache search linux-headers | grep -i -E "xilinx|zynq|kria"`, install the one that matches `uname -r`, and run `make` again.

Load it:
```bash
board$ grep -i cma /proc/meminfo                           # CmaTotal must be larger than the buffer (131072 kB)
board$ sudo insmod ~/kmod/fpga_dma_buf.ko buf_size_kb=131072        # 128 MB; the network needs about 50 MB
board$ lsmod | grep fpga_dma_buf                           # must list the module
board$ dmesg | tail -2                                     # "fpga_dma_buf: allocated 134217728 bytes at phys 0x..."
board$ cat /sys/class/misc/fpga_dma_buf/phys_addr /sys/class/misc/fpga_dma_buf/size ; ls -l /dev/fpga_dma_buf
```
The module is gone after a reboot: repeat the `insmod` line (the `.ko` stays). If `insmod` says `Cannot allocate memory`, CMA is too small: use `buf_size_kb=65536` (enough for this network) or send me `dmesg | tail` and `grep -i cma /proc/meminfo`.

## Step 17 — Build the host program and run the network
```bash
board$ cd ~/host
board$ gcc -c reg_access.c dma_buffer.c && g++ -O2 -std=c++14 yolo_board.cpp reg_access.o dma_buffer.o -lpthread -o yolo_board
board$ sudo ./yolo_board ~/fpga_blobs_person --runs 20 --per-op
```
Expected output (person-only network):
```
first run: 264.71 ms
head1: 0 of 22080 values differ from the expected (C++/Python) result
head2: 0 of 88320 values differ from the expected (C++/Python) result
RESULT OK (bit-identical)
latency over 20 runs: min 264.71 ms, median 264.71 ms ...
per-operation time (ms): c0 31.47, c1 21.88, c2 17.94, c3 16.14, c4 15.40, pool2 1.53, c5 16.37, pool1 2.28, c6 65.25, c7 9.77, c8 16.37, head1 0.92, c10 1.15, up2 1.01, c11 45.79, head2 1.44
```
If it prints `TIMEOUT`: no bitstream is loaded, there is no clock (Step 15), or the control address differs (the design uses `0xA0000000`; override with `--ctrl <hex>`). If `dma_buffer_init: fopen phys_addr` fails: the kernel module is not loaded (Step 16). If the run finishes but values differ: note which head and how many values, and check that `HEAD_G` in `host/net_def.h` is 3 for the person-only blobs (the 80-class COCO blobs need `-DHEAD_G=32`).

## Step 18 — Measure power and energy
```bash
board$ grep . /sys/class/hwmon/*/name                 # find the folder whose name is ina260_u14 (here hwmon2)
board$ sudo ./yolo_board ~/fpga_blobs_person --seconds 30 --power /sys/class/hwmon/hwmon2/power1_input
```
It measures the board power for 3 s idle and then while running frames back to back for 30 s, and prints fps, the power difference and mJ per frame. Expected (person-only, v4):
```
sustained: 114 frames in 30.2 s = 3.78 fps (264.7 ms/frame)
board power: idle 3.50 W, running 4.15 W, difference 0.65 W -> 173.2 mJ per frame (difference), 1099.5 mJ (total)
```
Use the "above idle" values when you compare with another platform, and the same sensor and method on both sides.

## Step 19 — Decode the detections (Arm)
`person_decode.json` / `person_decode.h` (in the blob folder) hold the anchors, strides and head scales. For each of the two heads (stride 32 with 23x40 cells, stride 16 with 46x80 cells), 3 anchors with 6 values each:
`cx = (sigmoid(tx) + gx) * stride`, `cy = (sigmoid(ty) + gy) * stride`, `w = exp(tw) * anchor_w`, `h = exp(th) * anchor_h`, `score = sigmoid(obj) * sigmoid(cls)`, then non-maximum suppression.
Anchors (k-means, IoU 0.832): stride 32: (40,99) (49,117) (70,161); stride 16: (28,40) (28,67) (35,79). The head values are integers; the scales to convert them are in `person_decode.json`. Frames are 1280x736 letterboxed. The decode and NMS time at 1280x736 must be added to the FPGA latency when comparing platforms.

## Step 20 — Detect people in a video sequence: accuracy and latency per frame
Runs the real bitstream on frames of a MOT sequence, decodes and NMS-filters the result on the Arm cores (`host/decode_person.h`, same arithmetic as the training code), and scores it. You get detections, AP50/AP, TP/FP/FN and F1 per frame, latency per frame and an annotated video. Use MOT17-09-FRCNN (validation: not trained on, but used to pick `best.pt`) and MOT20-05 (test: never used in training), and report MOT20-05 as the unbiased number. Needs the datasets of Step 6 for these two sequences. 200 frames take 0.6 GB per sequence and about 1 minute on the board.

**1. Prepare the frames (WSL).** Letterboxes the frames to 1280x736 as in training and writes everything the board needs:
```bash
$ source ~/venv/bin/activate; cd ~/kv260_person_fpga     # the environment of Step 3 and the repository (adjust the path)
$ python3 demo/prep_frames.py --seq MOT17-09-FRCNN --mot17 data/MOT17 --out demo_run/MOT17-09 --count 200
$ python3 demo/prep_frames.py --seq MOT20-05 --mot20 data/MOT20 --out demo_run/MOT20-05 --count 200
```
`--count 0` takes the whole sequence, `--start N` the first frame, `--step N` every N-th frame.

**2. Copy to the board and run (Steps 14-16 done, accelerator loaded).**
```bash
$ scp -r demo_run/MOT17-09 demo_run/MOT20-05 ubuntu@<ip>:~/
board$ cd ~/host && gcc -c reg_access.c dma_buffer.c && g++ -O2 -std=c++14 yolo_board.cpp reg_access.o dma_buffer.o -lpthread -o yolo_board
board$ mkdir -p ~/out_MOT17-09 ~/out_MOT20-05
board$ sudo ./yolo_board ~/fpga_blobs_person --frames ~/MOT17-09 --out ~/out_MOT17-09
board$ sudo ./yolo_board ~/fpga_blobs_person --frames ~/MOT20-05 --out ~/out_MOT20-05
```
It first repeats the bit-exact check of Step 17 (expect `RESULT OK`), then prints a line every 20 frames and writes `detections.csv` and `timings.csv` (`--max-frames N` stops early).

**3. Score and make the video (WSL).** The video needs OpenCV, which is not in the environment of Step 3 (once):
```bash
$ pip install opencv-python-headless
$ scp -r ubuntu@<ip>:~/out_MOT17-09 ubuntu@<ip>:~/out_MOT20-05 demo_run/
$ python3 demo/eval_video.py --run demo_run/MOT17-09 --results demo_run/out_MOT17-09 --mot17 data/MOT17 --thr 0.5
$ python3 demo/eval_video.py --run demo_run/MOT20-05 --results demo_run/out_MOT20-05 --mot20 data/MOT20 --thr 0.5
```
Each results folder gets `summary.txt` (AP50/AP, precision/recall/F1, latency mean/median/p95), `per_frame.csv`, `latency.png`, `stills/` and `demo.mp4` (green box = matches a ground-truth person, red = no match; the title bar shows frame, accelerator ms, TP/FP/FN, F1). `--thr` is the score threshold for the per-frame counts and the video (0.5 gives far fewer false alarms than 0.3); AP50/AP do not depend on it. The AP50 over a subset of frames is not exactly the AP50 of the whole sequence.

Expected on the board with `--thr 0.5` (200 frames each): MOT17-09 F1 about 62% (precision 61%, recall 64%), decode + NMS about 5.6 ms; MOT20-05 precision about 97%, recall about 44%, decode + NMS about 52 ms. MOT20-05 has about 200 people per frame but the detector returns at most 100 boxes per frame (the COCO convention used in training and evaluation), so its recall cannot exceed about 50%; its decode time is higher because a crowded scene leaves many candidate boxes for NMS.

The latency figures are accelerator time (about 264.7 ms, constant) and decode + NMS (varies with the number of candidates); reading and converting the frame on the Arm cores is listed separately in `summary.txt` because a camera pipeline would do it differently. `demo/test_decode.cpp` checks the decode on the PC against the test frame (`g++ -O2 -std=c++14 -Iboard_bringup/host demo/test_decode.cpp -o test_decode`).

---

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `torch.cuda.is_available()` prints False | NVIDIA driver on Windows missing or old (Step 1); training then runs on the CPU, very slowly |
| training: CUDA out of memory | `--batch 1 --accum 8` |
| `KeyError: 'ws'` in `export_person.py` | an old `fpga_quant.py` is on the path; use the one in `fpga_export/` |
| csim: `'yolo_net.h' file not found` | `hls_top` next to `fpga_export` is missing or incomplete |
| Vivado: PS preset missing / board part warning | Kria KV260 board files not installed (Step 4) |
| WNS < 0 in `timing_summary.rpt` | v4 has only +0.019 ns of slack; lower the clock (Step 11) |
| `dma_buffer_init: fopen phys_addr` | `fpga_dma_buf.ko` not loaded (Step 16) |
| `TIMEOUT` right after start | bitstream not loaded (`sudo xmutil listapps`, `sudo xmutil loadapp yolo_net_v4`), or the clock is not 166666665 |
| hardware AP50 about 4 lower than the training model | the model was trained with leaky-before-saturate; train with `--hw-leaky 1` (the default) |
| GitHub: `Repository not found` on push | repo name wrong, or Git signed in with another account; remove the `git:https://github.com` entry in Windows Credential Manager and push again |

## Notes
* Tool versions: Vitis HLS and Vivado 2025.2, Ubuntu 20.04 on WSL2, Python 3.8+, Ubuntu image for the KV260, part `xck26-sfvc784-2LV-c`.
* Accelerator history: v1 371 ms -> v2 340.6 ms -> v3 342.7 ms (no gain) -> **v4 274.4 ms** (COCO network) / **264.7 ms** (person-only heads, same bitstream). Details in `hls_top/README.md`.
* The per-layer times used by the sparsity estimator (`training/delta_hw.py`, `V4_MS`) are these person-only board times.
* Not in this branch yet: the ARM int8 baseline (ONNX Runtime / TFLite), the sparse FPGA design (change detection and tile skipping in HLS). Known small slack in timing (+0.019 / +0.010 ns).
