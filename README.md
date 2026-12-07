# Quantised YOLOv3-tiny (person only) with temporal sparsity on the Kria KV260

PhD research code: a quantised YOLOv3-tiny (int:10:8:16 = 10-bit activations, 8-bit per-channel weights, 16-bit heads in training, 10-bit heads in the hardware) for pedestrian detection, running on the Kria KV260 (Zynq UltraScale+ XCK26) at 1280x736 letterbox. Decision gates of the study: **the FPGA must beat an optimised int8 ARM baseline** and **power must be measured** on the board.

This README is the single entry point: it takes you from an empty PC and an unopened KV260 to measured numbers. Each folder has its own README with the details; this file gives the order and the exact commands.

## 1. Results so far (v4 bitstream, 166.7 MHz)

| | COCO network (80 classes) | Person-only network |
|---|---|---|
| Latency per 1280x736 frame | 274.4 ms (3.64 fps) | **264.7 ms (3.78 fps)** |
| Board power above idle (INA260, 30 s) | +0.68 W | +0.65 W (idle 3.50 W, running 4.15 W) |
| Energy per frame above idle | 185.7 mJ | **173.2 mJ** |
| Output vs. Python/C++ integer model | bit-identical | bit-identical |
| Accuracy (MOT17-09, AP50 / AP) | not measured with the hardware model | 68.6 / 30.2 (hardware integer model); 69.0 in the training model (56.1 before fine-tuning, COCO weights with converted heads) |
| Accuracy (MOT20-05, AP50) | | about 44 (training model) |

Largest layers of the 264.7 ms: c6 65.3 ms, c11 45.8 ms, c0 31.5 ms, c1 21.9 ms (c0/c1 are slower than their MAC count suggests: per-tile overhead). Temporal sparsity (skipping unchanged blocks) gives at most about 1.2-1.3x on a static scene (MOT17-09) and about 1.0x on a crowded one (MOT20-05), before the cost of change detection.

FPGA implementation of v4 (Vivado 2025.2, `releases/v4/reports/`): 45 079 LUT (38.5 %), 52 183 FF (22.3 %), 994 DSP (79.7 %), 48 URAM (75 %), 16 BRAM tiles (11.1 %); timing met at 6.000 ns (WNS +0.019 ns, WHS +0.010 ns: very little slack).

## 2. Repository layout

| folder | what |
|---|---|
| `training/` | PyTorch code and the COCO starting checkpoint (`yolov3_tiny_coco_01.h5`), QAT fine-tuning for person-only (`train_person.py`), temporal-sparsity measurement (`delta_person.py`, `delta_hw.py`), PTQ study. `train_person_run/` holds the checkpoint used for the results above. See `training/README.md` |
| `fpga_export/` | trained model -> integer blobs for the board (`export_person.py` person-only, `export_fpga.py` COCO), bit-exact numpy model of the hardware, csim on the real network. See `fpga_export/README.md` |
| `hls_top/` | Vitis HLS source of the accelerator `yolo_net` (sequencer + 3x3 engine + 1x1 engine + resample), csim/csynth/IP-export scripts. See `hls_top/README.md` |
| `board_bringup/` | Vivado block-design script, device-tree overlay, Linux host program `yolo_board` (latency, per-layer times, power, bit-exact check). See `board_bringup/README.md` |
| `releases/v4/` | **ready-made results of the v4 build**: bitstream (`yolo_net_v4.bit.bin`), `.xsa`, exported HLS IP, device-tree overlay, `shell.json`, and the synthesis / implementation / timing / utilization / power reports. See `releases/v4/README.md` |

Not in the repo yet: the source of the Linux kernel module `fpga_dma_buf` (see step 11) and the ARM int8 baseline.

## 3. The whole flow in one picture

```
 MOT17 + MOT20 + COCO weights
        | (1-4)  training/train_person.py            WSL2 Ubuntu, NVIDIA GPU        -> best.pt
        v
 best.pt --(5)--> training/delta_person.py            temporal-sparsity estimate     -> tables
        | (6)  fpga_export/export_person.py           WSL2 (numpy + torch)           -> fpga_blobs_person/
        v
 hls_top/*.cpp --(7) csim, (8) csynth + IP export     Windows, Vitis HLS 2025.2      -> export.zip (IP)
        | (9) board_bringup/vivado/build_bd.tcl       Windows, Vivado 2025.2         -> yolo_net.bit, .xsa
        | (10) bootgen + dtc + xmutil                 Windows -> KV260               -> loaded accelerator
        v
 fpga_blobs_person + hls_top  --(12) csim on real blobs, check_cpp_heads.py          -> IDENTICAL
        | (13) board_bringup/host/yolo_board          KV260 Ubuntu, root             -> latency, power, RESULT OK
```

You can skip steps 7-10 by using the files in `releases/v4/` (see 4).

## 4. Shortcut: use the ready-made v4 build (no Vitis HLS / Vivado needed)

1. Get the blobs: either the person-only blobs from step 6, or any `fpga_blobs*` folder.
2. Load `releases/v4/yolo_net_v4.bit.bin` on the board as described in step 10.3-10.4 (device-tree overlay and `shell.json` are in the same folder; compile the overlay on the board).
3. Continue with step 11 (kernel module) and step 13 (run).

The checksums of the files are in `releases/v4/MD5SUMS`.

## 5. Requirements

| | |
|---|---|
| PC | Windows 11, about 100 GB free disk, 16 GB RAM or more |
| Training | **WSL2 with Ubuntu 20.04** (any recent Linux is fine), Python 3.8+, an NVIDIA GPU with at least 4 GB (tested: NVIDIA T400 4 GB; peak 1.9 GB). Without a GPU everything runs but training is about 50x slower |
| FPGA tools | **AMD Vitis HLS 2025.2 and Vivado 2025.2** (same version), `vitis-run`, `vivado`, `bootgen` on the PATH (open the "Vivado 2025.2 Tcl shell"/command prompt or add `<install>\Vivado\2025.2\bin`). The **Kria KV260 board files** must be installed in Vivado (Tools > Settings > Board Repository; board part `xilinx.com:kv260_som:part0:1.4`) |
| Board | Kria KV260 Starter Kit with the **Ubuntu Kria image**, network access (ssh), `gcc g++ device-tree-compiler`; a build tool for the kernel module (kernel headers of the running kernel) |
| Data | MOT17 and MOT20 (train splits), optionally COCO val2017 (step 2) |
| Python packages | `training/requirements.txt` (numpy, pillow, pycocotools, torch) |

Why Windows for the FPGA tools and WSL for Python: this is how the project was developed. Copying the blobs from WSL to Windows is one `cp` (step 12). Nothing prevents running all of it on Linux.

## 6. Step by step

Conventions: `$` = WSL/Linux bash, `PS>` = Windows PowerShell, `board$` = KV260 shell (ssh).

### Step 1. Get the code (WSL and Windows)
```bash
$ cd ~ && git clone https://github.com/ebeh389/KV260_Sparsity.git kv260_sparsity
```
```powershell
PS> cd C:\code ; git clone https://github.com/ebeh389/KV260_Sparsity.git kv260_sparsity
```
Two clones: the WSL one is for training and export (fast disk), the Windows one is for Vitis/Vivado. Keep the folder names `hls_top`, `fpga_export`, `board_bringup`, `training`, `releases` side by side; the scripts use relative paths.

### Step 2. Data (WSL, into `~/kv260_sparsity/training/`)
```
training/
  yolov3_tiny_coco_01.h5        already in the repo (COCO-trained starting weights)
  yolov3_pytorch/               already in the repo (PyTorch YOLOv3-tiny)
  MOT17/train/MOT17-02-FRCNN/{img1,gt/gt.txt,seqinfo.ini}   ... also -04, -05, -09, -10, -11, -13 (FRCNN copies only)
  MOT20/train/MOT20-01/{img1,gt/gt.txt,seqinfo.ini}         ... also -02, -03, -05
  val2017/  instances_val2017.json  val500/                  optional (COCO person replay, original-model study)
```
Download the train splits from https://motchallenge.net/data/MOT17/ and https://motchallenge.net/data/MOT20/ (zip files, several GB; the train split has public ground truth, no registration needed) and unzip them so that `MOT17/train/MOT17-02-FRCNN/seqinfo.ini` and `MOT20/train/MOT20-01/seqinfo.ini` exist. COCO val2017 (optional): https://cocodataset.org/#download (`val2017.zip`, `annotations_trainval2017.zip`); `val500/` = any 500 of the val2017 images. Split used in the paper: train MOT17-02, -04 and MOT20-01, -02, -03 (+ COCO person replay); validation MOT17-09 (picks `best.pt`); final test MOT20-05.

### Step 3. Python environment (WSL)
```bash
$ cd ~/kv260_sparsity/training
$ python3 -m venv ~/venv && source ~/venv/bin/activate
$ pip install -r requirements.txt            # then a CUDA build of torch, see pytorch.org if the line below prints False
$ python3 -c "import torch; print(torch.cuda.is_available())"     # must print True for training
```

### Step 4. Train the person-only network (WSL, about 1 h on a T400)
Everything is run from `training/` (the scripts import each other and look for data in the current folder).
```bash
$ cd ~/kv260_sparsity/training
# 3-minute check that data and GPU work:
$ python3 train_person.py --iters 40 --batch 2 --accum 1 --val-every 20 --val-stride 40 --test-stride 400 --gate-frames 20 --out ~/train_test
# real run (6000 iterations; use --batch 1 --accum 8 if the GPU runs out of memory):
$ python3 train_person.py --iters 6000 --coco-replay 0.15 --gate-prob 0.5 --out ~/train_person_run 2>&1 | tee ~/train_person_run.log
```
Output `~/train_person_run/best.pt` (plus `anchors.json`, `calib_scales_person.json`, `history.json`). The model is trained in the arithmetic order of the hardware (saturate to 10 bit, then leaky ReLU: `--hw-leaky 1`, the default; checkpoints record the flag). **Shortcut:** `training/train_person_run/best.pt` in this repo is the checkpoint used for all results in section 1 (it came from a run with the earlier leaky-first order that was then fine-tuned for 2500 iterations with the hardware order); you can start at step 5 or 6 with it. A fresh run with the current default should give a similar model, but the exact numbers above belong to the shipped checkpoint.

### Step 5. Temporal-sparsity measurement (WSL, optional for the board flow)
```bash
$ cd ~/kv260_sparsity/training
$ python3 delta_person.py --ckpt ~/train_person_run/best.pt --seqs MOT17-09-FRCNN --max-frames 300 --thresholds 16,32,64 --tiles r16+e,r16+e:k4 2>&1 | tee ~/delta_person_09.log
$ python3 delta_person.py --ckpt ~/train_person_run/best.pt --seqs MOT20-05      --max-frames 300 --thresholds 16,32,64 --tiles r16+e,r16+e:k4 2>&1 | tee ~/delta_person_05.log
```
One sequence per call. Prints dense and gated AP50, the share of MACs skipped, and the estimated board latency using the per-layer times measured on the board (change-detection overhead not included).

### Step 6. Export the network to integer blobs (WSL)
```bash
$ cd ~/kv260_sparsity/training
$ python3 ../fpga_export/export_person.py --ckpt ~/train_person_run/best.pt --out-dir ~/fpga_blobs_person --seq MOT17-09-FRCNN 2>&1 | tee ~/export_person.log
```
Writes `weights.bin bias.bin mult.bin input.bin size_hw.txt quant_info.json head1_expected.bin head2_expected.bin person_decode.json person_decode.h`. The end of the log has a table of AP50/AP: training model and hardware integer model (expect them within about 0.5 AP50: 69.0 vs 68.6 with the shipped checkpoint). Without a GPU add nothing; it falls back to CPU.
Heads: 18 channels (3 anchors x [tx ty tw th obj cls]) padded to 24 (`HEAD_G = 3`); the accelerator reads the group count from its descriptors, so the same bitstream runs the COCO network (`HEAD_G=32`) and the person-only one.

### Step 7. HLS csim with random weights (Windows, Vitis HLS 2025.2)
```powershell
PS> cd C:\code\kv260_sparsity\hls_top
PS> vitis-run --mode hls --tcl run_net.tcl        # csim (64x96 input, random weights) + csynth
```
The csim part checks every layer against an integer reference (1-2 min).

### Step 8. HLS synthesis and IP export (Windows, same folder)
`run_net.tcl` already did the C synthesis (target 5.6 ns; reported estimate 5.08 ns; about 10-20 min). Now export the IP with Vivado place and route (about 30-60 min):
```powershell
PS> vitis-run --mode hls --tcl run_impl_net.tcl   # -> net_comp\hls\impl\export.zip
```
Expected (reports for v4 in `releases/v4/reports/`): the HLS estimate is 948 DSP, 48 URAM, 91 BRAM_18K; the implemented system in step 9 uses 994 DSP, 48 URAM, 45 k LUT. The ready-made IP of the v4 build is `releases/v4/yolo_net_ip_export.zip`.

### Step 9. Vivado block design, synthesis, implementation, bitstream (Windows)
```powershell
PS> cd C:\code\kv260_sparsity
PS> mkdir ip_yolo_net ; Expand-Archive hls_top\net_comp\hls\impl\export.zip -DestinationPath ip_yolo_net
PS> vivado -mode batch -source board_bringup\vivado\build_bd.tcl -tclargs C:\code\kv260_sparsity\ip_yolo_net C:\code\kv260_sparsity\yolo_bd_proj_v4
```
The script builds: Zynq PS with PL clock 166.667 MHz (IOPLL 1000 MHz / 6), `yolo_net` at control address `0xA0000000` (64 KB), SmartConnects from the three data ports to the PS HP ports (gmem0 reads -> HP0, gmem1 weights/bias/mult + gmem3 plan -> HP1, gmem2 writes -> HP2), runs synthesis and implementation and writes `yolo_net.bit`, `yolo_bd.xsa`, `timing_summary.rpt`, `utilization.rpt` into the project folder (about 30-60 min). **Check `timing_summary.rpt`: all timing constraints must be met.** v4 has WNS +0.019 ns / WHS +0.010 ns, so a different tool version or small source change can fail timing: if so, lower the clock (`FREQMHZ` in `build_bd.tcl` and `assigned-clock-rates` in the overlay) or ask for help with the HLS target.

### Step 10. Make the files the board loads, and load them
10.1 On the PC (Vivado command prompt, in the project folder):
```powershell
PS> cd C:\code\kv260_sparsity\yolo_bd_proj_v4
PS> Copy-Item ..\releases\v4\yolo.bif .                  # one line: all:{ yolo_net.bit }
PS> bootgen -arch zynqmp -image yolo.bif -w -o yolo_net_v4.bit.bin
```
10.2 Copy to the board: `yolo_net_v4.bit.bin`, `board_bringup\yolo_net_v4.dts` (same as `releases/v4/yolo_net_v4.dts`) and `releases\v4\shell.json`:
```powershell
PS> scp yolo_net_v4.bit.bin ..\board_bringup\yolo_net_v4.dts ..\releases\v4\shell.json ubuntu@<board-ip>:~/
```
10.3 On the board (install the compiler once: `sudo apt install device-tree-compiler`):
```bash
board$ dtc -@ -I dts -O dtb -o ~/yolo_net_v4.dtbo ~/yolo_net_v4.dts
board$ sudo mkdir -p /lib/firmware/xilinx/yolo_net_v4
board$ sudo cp ~/yolo_net_v4.bit.bin ~/yolo_net_v4.dtbo ~/shell.json /lib/firmware/xilinx/yolo_net_v4/
board$ sudo xmutil unloadapp                 # unload whatever app is loaded (the Kria default is the smart-camera app)
board$ sudo xmutil loadapp yolo_net_v4
board$ sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate        # expect 166666665
```
Reload the app after every reboot (`sudo xmutil loadapp yolo_net_v4`). The overlay sets the PL clock to 167 MHz (which yields 166666665 Hz) and configures the AFI ports for the three HP masters.
`shell.json` is the same for every Kria app (`{"shell_type" : "XRT_FLAT", "num_slots" : "1"}`); `releases/v4/shell.json` is a copy.

### Step 11. Contiguous DMA buffer on the board (once per boot)
The accelerator reads and writes DDR through physical addresses, so the host needs a physically contiguous buffer. This is done by a small kernel module `fpga_dma_buf.ko` that exposes `/dev/fpga_dma_buf` and `/sys/class/misc/fpga_dma_buf/{phys_addr,size}` (the host code `board_bringup/host/dma_buffer.c` reads those):
```bash
board$ sudo insmod ~/kmod/fpga_dma_buf.ko buf_size_kb=131072       # 128 MB; the 1280x736 network needs about 50 MB
board$ lsmod | grep fpga_dma_buf
```
**Gap:** the source of this module and the CMA reservation it relies on are not in this repository yet; they exist on the board in `~/kmod`. Copy that folder into the repo (`board_bringup/kmod/`) and add its build command (`make` against the kernel headers of the running kernel) so that a new user can reproduce this step.

### Step 12. Verify the exported network in C++ before touching the board (Windows)
```powershell
PS> cd C:\code\kv260_sparsity\fpga_export
PS> cp -r \\wsl$\Ubuntu-20.04\home\<you>\fpga_blobs_person C:\code\fpga_blobs_person      # from WSL; or: cp -r ~/fpga_blobs_person /mnt/c/code/ in WSL
PS> $env:FPGA_BLOBS = "C:\code\fpga_blobs_person"
PS> vitis-run --mode hls --tcl run_net_real.tcl      # csim of the full network on the real blobs, about 30 min at 1280x736
PS> python check_cpp_heads.py C:\code\fpga_blobs_person
```
Expected: `head1: 0 differing values of 22080`, `head2: 0 differing values of 88320`, `IDENTICAL`. The csim project `net_real_comp` created in the current folder is scratch and can be deleted. If it is not IDENTICAL, do not go to the board.

### Step 13. Run on the board
```powershell
PS> scp -r C:\code\fpga_blobs_person ubuntu@<board-ip>:~/fpga_blobs_person
PS> scp -r C:\code\kv260_sparsity\board_bringup\host ubuntu@<board-ip>:~/host
```
```bash
board$ cd ~/host
board$ gcc -c reg_access.c dma_buffer.c && g++ -O2 -std=c++14 yolo_board.cpp reg_access.o dma_buffer.o -lpthread -o yolo_board
board$ sudo ./yolo_board ~/fpga_blobs_person --runs 20 --per-op
```
Expected: `RESULT OK (bit-identical)`, `264.71 ms` for the person-only network (274.4 ms for the COCO network) and a per-operation table. Power (INA260 sensor; find the number with `grep . /sys/class/hwmon/*/name`, the one named `ina260_u14`):
```bash
board$ sudo ./yolo_board ~/fpga_blobs_person --seconds 30 --power /sys/class/hwmon/hwmon2/power1_input
```
Prints idle power (3 s before), power while running back to back, the difference and mJ per frame. Use "above idle" numbers for comparisons with the ARM baseline, and the same sensor and method for both.
If it prints TIMEOUT: wrong control base (the script uses `0xA0000000`; override with `--ctrl`), no bitstream loaded, or no clock. If the result differs but the run finishes: note which head and how many values differ.

### Step 14. Decode the detections (ARM side)
`person_decode.json` / `person_decode.h` (in the blob folder) hold the anchors, strides and head scales. Decode as: `cx = (sigmoid(tx) + gx) * stride`, `w = exp(tw) * anchor_w`, `score = sigmoid(obj) * sigmoid(cls)`, then NMS. k-means anchors (IoU 0.832): head0 (stride 32) (40,99) (49,117) (70,161); head1 (stride 16) (28,40) (28,67) (35,79). The decode and NMS time at 1280x736 must be added to the FPGA latency when comparing with the ARM baseline.

## 7. Common problems

| symptom | cause / fix |
|---|---|
| `KeyError: 'ws'` in `export_person.py` | an old `fpga_quant.py` is next to it; use the one in `fpga_export/` |
| csim `'yolo_net.h' file not found` | the folder `hls_top/` next to `fpga_export/` is missing or incomplete (the csim scripts add files from `../hls_top`) |
| Vivado: PS preset missing / board part warning | Kria KV260 board files not installed |
| WNS < 0 in `timing_summary.rpt` | v4 has only +0.019 ns of slack; see step 9 |
| `dma_buffer_init: fopen phys_addr` | `fpga_dma_buf.ko` not loaded (step 11) |
| board freezes or TIMEOUT right after start | bitstream not loaded (`xmutil listapps`, `xmutil loadapp yolo_net_v4`), or clock not 166666665 |
| hardware AP50 about 4 lower than the training model | the model was trained with leaky-before-saturate; train with `--hw-leaky 1` (default now) |

## 8. Version history of the accelerator

v1 371 ms (142.9 MHz) -> v2 340.6 ms (row prefetch, loop-level dataflow in the 3x3 engine) -> v3 342.7 ms (software-pipelined regions: no gain overall, kept for the 1x1 engine) -> **v4 274.4 ms** (166.7 MHz, `RD_AHEAD` 12, address arithmetic by addition) -> person-only heads on v4: **264.7 ms**. Details in `hls_top/README.md`.

## 9. Open items

* Source of the kernel module `fpga_dma_buf` (and its CMA reservation) into `board_bringup/kmod/`.
* ARM int8 baseline (ONNX Runtime run so far; TFLite/XNNPACK pending) at 1280x736 on the person-only network, with decode/NMS and the same power method.
* Reduce the per-tile overhead of c0/c1 (about 40-60 ms potential); skip logic only if temporal sparsity becomes a main claim.
* Timing slack of v4 is very small (+0.019 / +0.010 ns).
