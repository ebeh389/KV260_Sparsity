# 04 — Run on the KV260: load the accelerator, run the network, measure latency and power

Needs the board prepared as in docs/01 section 5. You can use the ready-made files (`releases/v4/`, `models/person_dense/fpga_blobs/`) without any build or training.
`<ip>` = the board's IP address. PowerShell commands run on the PC in the repo root (`C:\code\kv260_person_fpga`), `board$` commands on the board.

## Step 1. Copy the files to the board
```powershell
PS> cd C:\code\kv260_person_fpga
PS> scp releases\v4\yolo_net_v4.bit.bin releases\v4\shell.json board_bringup\yolo_net_v4.dts ubuntu@<ip>:~/
PS> scp -r models\person_dense\fpga_blobs ubuntu@<ip>:~/fpga_blobs_person
PS> scp -r board_bringup\host ubuntu@<ip>:~/host
```
(For your own build use `yolo_bd_proj_v4\yolo_net_v4.bit.bin` from docs/03 and your own blobs.) The blob folder holds the network (`weights.bin`, `bias.bin`, `mult.bin`), one test frame (`input.bin`) and the expected result (`head1_expected.bin`, `head2_expected.bin`).

## Step 2. Load the accelerator (repeat after every reboot, from the second command on)
```bash
board$ dtc -@ -I dts -O dtb -o ~/yolo_net_v4.dtbo ~/yolo_net_v4.dts            # once
board$ sudo mkdir -p /lib/firmware/xilinx/yolo_net_v4                            # once
board$ sudo cp ~/yolo_net_v4.bit.bin ~/yolo_net_v4.dtbo ~/shell.json /lib/firmware/xilinx/yolo_net_v4/    # once
board$ sudo xmutil unloadapp                       # unload the app that is loaded (the Kria default app)
board$ sudo xmutil loadapp yolo_net_v4
board$ sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate          # must print 166666665
```
The folder name (`yolo_net_v4`) must equal the name in `firmware-name`/the `.bit.bin` file. The overlay sets the PL clock (167 MHz request gives 166666665 Hz) and configures the AFI ports of the three HP masters.

## Step 3. Contiguous buffer (once per boot)
The accelerator reads and writes DDR by physical address, so the host needs a physically contiguous buffer, provided by the kernel module `fpga_dma_buf`:
```bash
board$ sudo insmod ~/kmod/fpga_dma_buf.ko buf_size_kb=131072        # 128 MB; the network needs about 50 MB
board$ lsmod | grep fpga_dma_buf
```
**The module source is not in this repository yet** (see `board_bringup/kmod/README.md`): you need the `~/kmod` folder from the author's board, or it must be added to the repository first.

## Step 4. Build and run the host program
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
If it prints TIMEOUT: no bitstream loaded, no clock (step 2), or a different control address (`--ctrl <hex>`; the design uses `0xA0000000`). If `dma_buffer_init: fopen phys_addr` fails: the kernel module is not loaded (step 3). If the run finishes but values differ: write down which head and how many values.

## Step 5. Power and energy
```bash
board$ grep . /sys/class/hwmon/*/name                 # find the folder whose name is ina260_u14 (here: hwmon2)
board$ sudo ./yolo_board ~/fpga_blobs_person --seconds 30 --power /sys/class/hwmon/hwmon2/power1_input
```
It measures the board power for 3 s idle and then while running frames back to back for 30 s, and prints frames per second, the power difference and mJ per frame. Expected (person-only, v4):
```
sustained: 114 frames in 30.2 s = 3.78 fps (264.7 ms/frame)
board power: idle 3.50 W, running 4.15 W, difference 0.65 W -> 173.2 mJ per frame (difference), 1099.5 mJ (total)
```
Use "above idle" values when you compare with another platform, and always the same sensor and method for both sides.

## Step 6. Decode the detections (Arm)
`person_decode.json` / `person_decode.h` (in the blob folder) hold the anchors, strides and head scales. For each of the two heads (stride 32 with 23x40 cells and stride 16 with 46x80 cells), 3 anchors, 6 values each:
`cx = (sigmoid(tx) + gx) * stride`, `cy = (sigmoid(ty) + gy) * stride`, `w = exp(tw) * anchor_w`, `h = exp(th) * anchor_h`, `score = sigmoid(obj) * sigmoid(cls)`, then non-maximum suppression.
Anchors (k-means, IoU 0.832): stride 32: (40,99) (49,117) (70,161); stride 16: (28,40) (28,67) (35,79). Raw head values are integers with the scales in `person_decode.json`. Frames are 1280x736 letterboxed. The decode and NMS time at 1280x736 must be added to the FPGA latency when comparing platforms.

## Troubleshooting
| symptom | cause |
|---|---|
| `xmutil loadapp` fails | folder name differs from the file names, or the three files are not all in `/lib/firmware/xilinx/yolo_net_v4/` |
| clock is not 166666665 | overlay not applied (app not loaded), or the `.dts` clock rate was changed |
| `TIMEOUT` right after start | bitstream not loaded, or a wrong build |
| head values differ or the sizes do not match the blob files | the host was built for a different head size: `HEAD_G` in `board_bringup/host/net_def.h` is 3 (person-only, 24 channels) by default; the COCO blobs need `-DHEAD_G=32` |
