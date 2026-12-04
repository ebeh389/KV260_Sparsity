# fpga_export — trained network -> integer blobs for the `hls_top` accelerator, csim check, board input

Takes the BN-folded float network, quantises it exactly the way the hardware computes, writes the binary files the FPGA design reads, and checks the C++ model of the accelerator against a bit-exact Python model.

## Environments (three, do not mix them)
| step | where | needs |
|---|---|---|
| A. export + accuracy check | **WSL2 Ubuntu 20.04** (the `~` folder of the training work) | Python 3.8+, `numpy pillow pycocotools torch` (torch CPU is enough, GPU is faster), the scripts of `../training/` |
| B. csim of the accelerator on the real blobs | **Windows PowerShell**, Vitis HLS / `vitis-run` 2025.2 | `hls_top/` as the sibling folder of this one |
| C. run on the board | **KV260, Ubuntu (ssh), as root** | the bitstream loaded (see `../board_bringup/README.md`), `fpga_dma_buf.ko` loaded |

Folder layout needed: `hls_top/`, `fpga_export/`, `board_bringup/`, `training/` side by side (as in the repo). For A copy `export_person.py` and `fpga_quant.py` into the folder that holds the training scripts (`train_person.py`, `ptq_coco.py`, `eval_coco.py`, `MOT17/`, `yolov3_pytorch/`, ...), or add them to `PYTHONPATH`.

| file | what |
|---|---|
| `export_person.py` | **person-only network** (`best.pt` from `training/train_person.py`) -> blobs; scores the bit-exact integer model on a MOT sequence; writes the decode parameters (anchors, head scales) |
| `export_fpga.py` | the same for the original COCO network (`.h5`, 255-channel heads) |
| `fpga_quant.py` | the quantiser and a bit-exact numpy model of the hardware arithmetic (no torch) |
| `net_tb_real.cpp`, `run_net_real.tcl` | Vitis csim of `yolo_net` on the exported blobs -> `head1.bin`, `head2.bin` |
| `check_cpp_heads.py` | compares those with the Python integer model (must print IDENTICAL) |
| `make_plan.cpp` | writes `plan_<H>x<W>.bin` (descriptor table for the board) and `layout_<H>x<W>.txt` |
| `selftest_export.py` | self test with random layers (no model needed) |

## Person-only network: step by step
**A. Export (WSL)** — from the folder with the training scripts:
```bash
cd ~
python3 export_person.py --ckpt ~/train_person_run/best.pt --out-dir ~/fpga_blobs_person --seq MOT17-09-FRCNN 2>&1 | tee ~/export_person.log
```
Writes `weights.bin bias.bin mult.bin size_hw.txt quant_info.json input.bin head1_expected.bin head2_expected.bin person_decode.json person_decode.h` (input = one frame of `--seq`, `--test-frame 100`). Prints per layer the output range and the `mult` range (warnings if `mult` is small: rounding error of the int16 multiplier), then a per-layer error table (training model vs hardware model on the test frame), then the AP50/AP of the hardware integer model next to the training-time model on `--eval-frames` frames, with diagnostic rows (exact head multiplier, exact multiplier in all layers).
Head layout: 18 channels per head (3 anchors x [tx ty tw th objectness class]) padded to 24 (`HEAD_G = 3` in `hls_top/net_def.h`; the engines read the group count from the descriptors, so the COCO bitstream is unchanged).

**B. csim on the real blobs (Windows PowerShell)** — copy `fpga_blobs_person` to the Windows side first (e.g. `C:\code\...\fpga_blobs_person`):
```powershell
$env:FPGA_BLOBS = "C:\full\path\fpga_blobs_person"
vitis-run --mode hls --tcl C:\path\to\fpga_export\run_net_real.tcl
python C:\path\to\fpga_export\check_cpp_heads.py $env:FPGA_BLOBS     # -> IDENTICAL
```
At 1280x736 the C++ model is slow (minutes). `check_cpp_heads.py` infers the head channel count from the file size (24 here, 256 for COCO).

**C. Board (KV260 shell, root)** — copy `fpga_blobs_person/` and `board_bringup/host/` to the board:
```bash
sudo insmod ~/kmod/fpga_dma_buf.ko buf_size_kb=131072          # once per boot
cd ~/host && gcc -c reg_access.c dma_buffer.c && g++ -O2 -std=c++14 yolo_board.cpp reg_access.o dma_buffer.o -lpthread -o yolo_board
sudo ./yolo_board ~/fpga_blobs_person --runs 20 --per-op        # expects: RESULT OK (bit-identical)
```
Power: `--seconds 30 --power /sys/class/hwmon/hwmon2/power1_input` (the INA260 sensor; check the number with `grep . /sys/class/hwmon/*/name`).

## Original COCO network (255-channel heads)
```bash
python3 export_fpga.py --float-model yolov3_tiny_coco_01.h5 --repo-dir ~/yolov3_pytorch --size 1280 --height 736 \
        --calib-dir val2017 --exclude-list list400.txt --calib-images 200 --test-image <an image> --out-dir fpga_blobs
```
then B and C as above with `fpga_blobs`; set `-DHEAD_G=32` for the csim / host build (`net_def.h`).
Optional COCO check at 416: add `--ann instances_val2017.json --list list400.txt --images-dir val2017` and use `--size 416` without `--height`.

## Quantisation (int:10:8:16 in training, 10-bit tensors in the current hardware)
* One scale per tensor, `s = range/511` (10-bit); the person export uses the ranges fixed during QAT (`best.pt`).
* Per-output-channel int8 weights; `mult = round(ws/s_out * 65536)` (int16), `bias_int = round(bias/ws)`; `y = ((acc + bias_int) * mult + 32768) >> 16`, saturate to -512..511, leaky: `(y*205 + 1024) >> 11`.
* The concat (conv19 input) mixes two scales; folded exactly into conv19's weights, no rescale hardware.
* **Order of clipping and leaky ReLU:** the hardware saturates the accumulator to 10 bit first and applies the integer leaky ReLU afterwards. The training model must do the same (`train_person.py --hw-leaky 1`, the default; checkpoints store the flag). With the old order (leaky first) the hardware lost about 4 AP50 on MOT17-09. `export_person.py` prints a per-layer comparison of the two models ("input of each conv") that shows where they diverge.
* **Head outputs are 10 bit in the hardware but 16 bit in training**: this costs accuracy (see the table printed by `export_person.py`: the QAT model, the hardware model, and two diagnostic rows with an exact head multiplier at 10 and 16 bit that show whether the loss comes from the 10-bit range or from the int16 `mult` rounding).
