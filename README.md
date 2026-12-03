# Quantised YOLOv3-tiny (person only) with temporal sparsity on the Kria KV260

PhD research code: a quantised YOLOv3-tiny (int:10:8:16: 10-bit activations, 8-bit per-channel weights, 16-bit heads in training)
on the KV260 (XCK26) at 1280x736 letterbox, with the decision gates *FPGA must beat an optimised int8 ARM baseline* and *power is measured*.

| folder | what |
|---|---|
| `hls_top/` | Vitis HLS design: whole-network sequencer `yolo_net`, 3x3 / 1x1 engines, resample unit; csim + synthesis scripts. Current = v4 (166.7 MHz, 274.4 ms dense) |
| `fpga_export/` | trained model -> integer blobs (`export_fpga.py` COCO model, `export_person.py` person-only model), bit-exact numpy model of the hardware, csim test bench, check scripts |
| `board_bringup/` | Vivado block design, device-tree overlay, Linux host program `yolo_board` (latency, per-op times, power) |
| `training/` | QAT fine-tuning for person-only (`train_person.py`), temporal-sparsity measurement (`delta_hw.py`, `delta_person.py`), PTQ study, COCO evaluation |
| `arm/` | ARM int8 baseline (ONNX Runtime) |
| `jobrunner/` | tiny job runner used to run commands in WSL through a shared folder |
| `docs/` | reports and the paper outline |

## Where things stand (Dec 2026)
* Dense latency v4: 274.4 ms (3.64 fps), +0.68 W above idle, 186 mJ/frame above idle.
* Person-only QAT (MOT17-02/04 + MOT20-01/02/03, COCO person replay, gate in the loop): AP50 70.0 on MOT17-09 (COCO weights: 56.1), 44.1 on MOT20-05.
* Temporal sparsity (block gate, engine tiles, refresh 30): at most about 1.2-1.3x estimated on a static scene (MOT17-09), about 1.0x on crowded MOT20-05, before the cost of change detection.

## Person-only export (no new bitstream)
`HEAD_G` in `hls_top/net_def.h` (and the copy in `board_bringup/host/`) is 3 output groups (18 -> 24 channels) per head instead of 32;
only descriptors change, the engines take the group count at run time.
```
python3 fpga_export/export_person.py --ckpt best.pt --out-dir fpga_blobs_person --seq MOT17-09-FRCNN
# csim: vitis-run --mode hls --tcl fpga_export/run_net_real.tcl   (FPGA_BLOBS=<blob dir>)
python3 fpga_export/check_cpp_heads.py fpga_blobs_person        # IDENTICAL
```
