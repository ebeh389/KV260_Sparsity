# fpga_export — trained network -> integer files for the accelerator, and the checks

Step-by-step commands: **docs/02-train-and-export.md** (step 4, WSL) and **docs/03-fpga-build.md** (step 6, Windows C++ check).

| file | what |
|---|---|
| `export_person.py` | person-only network (`best.pt`) -> blobs; scores the bit-exact integer model on a MOT sequence; writes the decode parameters (anchors, head scales) |
| `export_fpga.py` | the same for the original 80-class COCO network (`.h5`, 255-channel heads) |
| `fpga_quant.py` | the quantiser and a bit-exact numpy model of the hardware arithmetic (no torch) |
| `net_tb_real.cpp`, `run_net_real.tcl` | Vitis csim of `yolo_net` on the exported blobs (folder in `%FPGA_BLOBS%`) -> `head1.bin`, `head2.bin` |
| `check_cpp_heads.py` | compares those with the Python integer model; must print IDENTICAL |
| `make_plan.cpp` | writes `plan_<H>x<W>.bin` (descriptor table for the board) and `layout_<H>x<W>.txt` |
| `selftest_export.py` | self test with random layers (no model, no data needed) |

## Quantisation (int:10:8:16 in training, 10-bit tensors in the hardware)
* One scale per tensor, `s = range/511` (10-bit); the person export uses the ranges fixed during QAT (stored in `best.pt`).
* Per-output-channel int8 weights; `mult = round(ws/s_out * 65536)` (int16), `bias_int = round(bias/ws)`; `y = ((acc + bias_int) * mult + 32768) >> 16`, saturate to -512..511, then the integer leaky ReLU `(y*205 + 1024) >> 11`.
* The concat (input of conv19) mixes two scales; it is folded exactly into conv19's weights, so the hardware needs no rescale.
* **Order of saturation and leaky ReLU:** the hardware saturates first and applies leaky ReLU afterwards. The training model must do the same (`train_person.py --hw-leaky 1`, the default; checkpoints store the flag). With the other order the hardware lost about 4 AP50.
* **Head outputs are 10 bit in the hardware but 16 bit in training.** `export_person.py` prints the AP50 of the training model, of the hardware model and two diagnostic rows (exact head multiplier at 10 and 16 bit) that show where the loss comes from.
* Heads: 18 channels (3 anchors x [tx ty tw th obj cls]) padded to 24 = `HEAD_G` 3 in `hls_top/net_def.h`; the engines read the group count from the descriptors, so the same bitstream runs the COCO network (`HEAD_G` 32).

## COCO network (255-channel heads)
```bash
cd training
python3 ../fpga_export/export_fpga.py --float-model yolov3_tiny_coco_01.h5 --size 1280 --height 736 --calib-dir <COCO val2017 images> --calib-images 200 --test-image <an image> --out-dir ../runs/fpga_blobs_coco
```
then docs/03 step 6 and docs/04 with `-DHEAD_G=32` in the csim cflags and the host build.
