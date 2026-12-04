# hls_top — whole-network sequencer `yolo_net` (Vitis HLS)

One HLS component for the KV260 (XCK26): `yolo_net` reads a table of 16 descriptors from DDR and runs the whole quantised YOLOv3-tiny
(backbone + both heads) with a 3x3 engine, a 1x1 engine and a resample unit. The Arm only starts it, once per frame. Current version **v4**:
**274.4 ms per 1280x736 frame at 166.7 MHz**, bit-identical to the Python/C++ reference.

## 1. Requirements
| | |
|---|---|
| Tools | **AMD Vitis HLS + Vivado 2025.2** (same version for both; tested on Windows 11, PowerShell), `vitis-run` and `vivado` on the PATH |
| Part / board | `xck26-sfvc784-2LV-c` (Kria KV260 SOM). Vivado needs the **Kria KV260 board files** (Vivado > Tools > Settings > Board Repository, board part `xilinx.com:kv260_som:part0:1.4`) — without them the PS/DDR preset is missing |
| Python (blobs, check scripts) | see `../fpga_export/README.md` (WSL Ubuntu 20.04, Python 3.8+, numpy, torch) |
| Disk / time | csim 1-2 min (64x96 test), csynth ~10-20 min, implementation (place and route) ~30-60 min, Vivado system build ~30-60 min |
Folder layout expected by the scripts: `hls_top/`, `fpga_export/`, `board_bringup/` side by side (`../hls_top` is used by the csim scripts of `fpga_export`).

## 2. Files
| file | what |
|---|---|
| `conv3x3.*`, `conv1x1.*` | the engines (namespaces c3, c1); 3x3 = v2 tile loop (loop-level DATAFLOW), 1x1 = v3 software-pipelined regions |
| `resample.*` | 2x2/2 max-pool, 2x2/1 max-pool (darknet semantics), 2x upsample |
| `engine_common.h` | `RD_AHEAD` (rows in flight = 12), the AXI read-port abstraction (`hls::burst_maxi` when synthesised, a software model in csim) |
| `yolo_net.*` | the sequencer: descriptor loop, chunks of 32 output groups for big 3x3 layers; the only synthesised top function |
| `net_def.h` | layer table `OPS[]`, DDR memory plan, tile choice `pick_tile`, descriptor builder (host side, also used by the board program). `HEAD_G` = output groups of the two detection heads: **3** = person-only (18 -> 24 channels, default), 32 = COCO (255 -> 256); only descriptors change, the same bitstream runs both |
| `net_pack.h` | packers tensors / weights -> engine DDR formats (used by the test benches and the exporter) |
| `net_tb.cpp` | csim test bench: 64x96 input, random weights, every op compared with an integer reference |
| `run_net.tcl` | csim + csynth (HLS target 5.6 ns for the 166.7 MHz system clock) |
| `run_impl_net.tcl` | exports the IP with Vivado place-and-route (`export_design -flow impl`) |

## 3. Create the Vitis HLS component and the IP (PowerShell, in this folder)
```powershell
cd C:\path\to\hls_top
vitis-run --mode hls --tcl run_net.tcl          # open_component net_comp, csim_design (random weights, 64x96), csynth_design
# expected: csim passes ("TEST PASSED"/all ops equal), csynth reports for the whole network about
#           DSP 994 (79.65 %), URAM 48 (75 %), BRAM tiles 16, LUT ~45 k, FF ~52 k   (v4 after implementation)
vitis-run --mode hls --tcl run_impl_net.tcl     # export_design -flow impl -> net_comp\hls\impl\export.zip  (Vivado synth + P&R of the IP)
```
Other csim sizes: add `-DTB_H=96 -DTB_W=160` (also 160x224, 224x416) to the csim cflags of `net_tb.cpp`; all pass bit-exact. No cosim: the arena is read and written through two AXI masters that alias the same DDR, which the cosim wrapper cannot model.
csim on the real network and real weights (1280x736) is in `../fpga_export` (`run_net_real.tcl`, needs the blobs).

## 4. Create the Vivado system (PowerShell)
`../board_bringup/vivado/build_bd.tcl` builds the block design: Zynq UltraScale+ PS (PL clock `pl_clk0` = **166.667 MHz**, IOPLL 1000 MHz / 6) + `yolo_net` + SmartConnects to three PS HP ports (gmem0 reads -> HP0, gmem1 weights/bias/mult + gmem3 plan -> HP1, gmem2 writes -> HP2), control register base `0xA0000000` (64 KB).
```powershell
mkdir ip_yolo_net; Expand-Archive net_comp\hls\impl\export.zip -DestinationPath ip_yolo_net
vivado -mode batch -source ..\board_bringup\vivado\build_bd.tcl -tclargs C:\path\ip_yolo_net C:\path\yolo_bd_proj_v4
```
Result in the project folder: `yolo_net.bit`, `yolo_bd.xsa`, `timing_summary.rpt`. Check: the script prints the PL clock (166.667 MHz) and WNS >= 0 in `timing_summary.rpt` (v4 at 6.000 ns: WNS +0.019 ns, WHS +0.010 ns — little slack; a rebuild with other tool versions can fail timing).
Loading it on the board (bootgen, device-tree overlay, xmutil, kernel module): `../board_bringup/README.md`.

## 5. Check list after a change
1. `run_net.tcl` csim passes; csynth: DSP <= 1000 (one copy of each engine core), URAM <= 64.
2. Real weights: csim in `../fpga_export` and `check_cpp_heads.py` print IDENTICAL.
3. Board: `yolo_board` prints `RESULT OK (bit-identical)`; latency should be 274 ms (dense, 1280x736, 166.7 MHz).

## Hardware use (host side)
- `arena_rd` and `arena_wr` are set to the same DDR base; weights/bias/mult blobs and the descriptor table are separate buffers. Every tensor has its own region (`Plan.tensor_off`), nothing is overwritten. 1280x736: arena 42 MB, weights 8.85 MB.
- Input and output sizes must be multiples of 32. Input image: 3 channels padded to 8, 10 bit, region T_IMG. Heads: T_Y1 (23x40) and T_Y2 (46x80), `HEAD_G*8` channels each.
- Write-then-read ordering between layers goes through two AXI masters; verified on the board (bit-identical results).

## Version history (what and why)
- **v1**: sequencer + engines, 142.9 MHz target; 371 ms.
- **v2**: row-request prefetch in the 3x3 loader (`hls::burst_maxi`, rows ahead), loop-level DATAFLOW with PIPO buffers: 340.6 ms.
- **v3**: software-pipelined region loop (load tile k / compute tile k-1 / write tile k-2) in both engines. Tried and measured: no gain overall (342.7 ms) — worse for small-tile layers (c0, c1) because of the fixed per-region overhead (~1000 cycles per tile). Kept for the 1x1 engine only.
- **v4 (current)**: 3x3 = v2 loop, 1x1 = v3 regions; DDR addresses computed by addition (no chained 32-bit multiplies); 1x1 pixel-triple count in 9-bit arithmetic; `RD_AHEAD` = 12 for both engines; clock raised to 166.7 MHz: **274.4 ms** (c0 31.5, c1 21.9, c2 18.0, c3 16.1, c4 15.4, c5 16.4, c6 65.3, c7 9.8, c8 16.4, head1 4.2, c10 1.1, c11 45.8, head2 7.8, pools/upsample ~6 ms). Power +0.68 W above idle (185.7 mJ per frame above idle).
- **Person-only heads**: `HEAD_G` = 3 (no new bitstream; expected head time -10 ms).
