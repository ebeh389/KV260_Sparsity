# 03 — Build the accelerator: Vitis HLS, Vivado, bitstream (Windows)

Only needed to **rebuild** the hardware. The result of this document is already in `releases/v4/` (bitstream, exported IP, reports); with it you can go straight to docs/04.
Tools and the Windows clone of the repo: docs/01 (sections 2 and 4). All commands: PowerShell on Windows, started from the repo root `C:\code\kv260_person_fpga`, with Vitis HLS and Vivado 2025.2 on the PATH.

What is built: one HLS component `yolo_net` that reads a table of 16 descriptors from DDR and runs the whole quantised YOLOv3-tiny (backbone + both heads) with a 3x3 engine, a 1x1 engine and a resample unit; the Arm only starts it, once per frame. Source and design notes: `hls_top/README.md`.

| step | tool | time | result |
|---|---|---|---|
| 1 csim with random weights | Vitis HLS | 1-2 min | all layers equal to the integer reference |
| 2 C synthesis | Vitis HLS | 10-20 min | `hls_top\net_comp\hls\syn\report\yolo_net_csynth.rpt` |
| 3 IP export with place and route | Vitis HLS + Vivado | 30-60 min | `hls_top\net_comp\hls\impl\export.zip` |
| 4 block design, synthesis, implementation, bitstream | Vivado | 30-60 min | `yolo_net.bit`, `yolo_bd.xsa`, reports |
| 5 loadable files | bootgen, dtc | seconds | `yolo_net_v4.bit.bin`, `.dtbo` |
| 6 csim on the real network | Vitis HLS | about 30 min | `head1.bin`, `head2.bin`, compared with Python |

## Step 1-2. csim and C synthesis
```powershell
PS> cd C:\code\kv260_person_fpga\hls_top
PS> vitis-run --mode hls --tcl run_net.tcl
```
`run_net.tcl` creates the component `net_comp`, runs the C simulation (64x96 input, random weights, every layer compared with an integer reference) and the C synthesis with a 5.6 ns target (166.7 MHz system clock).
Expected: csim without errors; csynth estimated clock 5.08 ns; HLS estimate about 948 DSP, 48 URAM, 91 BRAM_18K (v4 report: `releases/v4/reports/hls_csynth_yolo_net.rpt`). There is no cosim (the two AXI masters alias the same DDR; the cosim wrapper cannot model that).

## Step 3. Export the IP with place and route
```powershell
PS> vitis-run --mode hls --tcl run_impl_net.tcl
PS> dir net_comp\hls\impl\export.zip           # about 1.5 MB
```

## Step 4. Vivado block design and bitstream
```powershell
PS> cd C:\code\kv260_person_fpga
PS> mkdir ip_yolo_net
PS> Expand-Archive hls_top\net_comp\hls\impl\export.zip -DestinationPath ip_yolo_net
PS> vivado -mode batch -source board_bringup\vivado\build_bd.tcl -tclargs C:\code\kv260_person_fpga\ip_yolo_net C:\code\kv260_person_fpga\yolo_bd_proj_v4
```
`build_bd.tcl` creates: Zynq UltraScale+ PS with PL clock `pl_clk0` = 166.667 MHz (IOPLL 1000 MHz / 6), `yolo_net` with control registers at `0xA0000000` (64 KB), SmartConnects from the three data ports to the PS HP ports (gmem0 feature-map reads -> HP0; gmem1 weights/bias/multipliers and gmem3 descriptor table -> HP1; gmem2 writes -> HP2), then synthesis, implementation and bitstream.
Outputs in `yolo_bd_proj_v4\`: `yolo_net.bit`, `yolo_bd.xsa`, `timing_summary.rpt`, `utilization.rpt`.

**Check the timing before you continue:**
```powershell
PS> Select-String -Path yolo_bd_proj_v4\timing_summary.rpt -Pattern "constraints are met|WNS\(ns\)" -Context 0,2
```
You must see `All user specified timing constraints are met.` For v4: WNS +0.019 ns, WHS +0.010 ns, utilisation 45 079 LUT (38.5 %), 52 183 FF, 994 DSP (79.7 %), 48 URAM (75 %), 16 BRAM tiles. The slack is tiny: a different tool version or a small source change can fail timing. If it fails, lower the clock
(`CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ` in `board_bringup\vivado\build_bd.tcl` and `assigned-clock-rates` in `board_bringup\yolo_net_v4.dts`, in Hz) and rebuild.
If Vivado prints "KV260 board files not found": install them (docs/01 section 4).

## Step 5. Files the board loads
```powershell
PS> cd C:\code\kv260_person_fpga\yolo_bd_proj_v4
PS> Copy-Item ..\releases\v4\yolo.bif .                  # its one line is:  all:{ yolo_net.bit }
PS> bootgen -arch zynqmp -image yolo.bif -w -o yolo_net_v4.bit.bin
```
The device-tree overlay (`board_bringup\yolo_net_v4.dts`) is compiled on the board in docs/04, step 2; `releases\v4\shell.json` is the Kria app descriptor (same for every app). The loadable bitstream you built should behave like `releases\v4\yolo_net_v4.bit.bin`.

## Step 6. Check the real network in C++ before going to the board
The C++ model of the accelerator (the HLS code itself, run on the PC) must reproduce the Python integer model **bit for bit** on the real blobs. This catches export and descriptor errors in minutes instead of on the board.
```powershell
PS> cd C:\code\kv260_person_fpga
PS> mkdir runs\blobs_csim
PS> Copy-Item models\person_dense\fpga_blobs\* runs\blobs_csim        # or the blobs you exported in docs/02 step 4 (copy them from WSL: \\wsl$\Ubuntu-20.04\home\<you>\kv260_person_fpga\runs\fpga_blobs_person)
PS> $env:FPGA_BLOBS = "C:\code\kv260_person_fpga\runs\blobs_csim"
PS> cd fpga_export
PS> vitis-run --mode hls --tcl run_net_real.tcl            # about 30 min at 1280x736; prints "CSim done with 0 errors"
PS> py check_cpp_heads.py C:\code\kv260_person_fpga\runs\blobs_csim
```
Expected output:
```
head1: 0 differing values of 22080
head2: 0 differing values of 88320
IDENTICAL
```
The test bench writes `head1.bin` and `head2.bin` into the blob folder (next to the `*_expected.bin` files). The folder `net_real_comp` created here is scratch and can be deleted. If the result is not IDENTICAL, do not go to the board.

Next: docs/04-board.md.
