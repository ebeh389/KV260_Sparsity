# releases/v4 — ready-made results of the v4 build (Vitis HLS + Vivado 2025.2, 166.7 MHz)

Built on Windows 11 with Vivado/Vitis HLS 2025.2, part `xck26-sfvc784-2LV-c`, from the sources in `../../hls_top` and `../../board_bringup/vivado/build_bd.tcl`. Use these files to skip Part C (Steps 10-13) of the top-level README.

| file | what |
|---|---|
| `yolo_net_v4.bit.bin` | the loadable bitstream (`bootgen -arch zynqmp -image yolo.bif`), copy to `/lib/firmware/xilinx/yolo_net_v4/` on the board |
| `yolo_net_v4.dts` | device-tree overlay (PL clock 167 MHz -> 166666665 Hz, AFI ports); compile on the board: `dtc -@ -I dts -O dtb -o yolo_net_v4.dtbo yolo_net_v4.dts` |
| `shell.json` | Kria app descriptor (same for every app) |
| `yolo.bif` | bootgen input (`all:{ yolo_net.bit }`) |
| `yolo_bd.xsa` | Vivado hardware export (with bitstream) |
| `yolo_net_ip_export.zip` | the HLS IP (`export_design -flow impl`) that `build_bd.tcl` takes as input |
| `reports/hls_csynth_yolo_net.rpt` | Vitis HLS C-synthesis report of `yolo_net` (target 5.6 ns, estimated 5.08 ns; latency `?` because the loop counts depend on the descriptors) |
| `reports/utilization.rpt` | Vivado post-implementation utilization: 45 079 LUT (38.5 %), 52 183 FF (22.3 %), 994 DSP (79.7 %), 48 URAM (75 %), 16 BRAM tiles (11.1 %) |
| `reports/timing_summary.rpt` | post-route timing at 6.000 ns: WNS +0.019 ns, WHS +0.010 ns, 0 failing endpoints |
| `reports/route_status.rpt` | routing status (0 nets with routing errors) |
| `reports/power_routed.rpt` | Vivado power estimate (3.68 W on-chip, vectorless; the measured board power is in the top README: +0.65 W above idle) |
| `MD5SUMS` | checksums of the large files |

Load on the board: top-level README, Steps 15-16. Expected clock: `sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate` = 166666665. Expected result with the person-only blobs: 264.7 ms, bit-identical; COCO blobs: 274.4 ms.
