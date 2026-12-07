# board_bringup — Vivado system, device-tree overlay and the Linux host program

Step-by-step commands: **docs/03-fpga-build.md** (steps 4-5: block design and bitstream, Windows) and **docs/04-board.md** (load, run, power: KV260).

| file | what |
|---|---|
| `vivado/build_bd.tcl` | block design: Zynq PS (`pl_clk0` 166.667 MHz) + `yolo_net` (control registers at `0xA0000000`, 64 KB) + SmartConnects to three PS HP ports; synthesis, implementation, bitstream, `.xsa`, reports. Usage: `vivado -mode batch -source build_bd.tcl -tclargs <folder with the extracted HLS IP> <project folder>` |
| `yolo_net_v4.dts` | device-tree overlay for `xmutil loadapp`: `firmware-name`, PL clock 167 MHz (gives 166666665 Hz), AFI configuration of the HP ports |
| `host/yolo_board.cpp` | measures latency, per-operation times (`--per-op`), sustained fps and power (`--seconds N --power <hwmon file>`); checks the result bit for bit against `head*_expected.bin` |
| `host/net_def.h` | layer table and DDR plan shared with `hls_top/net_def.h` (`HEAD_G` 3 = person-only) |
| `host/reg_access.*`, `host/dma_buffer.*` | register access and the contiguous DMA buffer (needs the kernel module in `kmod/`) |
| `kmod/` | kernel module `fpga_dma_buf` for the contiguous buffer — source still to be added, see `kmod/README.md` |
