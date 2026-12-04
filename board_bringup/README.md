# board_bringup — first run of yolo_net on the KV260

Goal: one measured number: latency of a dense 1280x736 frame (and 416), per-layer times, the board power, and a bit-exact check against the C++/Python result.

## 1. Bitstream (PC, Vivado 2025.2)
1. HLS IP: `hls_top/net_comp/hls/impl/export.zip` (written by `run_impl_net.tcl`, see `../hls_top/README.md`). Unzip into an empty folder, e.g. `ip_yolo_net`.
2. `vivado -mode batch -source vivado/build_bd.tcl -tclargs C:\path\ip_yolo_net C:\path\yolo_bd_proj_v4`
   (needs the Kria KV260 board files). It builds PS (pl_clk0 = 166.667 MHz) + yolo_net, 3 HP ports, and writes `yolo_net.bit`, `yolo_bd.xsa`, `timing_summary.rpt`. Check WNS >= 0 in `timing_summary.rpt`.
3. Make the loadable files (PC, any machine with `bootgen` from the Vivado install, and `dtc` on the board):
   * `yolo.bif` (one line): `all:{ yolo_net.bit }` then `bootgen -arch zynqmp -image yolo.bif -w -o yolo_net_v4.bit.bin`
   * `yolo_net_v4.dts` (this folder) = device-tree overlay: `firmware-name = "yolo_net_v4.bit.bin"`, PL clock `assigned-clock-rates = <167000000>` (gives 166666665 Hz), AFI config for the HP ports. Compile on the board: `dtc -@ -I dts -O dtb -o ~/yolo_net_v4.dtbo ~/yolo_net_v4.dts`
   * `shell.json`: copy it from an existing app folder under `/lib/firmware/xilinx/` (same content for every Kria app)
4. On the board (root), as a Kria app folder (the `.dtbo` and `.bit.bin` carry the folder name):
   ```
   sudo mkdir -p /lib/firmware/xilinx/yolo_net_v4
   sudo cp yolo_net_v4.bit.bin yolo_net_v4.dtbo shell.json /lib/firmware/xilinx/yolo_net_v4/
   sudo xmutil unloadapp                    # unload whatever is loaded
   sudo xmutil loadapp yolo_net_v4
   sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate      # expect 166666665
   ```

## 2. Board (Linux, root)
* Contiguous buffer: `sudo insmod fpga_dma_buf.ko buf_size_kb=131072` (128 MB is enough for 1280x736: arena 42.2 MB + weights 8.9 MB; the old module and its CMA reservation are reused).
* Copy to the board: `fpga_blobs` or `fpga_blobs_person` (weights.bin, bias.bin, mult.bin, input.bin, size_hw.txt, head1_expected.bin, head2_expected.bin) and the `host` folder.
* Build: `gcc -c reg_access.c dma_buffer.c && g++ -O2 -std=c++14 yolo_board.cpp reg_access.o dma_buffer.o -lpthread -o yolo_board`
* Run: `sudo ./yolo_board ./fpga_blobs --runs 20 --per-op`

Expected: `RESULT OK (bit-identical)`, then the latency line, then the per-operation table.
If it prints TIMEOUT: wrong control base (the Vivado address editor: the script sets 0xA0000000; use `--ctrl`), no bitstream loaded, or the clock is not running.
If the result does not match but the run finishes: write-then-read ordering between layers or cache coherence of the buffer -> tell me which head and how many values differ.

## 3. Power
Find the board power sensor (INA260 on the KV260): `ls /sys/class/hwmon/*/name` -> the one named `ina260_u14`; its `power1_input` is in microwatts.
`sudo ./yolo_board ./fpga_blobs --seconds 30 --power /sys/class/hwmon/hwmonN/power1_input` prints idle power (3 s before), power while running frames back to back, the difference, and mJ per frame. The same sensor and the same method were used for the ARM number (about 4.5 W total, 1.3 W above idle).
Run both input sizes: the 416 export (`fpga_blobs_416`) and the 1280 one.

## What to send back
The printed output of both runs (416 and 1280x736 with --per-op) and, if possible, `timing_summary.rpt` WNS.
