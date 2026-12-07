# csim of yolo_net on the real exported network. Works from any folder (paths are relative to this script).
#   PowerShell:  $env:FPGA_BLOBS = "C:\full\path\to\fpga_blobs_416"
#                vitis-run --mode hls --tcl C:\full\path\to\fpga_export\run_net_real.tcl
#   cmd.exe:     set FPGA_BLOBS=C:\full\path\to\fpga_blobs_416
# The blob folder must contain weights.bin bias.bin mult.bin input.bin size_hw.txt (from export_fpga.py --test-image).
# The component is created in the current folder; head1.bin / head2.bin are written into the blob folder.
set here [file dirname [file normalize [info script]]]
set top  [file normalize $here/../hls_top]
open_component -reset net_real_comp -flow_target vivado
foreach f {engine_common.h conv3x3.h conv3x3.cpp conv1x1.h conv1x1.cpp resample.h resample.cpp yolo_net.h yolo_net.cpp} { add_files $top/$f }
add_files -tb $top/net_def.h
add_files -tb $top/net_pack.h
add_files -tb $here/net_tb_real.cpp -cflags "-I$top"
set_top yolo_net
set_part xck26-sfvc784-2LV-c
create_clock -period 6.667 -name default
csim_design
