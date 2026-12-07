# usage: vitis-run --mode hls --tcl run_net.tcl      (run from this folder; HLS target 5.6 ns for a 166.7 MHz system clock)
# csim (whole network, random weights, 64x96 input) + csynth. No cosim: the arena is read and written through two AXI ports that alias
# the same DDR, which the cosim wrapper cannot model. The engines themselves were cosim-verified standalone.
open_component -reset net_comp -flow_target vivado
add_files engine_common.h
add_files conv3x3.h
add_files conv3x3.cpp
add_files conv1x1.h
add_files conv1x1.cpp
add_files resample.h
add_files resample.cpp
add_files yolo_net.h
add_files yolo_net.cpp
add_files -tb net_def.h
add_files -tb net_pack.h
add_files -tb net_tb.cpp
set_top yolo_net
set_part xck26-sfvc784-2LV-c
create_clock -period 5.6 -name default
csim_design
csynth_design
