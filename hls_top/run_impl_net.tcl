# after run_net.tcl:  vitis-run --mode hls --tcl run_impl_net.tcl   (Vivado synthesis + place-and-route of the whole sequencer, 166.7 MHz system clock (HLS target 5.6 ns))
open_component net_comp
export_design -flow impl -rtl verilog -format ip_catalog
