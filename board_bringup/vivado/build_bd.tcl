# build_bd.tcl -- block design for yolo_net on the KV260: Zynq PS (pl_clk0 = 166.7 MHz (IOPLL 1000 MHz / 6)) + yolo_net IP + SmartConnects to three PS HP ports.
#   vivado -mode batch -source build_bd.tcl -tclargs <folder with the extracted HLS IP> [project folder]
# The HLS IP: Vitis HLS run_impl_net.tcl already wrote hls_top/net_comp/hls/impl/export.zip; unzip it into an empty folder and pass that folder.
# Result: yolo_bd.xsa (with bitstream) and yolo_net.bit in the project folder.   Register base of the IP: 0xA0000000 (64 KB).
# Ports:  gmem0 (feature-map reads) -> HP0,  gmem1 (weights, bias, mult) + gmem3 (plan) -> HP1,  gmem2 (feature-map writes) -> HP2.
if {[llength $argv] < 1} { puts "usage: vivado -mode batch -source build_bd.tcl -tclargs <ip_repo_dir> [proj_dir]"; return -code error }
set ip_repo [file normalize [lindex $argv 0]]
set proj_dir [expr {[llength $argv] > 1 ? [lindex $argv 1] : "yolo_bd_proj"}]

create_project yolo_bd $proj_dir -part xck26-sfvc784-2LV-c -force
if {[catch {set_property board_part xilinx.com:kv260_som:part0:1.4 [current_project]} e]} {
    puts "WARNING: KV260 board files not found ($e). The PS DDR/MIO preset will be missing -> install the Kria board files (Vivado: Tools > Settings > Board Repository) and rerun."
}
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog

create_bd_design design_1
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ps]
if {[catch {apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset 1} $ps} e]} { puts "WARNING: board preset not applied: $e" }
set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {166.667} \
    CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__USE__S_AXI_GP3 {1} CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} CONFIG.PSU__SAXIGP4__DATA_WIDTH {128}] $ps

set ip [create_bd_cell -type ip -vlnv xilinx.com:hls:yolo_net yolo_net_0]
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_0]

# control path
set sc_ctl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect sc_ctl]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $sc_ctl
# data paths
set sc0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect sc_hp0]; set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $sc0
set sc1 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect sc_hp1]; set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $sc1
set sc2 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect sc_hp2]; set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $sc2

connect_bd_intf_net [get_bd_intf_pins zynq_ps/M_AXI_HPM0_FPD] [get_bd_intf_pins sc_ctl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_ctl/M00_AXI]          [get_bd_intf_pins yolo_net_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins yolo_net_0/m_axi_gmem0] [get_bd_intf_pins sc_hp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_hp0/M00_AXI]          [get_bd_intf_pins zynq_ps/S_AXI_HP0_FPD]
connect_bd_intf_net [get_bd_intf_pins yolo_net_0/m_axi_gmem1] [get_bd_intf_pins sc_hp1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins yolo_net_0/m_axi_gmem3] [get_bd_intf_pins sc_hp1/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_hp1/M00_AXI]          [get_bd_intf_pins zynq_ps/S_AXI_HP1_FPD]
connect_bd_intf_net [get_bd_intf_pins yolo_net_0/m_axi_gmem2] [get_bd_intf_pins sc_hp2/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_hp2/M00_AXI]          [get_bd_intf_pins zynq_ps/S_AXI_HP2_FPD]

# clock and reset: one 166.7 MHz domain
set clk [get_bd_pins zynq_ps/pl_clk0]
connect_bd_net $clk [get_bd_pins zynq_ps/maxihpm0_fpd_aclk] [get_bd_pins zynq_ps/saxihp0_fpd_aclk] [get_bd_pins zynq_ps/saxihp1_fpd_aclk] \
    [get_bd_pins zynq_ps/saxihp2_fpd_aclk] [get_bd_pins yolo_net_0/ap_clk] [get_bd_pins rst_0/slowest_sync_clk] \
    [get_bd_pins sc_ctl/aclk] [get_bd_pins sc_hp0/aclk] [get_bd_pins sc_hp1/aclk] [get_bd_pins sc_hp2/aclk]
connect_bd_net [get_bd_pins zynq_ps/pl_resetn0] [get_bd_pins rst_0/ext_reset_in]
connect_bd_net [get_bd_pins rst_0/peripheral_aresetn] [get_bd_pins yolo_net_0/ap_rst_n] \
    [get_bd_pins sc_ctl/aresetn] [get_bd_pins sc_hp0/aresetn] [get_bd_pins sc_hp1/aresetn] [get_bd_pins sc_hp2/aresetn]

assign_bd_address
catch {set_property offset 0xA0000000 [get_bd_addr_segs zynq_ps/Data/SEG_yolo_net_0_Reg]}
catch {set_property range 64K [get_bd_addr_segs zynq_ps/Data/SEG_yolo_net_0_Reg]}
validate_bd_design
save_bd_design
puts "PL clock: [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps] MHz (expect 166.666)"

make_wrapper -files [get_files design_1.bd] -top
add_files -norecurse [file normalize $proj_dir/yolo_bd.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v]
set_property top design_1_wrapper [current_fileset]
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
open_run impl_1
report_timing_summary -file $proj_dir/timing_summary.rpt
report_utilization -file $proj_dir/utilization.rpt
write_hw_platform -fixed -include_bit -force $proj_dir/yolo_bd.xsa
set bitf [lindex [glob -nocomplain [file normalize $proj_dir]/yolo_bd.runs/impl_1/*.bit] 0]
if {$bitf eq ""} {puts "ERROR: no .bit in yolo_bd.runs/impl_1"} else {file copy -force $bitf [file normalize $proj_dir]/yolo_net.bit}
puts "done: $proj_dir/yolo_net.bit  (check timing_summary.rpt: WNS must be >= 0)"
