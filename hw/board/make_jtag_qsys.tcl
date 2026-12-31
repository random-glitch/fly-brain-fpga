# Platform Designer system for Phase 2 Stratix V bring-up:
# JTAG-to-Avalon master (125 MHz) -> clock-crossing bridge -> 200 MHz exported master `host`.
package require -exact qsys 16.1
create_system jtag_sys
set_project_property DEVICE_FAMILY "Stratix V"
set_project_property DEVICE 5SGSMD5K2F40I3L

proc clk_src {name hz} {
    add_instance $name clock_source
    set_instance_parameter_value $name clockFrequency $hz
    set_instance_parameter_value $name resetSynchronousEdges DEASSERT
    add_interface $name clock sink
    set_interface_property $name EXPORT_OF $name.clk_in
    set rst [string map {clk_ rst_} $name]
    add_interface $rst reset sink
    set_interface_property $rst EXPORT_OF $name.clk_in_reset
}
clk_src clk_j 125000000
clk_src clk_e 200000000

add_instance jtag_master altera_jtag_avalon_master
add_connection clk_j.clk jtag_master.clk
add_connection clk_j.clk_reset jtag_master.clk_reset

add_instance xbr altera_avalon_mm_clock_crossing_bridge
set_instance_parameter_value xbr DATA_WIDTH 32
set_instance_parameter_value xbr SYMBOL_WIDTH 8
set_instance_parameter_value xbr ADDRESS_WIDTH 18
set_instance_parameter_value xbr ADDRESS_UNITS SYMBOLS
set_instance_parameter_value xbr MAX_BURST_SIZE 1
set_instance_parameter_value xbr COMMAND_FIFO_DEPTH 16
set_instance_parameter_value xbr RESPONSE_FIFO_DEPTH 16
add_connection clk_j.clk xbr.s0_clk
add_connection clk_j.clk_reset xbr.s0_reset
add_connection clk_e.clk xbr.m0_clk
add_connection clk_e.clk_reset xbr.m0_reset
add_connection jtag_master.master xbr.s0
set_connection_parameter_value jtag_master.master/xbr.s0 baseAddress 0x00000000
add_interface host avalon master
set_interface_property host EXPORT_OF xbr.m0

save_system jtag_sys.qsys
