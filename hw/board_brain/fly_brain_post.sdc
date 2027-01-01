# Post-QIP SDC: asynchronous clock groups and false paths after IP SDCs run.
create_generated_clock -name tsd_clk -source [get_ports CLK_125M] -divide_by 128 [get_registers {cntr[6]}]

set _clk_r_grp [get_clocks -nowarn clk_r]
if {[get_collection_size $_clk_r_grp] > 0} {
    set_clock_groups -asynchronous \
        -group [get_clocks CLK_125M] \
        -group [get_clocks {*ddr3_mem*}] \
        -group $_clk_r_grp \
        -group [get_clocks {clk_pcie1 *pcie1*}] \
        -group [get_clocks tsd_clk]
} else {
    set_clock_groups -asynchronous \
        -group [get_clocks CLK_125M] \
        -group [get_clocks {*ddr3_mem*}] \
        -group [get_clocks {clk_pcie1 *pcie1*}] \
        -group [get_clocks tsd_clk]
}

set_false_path -to   [get_ports {LEDS[*]}]
set_false_path -from [get_ports {PCIE1_PERSTN}]
set_false_path -from [get_registers {pcie_npor_r}] -to [get_keepers {*pcie*}]
set_false_path -to   [get_registers {prst_s[0]}]
set_false_path -to   [get_registers {*u_host|xs1[*]}]
set_false_path -to   [get_registers {*u_host|bs1[*]}]
set_false_path -to   [get_registers {up_s1}]

# HIP tl_cfg_ctl -> bridge: altpciexpav128_app samples cfgctl_data_reg only
# three clocks after the address changes (cfgctl_addr_strobe), so two cycles
# is safe.  Without this relationship the slow/-40 C HIP paths miss setup.
set_multicycle_path -setup 2 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*avalon_bridge|cfgctl_data_reg[*]}]
set_multicycle_path -hold 1 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*avalon_bridge|cfgctl_data_reg[*]}]
