# Detailed setup/hold analysis for one valid operating corner.
# Invoke through check_timing_corners.sh, which sets FLY_STA_MODEL and
# FLY_STA_TEMP.  Keep the full paths: the RAM address violations are the ones
# that need RTL fixes, not false paths.
project_open fly_brain_board -revision fly_brain_board
create_timing_netlist -model $::env(FLY_STA_MODEL) -voltage 850 -temperature $::env(FLY_STA_TEMP)
read_sdc
update_timing_netlist
report_timing -setup -npaths 100 -detail full_path
report_timing -hold -npaths 20 -detail full_path
project_close
