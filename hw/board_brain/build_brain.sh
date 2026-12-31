#!/bin/bash
# Build the Phase 3 Catapult v2 Stratix V whole-brain FPGA bitstream (PCIe Gen2 x8 + DDR3-1600).
#
# Environment:
#   QUARTUS_ROOTDIR  path to Quartus Prime Standard 25.1 (or have quartus_* on PATH)
#   FLY_SYS_QIP      path to generated Stratix V DDR3-1600 + PCIe Gen2 x8 Qsys .qip (aa_sys.qip)
#   SV_HIP_PRELOAD   optional LD_PRELOAD shim enabling Stratix V right-side PCIe HIP (pcie1)
#   BUILD_DIR        scratch directory (default: hw/board_brain/build)
set -euo pipefail
cd "$(dirname "$0")"
B="$PWD"
W="${BUILD_DIR:-$B/build}"
QIP="${FLY_SYS_QIP:?set FLY_SYS_QIP=/path/to/aa_sys/synthesis/aa_sys.qip}"

if [ -n "${QUARTUS_ROOTDIR:-}" ]; then
    export PATH="$QUARTUS_ROOTDIR/bin:$QUARTUS_ROOTDIR/sopc_builder/bin:$PATH"
fi
if [ -n "${SV_HIP_PRELOAD:-}" ]; then
    export LD_PRELOAD="$SV_HIP_PRELOAD"
fi

mkdir -p "$W"
cp -f "$B/fly_brain_board.qpf" "$B/fly_brain_board.qsf" "$W/"
sed -i "s|__FLY_SYS_QIP__|$QIP|" "$W/fly_brain_board.qsf"

PIN_TCL="$(dirname "$QIP")/submodules/aa_sys_ddr3_mem_p0_pin_assignments.tcl"
if [ ! -f "$PIN_TCL" ]; then
    echo "ERROR: missing UniPHY pin assignments script at $PIN_TCL" >&2
    exit 1
fi

cd "$W"
quartus_map fly_brain_board -c fly_brain_board
quartus_sta -t "$PIN_TCL" fly_brain_board
quartus_fit fly_brain_board -c fly_brain_board
quartus_asm fly_brain_board -c fly_brain_board
quartus_sta fly_brain_board -c fly_brain_board

ls -lh "$W/output_files/fly_brain_board.sof"
