#!/bin/bash
# Build the Phase 3 Catapult v2 Stratix V whole-brain FPGA bitstream (PCIe Gen2 x8 + DDR3-1600).
#
# Environment:
#   QUARTUS_ROOTDIR  path to Quartus Prime Standard 25.1 (or have quartus_* on PATH)
#   FLY_SYS_QIP      optional path to a pre-generated aa_sys.qip (overrides Qsys generation)
#   FLY_SYS_QSYS     Qsys source (default: hw/board_brain/aa_sys.qsys, DDR3-1600/200 MHz)
#   FLY_CLK_R_125=1  use CLK_125M for clk_r (required for DDR3-1333/166.7 MHz AFI)
#   FLY_PCIE_IP_SHADOW  PCIe IP shadow library (needed when generating from Qsys)
#   FLY_GEN_DIR      generated-Qsys scratch directory (default: hw/board_brain/gen)
#   SV_HIP_PRELOAD   optional LD_PRELOAD shim enabling Stratix V right-side PCIe HIP (pcie1)
#   FLY_FIT_SEED     optional Quartus fit seed (default: Quartus default)
#   BUILD_DIR        scratch directory (default: hw/board_brain/build)
set -euo pipefail
cd "$(dirname "$0")"
B="$PWD"
W="${BUILD_DIR:-$B/build}"
GEN="${FLY_GEN_DIR:-$B/gen}"
QSYS_SRC="${FLY_SYS_QSYS:-$B/aa_sys.qsys}"
PCIE_SHADOW="${FLY_PCIE_IP_SHADOW:-}"

if [ -n "${QUARTUS_ROOTDIR:-}" ]; then
    export PATH="$QUARTUS_ROOTDIR/bin:$QUARTUS_ROOTDIR/sopc_builder/bin:$PATH"
fi
if [ -n "${SV_HIP_PRELOAD:-}" ]; then
    # Both map and fit need the shim.  Setting only SV_HIP_PRELOAD in a
    # manual shell does not make the right-side PCIe HIP visible to Quartus.
    export LD_PRELOAD="$SV_HIP_PRELOAD"
fi

# Generate the DDR3/PCIe system unless an existing QIP was supplied.  The
# generated directory is ignored; the Qsys source is tracked so a clean build
# does not depend on a hand-made /tmp directory.
if [ -n "${FLY_SYS_QIP:-}" ]; then
    QIP="$FLY_SYS_QIP"
else
    if [ -n "${QSYS_GENERATE:-}" ]; then
        QSYS_GEN="$QSYS_GENERATE"
    elif [ -n "${QUARTUS_ROOTDIR:-}" ] && [ -x "$QUARTUS_ROOTDIR/sopc_builder/bin/qsys-generate" ]; then
        QSYS_GEN="$QUARTUS_ROOTDIR/sopc_builder/bin/qsys-generate"
    elif command -v qsys-generate >/dev/null 2>&1; then
        QSYS_GEN="$(command -v qsys-generate)"
    else
        echo "ERROR: qsys-generate not found; set QUARTUS_ROOTDIR or QSYS_GENERATE" >&2
        exit 1
    fi
    if [ ! -f "$QSYS_SRC" ]; then
        echo "ERROR: missing Qsys source at $QSYS_SRC; see docs/live-brain-results.md for how to generate it" >&2
        exit 1
    fi
    if [ ! -d "$PCIE_SHADOW/altera_pcie/sv_hip" ]; then
        echo "ERROR: missing PCIe IP shadow at $PCIE_SHADOW; set FLY_PCIE_IP_SHADOW or FLY_SYS_QIP" >&2
        exit 1
    fi
    QIP="$GEN/out/synthesis/aa_sys.qip"
    PIN_TCL="$GEN/out/synthesis/submodules/aa_sys_ddr3_mem_p0_pin_assignments.tcl"
    if [ ! -f "$QIP" ] || [ ! -f "$PIN_TCL" ] || [ "$QSYS_SRC" -nt "$QIP" ] || [ "${FLY_REGEN_QSYS:-0}" = 1 ]; then
        mkdir -p "$GEN"
        cp -f "$QSYS_SRC" "$GEN/aa_sys.qsys"
        rm -rf "$GEN/out"
        # The literal $ selects the sv_hip library in qsys-generate.
        SEARCH_PATH="$PCIE_SHADOW/altera_pcie/sv_hip,\$"
        (
            cd "$GEN"
            "$QSYS_GEN" --search-path="$SEARCH_PATH" aa_sys.qsys -syn --output-directory="$GEN/out"
        )
    fi
fi

mkdir -p "$W"
cp -f "$B/fly_brain_board.qpf" "$B/fly_brain_board.qsf" "$W/"
sed -i "s|__FLY_SYS_QIP__|$QIP|" "$W/fly_brain_board.qsf"
if [ "${FLY_CLK_R_125:-0}" = 1 ]; then
    # At DDR3-1333, afi_clk/2 is below the transceiver reconfig clock range.
    # Use the dedicated 125 MHz input, as in the proven Awake-Asleep 1333 flow.
    sed -i '/GLOBAL_SIGNAL "GLOBAL CLOCK" -to clk_r_reg/d' "$W/fly_brain_board.qsf"
    sed -i '/set_global_assignment -name TOP_LEVEL_ENTITY/a set_global_assignment -name VERILOG_MACRO "FLY_CLK_R_125=1"' "$W/fly_brain_board.qsf"
fi

PIN_TCL="$(dirname "$QIP")/submodules/aa_sys_ddr3_mem_p0_pin_assignments.tcl"
if [ ! -f "$PIN_TCL" ]; then
    echo "ERROR: missing UniPHY pin assignments script at $PIN_TCL" >&2
    exit 1
fi

cd "$W"
FIT_ARGS=()
if [ -n "${FLY_FIT_SEED:-}" ]; then
    FIT_ARGS+=(--seed="$FLY_FIT_SEED")
fi
quartus_map fly_brain_board -c fly_brain_board
quartus_sta -t "$PIN_TCL" fly_brain_board
quartus_fit fly_brain_board -c fly_brain_board "${FIT_ARGS[@]}"
quartus_asm fly_brain_board -c fly_brain_board
quartus_sta fly_brain_board -c fly_brain_board

ls -lh "$W/output_files/fly_brain_board.sof"
