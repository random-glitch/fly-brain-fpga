#!/bin/bash
# Build the Phase 2 Stratix V 1,000-neuron slice bitstream (Quartus Prime Standard 25.1+).
# Requires QUARTUS_ROOTDIR (or quartus_map on PATH). Output: hw/board/output_files/fly_slice_board.sof
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${QUARTUS_ROOTDIR:-}" ]; then
    export PATH="$QUARTUS_ROOTDIR/bin:$QUARTUS_ROOTDIR/sopc_builder/bin:$PATH"
fi

mkdir -p gen output_files
if [ "${SKIP_QSYS:-0}" != "1" ] || [ ! -f gen/jtag_sys/synthesis/jtag_sys.qip ]; then
    (
        cd gen
        rm -rf jtag_sys jtag_sys.qsys
        qsys-script --script=../make_jtag_qsys.tcl
        qsys-generate jtag_sys.qsys --synthesis=VERILOG --part=5SGSMD5K2F40I3L
    )
fi

quartus_map fly_slice_board -c fly_slice_board
quartus_fit fly_slice_board -c fly_slice_board
quartus_asm fly_slice_board -c fly_slice_board
quartus_sta fly_slice_board -c fly_slice_board

ls -lh output_files/fly_slice_board.sof
