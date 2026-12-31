#!/bin/bash
# Program fly_slice_board.sof over JTAG (volatile SRAM only — flash is never written)
# and run Avalon-MM bit-exact verification vectors via System Console.
#
# Usage:
#   [CABLE=1] [SKIP_PGM=0] ./run_card.sh <bitstream.sof> <vectors.cmd>
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
SOF=${1:?usage: run_card.sh <bitstream.sof> <vectors.cmd>}
CMD=${2:?usage: run_card.sh <bitstream.sof> <vectors.cmd>}
CABLE=${CABLE:-1}

if [ -n "${QUARTUS_ROOTDIR:-}" ]; then
    export PATH="$QUARTUS_ROOTDIR/bin:$QUARTUS_ROOTDIR/sopc_builder/bin:$PATH"
fi
export LC_ALL=C

jtagconfig
if [ "${SKIP_PGM:-0}" != "1" ]; then
    quartus_pgm -c "$CABLE" -m jtag -o "p;$(realpath "$SOF")@1"
fi

system-console -cli -disable_readline \
    --script="$D/fly_slice_card.tcl" "$(realpath "$CMD")" \
    </dev/null
