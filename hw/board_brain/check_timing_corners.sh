#!/bin/bash
# Usage: check_timing_corners.sh BUILD_DIR [TAG]
# Check all eight valid 850 mV corners for the Stratix V 5SGSMD5K2F40I3L.
# A zero quartus_sta exit code alone is not timing closure; inspect the worst
# slack printed for every log and the full paths for any violation.
set -u
build_dir=${1:?build directory required}
tag=${2:-timing}
B="$(cd "$(dirname "$0")" && pwd)"
cd "$build_dir" || exit 1
if [ -n "${QUARTUS_ROOTDIR:-}" ]; then
    export PATH="$QUARTUS_ROOTDIR/bin:$PATH"
fi
if [ -n "${SV_HIP_PRELOAD:-}" ]; then
    export LD_PRELOAD="$SV_HIP_PRELOAD"
fi
status="${TMPDIR:-/tmp}/fly_${tag}_corners.status"
: > "$status"
failed=0
for model in slow fast; do
    for temp in 100 0 85 -40; do
        name="${model}_${temp}"
        log="${TMPDIR:-/tmp}/fly_${tag}_${name}.log"
        FLY_STA_MODEL="$model" FLY_STA_TEMP="$temp" \
            quartus_sta -t "$B/sta_corners.tcl" fly_brain_board -c fly_brain_board \
            > "$log" 2>&1
        rc=$?
        metrics=$(python3 -c 'import re,sys; s=open(sys.argv[1], errors="replace").read(); a=[float(x) for x in re.findall(r"Path #\d+: Setup slack is\s+([-+0-9.eE]+)",s)]; b=[float(x) for x in re.findall(r"Path #\d+: Hold slack is\s+([-+0-9.eE]+)",s)]; print(f"{min(a):.3f} {min(b):.3f}" if a and b else "unknown unknown")' "$log")
        read -r setup_worst hold_worst <<< "$metrics"
        printf '%s rc=%d setup_worst=%s hold_worst=%s log=%s\n' "$name" "$rc" "$setup_worst" "$hold_worst" "$log" | tee -a "$status"
        if [ "$rc" -ne 0 ] || [ "$setup_worst" = unknown ] || [ "$hold_worst" = unknown ]; then
            failed=1
        else
            python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= 0 and float(sys.argv[2]) >= 0 else 1)' "$setup_worst" "$hold_worst" || failed=1
        fi
    done
done
exit "$failed"
