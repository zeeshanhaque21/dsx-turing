#!/bin/sh
# Builds and runs the host emulation of the fused Q6 HMMA GEMM (q6k_hmma75_host_emu.cpp) on the kernel source as it is in turing_custom.cuh.
# usage: nvidia/tools/q6k_hmma75_host_emu.sh [outdir]   (default: <repo>/logs/q6k-host-emu, gitignored)
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../../logs/q6k-host-emu"}
mkdir -p "$out"
sed -n '/^\/\/ q6h:begin/,/^\/\/ q6h:end/p' "$here/../src/kernels/turing_custom.cuh" > "$out/q6h_region.inc"
grep -q q6k_gemm_hmma75_m32_r16 "$out/q6h_region.inc"  # the markers still wrap the kernels
c++ -std=c++17 -O1 -pthread -fno-strict-aliasing -Wall -Wno-unknown-pragmas -I"$out" "$here/q6k_hmma75_host_emu.cpp" -o "$out/emu"
"$out/emu"
