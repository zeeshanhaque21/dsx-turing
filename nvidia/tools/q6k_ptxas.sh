#!/bin/sh
# Compiles nvidia/src/kernels/dsx.cu for one arch in the dsx-nvcc-local:12.6 container (the build.rs flags) and keeps the ptxas report of the
# fused Q6 GEMM kernels plus the SASS of each one.
# usage: nvidia/tools/q6k_ptxas.sh <arch: 75|86> [outdir]   (default: <repo>/logs/q6k-ptxas, gitignored; an outdir must be inside the repo, it is mounted into the container)
set -e
arch=${1:?arch 75 or 86}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${2:-"$repo/logs/q6k-ptxas"}
mkdir -p "$out"
rel=$(python3 -c 'import os,sys;print(os.path.relpath(sys.argv[1],sys.argv[2]))' "$out" "$repo")
docker run --rm -v "$repo":/w -w /w/nvidia dsx-nvcc-local:12.6 sh -ec "
  nvcc -cubin -std=c++17 -O3 --prec-div=true --prec-sqrt=true -lineinfo -Xptxas=-v -arch=sm_$arch src/kernels/dsx.cu -o /w/$rel/dsx_sm$arch.cubin 2> /w/$rel/ptxas_sm$arch.txt
  cuobjdump -sass /w/$rel/dsx_sm$arch.cubin > /w/$rel/dsx_sm$arch.sass"
# one report line per fused Q6 kernel: name, registers, spills, stack, smem
awk '/Compiling entry function/ {n=$0; sub(/.*function .?/,"",n); sub(/.? for .*/,"",n); want = (n ~ /q6k_/)} want && /Used [0-9]+ registers/ {print n ": " $0; want=0}' "$out/ptxas_sm$arch.txt" > "$out/q6k_regs_sm$arch.txt"
awk '/Compiling entry function/ {n=$0; sub(/.*function .?/,"",n); sub(/.? for .*/,"",n); want = (n ~ /q6k_/)} want && /spill/ {print n ": " $0}' "$out/ptxas_sm$arch.txt" > "$out/q6k_spills_sm$arch.txt"
cat "$out/q6k_regs_sm$arch.txt"
