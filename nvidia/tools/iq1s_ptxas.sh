#!/bin/sh
# Compiles nvidia/src/kernels/dsx.cu for one arch as a cubin in the dsx-nvcc-local:12.6 container (build.rs optimization flags) and keeps the ptxas report of the
# fast MoE kernels plus the SASS of the module.
# usage: nvidia/tools/iq1s_ptxas.sh <arch: 75|86> [outdir]   (default: <repo>/logs/iq1s-ptxas, gitignored; an outdir must be inside the repo, it is mounted into the container)
#   NVCC_EXTRA="-DTILE_ONLY=2019 ..."  extra nvcc flags (TILE_ONLY folds the merged kernels' format dispatch to one format)
#   KRE='moe_(gu|down)_fast|xgemv'      awk regex of the kernels to report (default: the fast MoE kernels and xgemv)
set -e
arch=${1:?arch 75 or 86}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${2:-"$repo/logs/iq1s-ptxas"}
kre=${KRE:-'moe_(gu|down)_fast|xgemv'}
mkdir -p "$out"
rel=$(python3 -c 'import os,sys;print(os.path.relpath(sys.argv[1],sys.argv[2]))' "$out" "$repo")
docker run --rm --user "$(id -u):$(id -g)" -v "$repo":/w -w /w/nvidia dsx-nvcc-local:12.6 sh -ec "
  nvcc -cubin -std=c++17 -O3 --prec-div=true --prec-sqrt=true -lineinfo -Xptxas=-v -arch=sm_$arch ${NVCC_EXTRA:-} src/kernels/dsx.cu -o /w/$rel/dsx_sm$arch.cubin 2> /w/$rel/ptxas_sm$arch.txt
  cuobjdump -sass /w/$rel/dsx_sm$arch.cubin > /w/$rel/dsx_sm$arch.sass"
# one report line per kernel: name, registers, barriers, smem, and its spills
awk -v re="$kre" '/Compiling entry function/ {n=$0; sub(/.*function .?/,"",n); sub(/.? for .*/,"",n); want = (n ~ re)} want && /spill/ {print n ": " $0} want && /Used [0-9]+ registers/ {print n ": " $0; want=0}' "$out/ptxas_sm$arch.txt" > "$out/regs_sm$arch.txt"
cat "$out/regs_sm$arch.txt"
