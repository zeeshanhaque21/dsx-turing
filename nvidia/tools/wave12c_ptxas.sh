#!/bin/sh
# Compiles nvidia/src/kernels/dsx.cu for one arch in the dsx-nvcc-local:12.6 container (the build.rs flags) and keeps the ptxas report and the SASS.
# Writes <outdir>/regs_sm<arch>.txt, one line per kernel (name, registers, spill stores / loads, stack, smem), so a before / after pair is a plain diff:
# every kernel but the Wave 12C ones must be identical.
# usage: nvidia/tools/wave12c_ptxas.sh <arch: 75|86> [outdir]   (default: <repo>/logs/wave12c-ptxas, gitignored; an outdir must be inside the repo, it is mounted into the container)
set -e
arch=${1:?arch 75 or 86}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${2:-"$repo/logs/wave12c-ptxas"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
rel=$(python3 -I -c 'import os,sys;print(os.path.relpath(sys.argv[1],sys.argv[2]))' "$out" "$repo")
docker run --rm -v "$repo":/w -w /w/nvidia dsx-nvcc-local:12.6 sh -ec "
  nvcc -cubin -std=c++17 -O3 --prec-div=true --prec-sqrt=true -lineinfo -Xptxas=-v -arch=sm_$arch src/kernels/dsx.cu -o /w/$rel/dsx_sm$arch.cubin 2> /w/$rel/ptxas_sm$arch.txt
  cuobjdump -sass /w/$rel/dsx_sm$arch.cubin > /w/$rel/dsx_sm$arch.sass"
# ptxas prints "Compiling entry function 'name' for 'sm_75'", then "Function properties for name", spill / stack lines, then "Used N registers, ..."
awk '/Compiling entry function/ {n=$0; sub(/.*function .?/,"",n); sub(/.? for .*/,"",n)}
     /bytes stack frame/ {st=$0}
     /Used [0-9]+ registers/ {print n ": " st " | " $0}' "$out/ptxas_sm$arch.txt" | sed 's/  */ /g' | sort > "$out/regs_sm$arch.txt"
wc -l "$out/regs_sm$arch.txt"
