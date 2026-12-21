#!/bin/sh
# Builds and runs the host emulation of the Wave 14A kernel (wave14a_host_emu.cpp) on the kernel source as it is in nvidia/src/kernels:
# hc_part_fin14a (wave10a_kernels.cuh) against the original hc_part_fin, extracted from wave10a_kernels.cuh and dsx.cu.
# usage: nvidia/tools/wave14a_host_emu.sh [outdir] [test]   (default outdir: <repo>/logs/wave14a-host-emu, gitignored; test: hc_part_fin14a)
#   FMA=off|fast: the host compiler's -ffp-contract (default off: the emulator's mul and add stay apart, as the device's --fmad=false image has
#   them; fast contracts a * b + c as nvcc's default --fmad=true does): the new kernel must match the original under both
#   MUTANT=1..N: inject one bug into a copy of the NEW kernel's text, the run must FAIL (the table below says what each breaks)
#   MUTANT=all: run every mutant, fail unless every one is caught
set -e
here=$(cd "$(dirname "$0")" && pwd)
k="$here/../src/kernels"
out=${1:-"$here/../../logs/wave14a-host-emu"}
test_name=${2:-}
mkdir -p "$out"
out=$(cd "$out" && pwd)  # absolute: the emulator #includes the generated text from there
fma=${FMA:-off}

build() {  # $1 = mutant number (0: none), $2 = output binary
python3 -I - "$k" "$out/gen_$1.h" "$1" <<'PY'
import re, sys
kd, dst, mutant = sys.argv[1], sys.argv[2], int(sys.argv[3])
rd = lambda f: open(f"{kd}/{f}").read()

def extract(text, head):
    """the definition that starts at `head`: up to the brace that closes its body"""
    assert text.count(head) == 1, f"{head!r} appears {text.count(head)} times"
    i = text.index(head)
    j = text.index("{", i)
    depth, k = 0, j
    while True:
        c = text[k]
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: break
        k += 1
    return text[i:k + 1]

dsx, w10 = rd("dsx.cu"), rd("wave10a_kernels.cuh")
new_head = 'extern "C" __global__ void hc_part_fin14a('
old_head = 'extern "C" __global__ void hc_part_fin('
new_k = extract(w10, new_head)
old_k = extract(w10, old_head)

# the new kernel's text, one row per mutant: (old, new), each must appear once in hc_part_fin14a's text
M = {
    1: ("const int i0 = blockIdx.x * HCPF_GROUP, t = blockIdx.y, sp = blockIdx.z;", "const int i0 = blockIdx.x * HCPF_GROUP + 1, t = blockIdx.y, sp = blockIdx.z;"),  # group base off by one
    2: ("== gridDim.x * gridDim.z - 1", "== gridDim.x * gridDim.z - 2"),                                                       # the row's finish runs one block early
    3: ("const int ni = min(HCPF_GROUP, 25 - i0);", "const int ni = min(HCPF_GROUP, 24 - i0);"),                            # the last group (dot 24) is empty
    4: ("part[((size_t)t * 25 + i0 + q) * S + sp] = a;", "part[((size_t)t * 25 + i0 + q) * S + (sp ^ 1)] = a;"),            # two splits' partials swap places
    5: ("acc[q] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;", "acc[q] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z;"),  # sum of squares drops the 4th lane
    6: ("  if (lane == 0) cnt[t] = 0;\n", ""),                                                                                # the counter is never put back
    7: ("lane < 24 ? __fmul_rn(a2, r) : 0.f", "lane < 24 ? __fmul_rn(a2, 1.f) : 0.f"),                                      # the rsqrt scale of the dots is dropped
    8: ("    if (q < ni) {\n      const float a = block_sum(acc[q], sh);", "    if (q + 1 < ni) {\n      const float a = block_sum(acc[q], sh);"),  # the last dot of each group is never written
    9: ("const float a = block_sum(acc[q], sh);", "const float a = block_sum(acc[0], sh);"),                                  # every dot takes dot 0's partial
    10: ("acc[q] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;", "acc[q] += wv.y * xv.x + wv.x * xv.y + wv.z * xv.z + wv.w * xv.w;"),  # lanes 0 and 1 of the dot are crossed
    11: ("for (int s = 0; s < S; s++) ss +=", "for (int s = 0; s < S - 1; s++) ss +="),                                      # the last split's sum of squares is missing
    12: ("      if (q < ni) {\n        const int i = i0 + q;", "      if (q < HCPF_GROUP && q < ni) {\n        const int i = i0 + q;"),  # NOT a bug (equivalent): the run must PASS, control
}
if mutant:
    old, new = M[mutant]
    assert new_k.count(old) == 1, f"mutant {mutant}: {old!r} appears {new_k.count(old)} times"
    new_k = new_k.replace(old, new)

parts = []
parts.append("\n".join(re.findall(r"^#define HCPF_GROUP.*$", w10, re.M)))
for head in ["__device__ __forceinline__ float warp_sum(float v)", "__device__ float block_sum(float v, float *sh)",
             "__device__ __forceinline__ void hc_finish_warp("]:
    parts.append(extract(dsx, head))
parts.append(old_k)
parts.append(new_k)
open(dst, "w").write("\n\n".join(parts) + "\n")
PY
c++ -std=c++17 -O1 -pthread -ffp-contract=$fma -fno-strict-aliasing -Wall -Wno-unknown-pragmas -Wno-deprecated-declarations -Wno-unused-function -Wno-unused-variable \
  -DWAVE14A_GEN="\"$out/gen_$1.h\"" "$here/wave14a_host_emu.cpp" -o "$2"
}

if [ "${MUTANT:-0}" = all ]; then
  n=$(grep -c '^    [0-9]*: (' "$0")
  missed=0
  for m in $(seq 1 "$n"); do
    build "$m" "$out/emu_$m"
    if EMU_FAIL_FAST=1 "$out/emu_$m" "${test_name:-hc_part_fin14a}" > "$out/mutant_$m.log" 2>&1; then
      # the one equivalent mutant (12) is the control: it must pass, every other one must fail
      if [ "$m" = 12 ]; then echo "mutant $m: equivalent change, passes as it must"; else echo "mutant $m: NOT CAUGHT"; missed=$((missed + 1)); fi
    else
      if [ "$m" = 12 ]; then echo "mutant $m: FAILED, but it is an equivalent change"; missed=$((missed + 1)); else echo "mutant $m: caught ($(grep -m1 -E '^(FAIL|DEADLOCK)' "$out/mutant_$m.log" | cut -c1-110))"; fi
    fi
  done
  [ "$missed" = 0 ] && echo "all $n mutants behave (11 caught, 1 control passes)" || { echo "$missed of $n mutants not caught"; exit 1; }
  exit 0
fi
build "${MUTANT:-0}" "$out/emu"
# a mutant only has to be caught: stop at its first failing check
if [ "${MUTANT:-0}" != 0 ]; then export EMU_FAIL_FAST=1; fi
"$out/emu" $test_name
