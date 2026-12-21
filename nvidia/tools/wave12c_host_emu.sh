#!/bin/sh
# Builds and runs the host emulation of the Wave 12C kernels (wave12c_host_emu.cpp) on the kernel source as it is in nvidia/src/kernels: the new merge
# and the new descriptor-argument kernel (batch32_kernels.cuh) against the original kernels they stand beside, extracted from dsx.cu / batch32_kernels.cuh.
# usage: nvidia/tools/wave12c_host_emu.sh [outdir] [test]   (default outdir: <repo>/logs/wave12c-host-emu, gitignored; test: merge pack, default both)
#   FMA=off|fast: the host compiler's -ffp-contract (default off: the emulator's mul and add stay apart, as the device's --fmad=false image has them; fast
#   contracts a * b + c as nvcc's default --fmad=true does): the new kernels must match the original under both
#   MUTANT=1..N: inject one bug into a copy of the NEW kernels' text, the run must FAIL (the table below says what each breaks)
#   MUTANT=all: run every mutant, fail unless every one is caught
set -e
here=$(cd "$(dirname "$0")" && pwd)
k="$here/../src/kernels"
out=${1:-"$here/../../logs/wave12c-host-emu"}
test_name=${2:-}
mkdir -p "$out"
out=$(cd "$out" && pwd)  # absolute: the emulator #includes the generated text from there
fma=${FMA:-off}

build() {  # $1 = mutant number (0: none), $2 = output binary
python3 -I - "$k" "$out/gen_$1.h" "$1" <<'PY'
import re, sys
kd, dst, mutant = sys.argv[1], sys.argv[2], int(sys.argv[3])
rd = lambda f: open(f"{kd}/{f}").read()

def extract(text, head, tail=""):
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
    return text[i:k + 1] + tail

dsx, b32 = rd("dsx.cu"), rd("batch32_kernels.cuh")

# the new kernels' text, one row per mutant: (old, new, occurrences of old, suite)
M = {
    1: ("vb[j] = j < S ? *(const float2 *)(p0 + j * zs", "vb[j] = j + 1 < S ? *(const float2 *)(p0 + j * zs", 1, "merge"),   # the first chunk's last split never loads
    2: ("sm[tid] = pz[hd];", "sm[tid] = pz[hd + 1];", 1, "merge"),                                                   # the maxima are read from the sums
    3: ("sl[tid] = pz[hd + 1];", "sl[tid] = pz[hd];", 1, "merge"),                                                   # the sums are read from the maxima
    4: ("for (int z = 0; z < S; z++) M = fmaxf(M, sm[z]);", "for (int z = 0; z < S - 1; z++) M = fmaxf(M, sm[z]);", 1, "merge"),  # the last split is out of the max
    5: ("sf[tid] = expf(sm[tid] - M);", "sf[tid] = expf(sm[tid] - sm[0]);", 1, "merge"),                              # the weights are taken against split 0, not the max
    6: ("  __syncthreads();\n  float L = 0.f, a0 = 0.f, a1 = 0.f;", "  float L = 0.f, a0 = 0.f, a1 = 0.f;", 1, "merge"),    # the weights are read before every thread wrote its own
    7: ("  __syncthreads();\n  float M = -1e30f;", "  float M = -1e30f;", 1, "merge"),                                  # the maxima are read before every thread wrote its own
    8: ("if (z0 + j < S) {", "if (z0 + j < S - 1) {", 1, "merge"),                                                  # the last split is not summed
    9: ("L += sl[z0 + j] * f;", "L += sl[z0 + j];", 1, "merge"),                                                     # the sum is not weighted
    10: ("a1 += vb[j].y * f;", "a1 += vb[j].x * f;", 1, "merge"),                                                     # the odd dim takes the even dim's value
    11: ("(z0 + MERGE12C_CH + j) * zs + 2 * tid) : make_float2", "(z0 + MERGE12C_CH + j + 1) * zs + 2 * tid) : make_float2", 1, "merge"),  # the next chunk loads one split late
    12: ("L += expf(sinks[h] - M);", "L += expf(sinks[0] - M);", 1, "merge"),                                          # every head takes head 0's sink
    13: ("float ang = (float)a.pos * freqs[p];", "float ang = (float)(a.pos + 1) * freqs[p];", 1, "merge"),           # the rotation is one position off
    14: ("    sn = -sn;\n", "", 1, "merge"),                                                                          # the inverse RoPE turns the wrong way
    15: ("for (int off = 1; off < 16; off <<= 1) amax", "for (int off = 1; off < 8; off <<= 1) amax", 1, "merge"),   # the fake-FP8 group max misses half its 16 threads
    16: ("float *oh = o + ((size_t)blockIdx.x * H + h) * hd;", "float *oh = o + ((size_t)blockIdx.x * H) * hd;", 1, "merge"),  # every head writes head 0's row
    17: ("float M = -1e30f;\n  for", "float M = 0.f;\n  for", 1, "merge"),                                           # the max starts at 0
    18: ("x0 = __fmaf_rn(u, cs, -__fmul_rn(v, sn));", "x0 = __fmaf_rn(u, cs, __fmul_rn(v, sn));", 1, "merge"),         # the RoPE's first output takes the wrong sign
    19: ("if (threadIdx.x == 0) d[blockIdx.x] = a;", "if (threadIdx.x == 0) d[blockIdx.x + 1] = a;", 1, "pack"),       # a descriptor lands one slot late
    20: ("const BatchAttn a = pk.a[blockIdx.x];", "const BatchAttn a = pk.a[0];", 1, "pack"),                          # every stream takes stream 0's descriptor
    21: ("  if (threadIdx.x == 0) d[blockIdx.x] = a;\n", "", 1, "pack"),                                              # the descriptors are never stored
    22: ("#define MERGE12C_CH 8 ", "#define MERGE12C_CH 4 ", 1, "merge"),                                              # NOT a bug (a smaller chunk: the same sums): the run must PASS, see below
}
suites = {m: M[m][3] for m in M}
if mutant:
    old, new, n, _ = M[mutant]
    assert b32.count(old) == n, f"mutant {mutant}: {old!r} appears {b32.count(old)} times, expected {n}"
    b32 = b32.replace(old, new)

parts = []
parts.append("\n".join(re.findall(r"^#define (?:MERGE12C_|BATCH_ATTN_PACK).*$", b32, re.M)))
for head in ["__device__ __forceinline__ float warp_sum(float v)", "__device__ __forceinline__ float warp_max(float v)", "__device__ __forceinline__ float bf16r(float x)",
             "__device__ float block_sum(float v, float *sh)", "__device__ float e4m3_round(float v)", "__device__ float pow2_ceil(float x)",
             "__device__ __forceinline__ void kv_norm_rope_store_body(", "__device__ __forceinline__ void sparse_attn_merge_rf_body("]:
    parts.append(extract(dsx, head))
parts.append(extract(b32, "struct BatchAttn {", ";"))
parts.append(extract(b32, "struct BatchAttnPack {", ";"))
for head in ['extern "C" __global__ void kv_norm_rope_store_batch(', 'extern "C" __global__ void sparse_attn_merge_rf_batch(',
             'extern "C" __global__ void __launch_bounds__(256, 4)\nsparse_attn_merge_rf_batch12c(', 'extern "C" __global__ void kv_norm_rope_store_batch12c(']:
    parts.append(extract(b32, head))
open(dst, "w").write("\n\n".join(parts) + "\n")
PY
c++ -std=c++17 -O1 -pthread -ffp-contract=$fma -fno-strict-aliasing -Wall -Wno-unknown-pragmas -Wno-deprecated-declarations -Wno-unused-function -Wno-unused-variable \
  -DWAVE12C_GEN="\"$out/gen_$1.h\"" "$here/wave12c_host_emu.cpp" -o "$2"
}

# the suite each mutant targets: the table above, third column (kept here so a mutant does not wait behind the other suite)
suite_of() { case $1 in 19|20|21) echo pack ;; *) echo merge ;; esac; }

if [ "${MUTANT:-0}" = all ]; then
  n=$(grep -c '^    [0-9]*: (' "$0")
  missed=0
  for m in $(seq 1 "$n"); do
    build "$m" "$out/emu_$m"
    if EMU_FAIL_FAST=1 "$out/emu_$m" "${test_name:-$(suite_of "$m")}" > "$out/mutant_$m.log" 2>&1; then
      # the one equivalent mutant (22) is the control: it must pass, every other one must fail
      if [ "$m" = 22 ]; then echo "mutant $m: equivalent change, passes as it must"; else echo "mutant $m: NOT CAUGHT"; missed=$((missed + 1)); fi
    else
      if [ "$m" = 22 ]; then echo "mutant $m: FAILED, but it is an equivalent change"; missed=$((missed + 1)); else echo "mutant $m: caught ($(grep -m1 -E '^(FAIL|DEADLOCK)' "$out/mutant_$m.log" | cut -c1-110))"; fi
    fi
  done
  [ "$missed" = 0 ] && echo "all $n mutants behave (21 caught, 1 control passes)" || { echo "$missed of $n mutants not caught"; exit 1; }
  exit 0
fi
build "${MUTANT:-0}" "$out/emu"
# a mutant only has to be caught: stop at its first failing check
if [ "${MUTANT:-0}" != 0 ]; then export EMU_FAIL_FAST=1; fi
"$out/emu" $test_name
