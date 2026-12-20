#!/bin/sh
# Builds and runs the host emulation of the Wave 10A kernels (wave10a_host_emu.cpp) on the kernel source as it is in nvidia/src/kernels: the new fused
# kernels (wave10a_kernels.cuh, repack_expert in expert_fast.cuh) against the original kernels they replace, extracted from dsx.cu / sm75.cuh /
# turing_custom.cuh / batch32_kernels.cuh / expert_fast.cuh.
# usage: nvidia/tools/wave10a_host_emu.sh [outdir] [test]   (default outdir: <repo>/logs/wave10a-host-emu, gitignored; test: hc_part_fin combine swiglu
#   round rms hc_pre_norm_act repack, default all)
#   MUTANT=1..N: inject one bug into a copy of the NEW kernels' text, the run must FAIL (the table below says what each breaks)
#   MUTANT=all: run every mutant, fail unless every one is caught
set -e
here=$(cd "$(dirname "$0")" && pwd)
k="$here/../src/kernels"
out=${1:-"$here/../../logs/wave10a-host-emu"}
test_name=${2:-}
mkdir -p "$out"
out=$(cd "$out" && pwd)  # absolute: the emulator #includes the generated text from there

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

dsx, sm75, tc, b32, ef, w10 = rd("dsx.cu"), rd("sm75.cuh"), rd("turing_custom.cuh"), rd("batch32_kernels.cuh"), rd("expert_fast.cuh"), rd("wave10a_kernels.cuh")

# the new kernels' text, one row per mutant: (old, new, occurrences of old)
M = {
    1: ("== gridDim.x * gridDim.z - 1", "== gridDim.x * gridDim.z - 2", 1),                       # hc_part_fin: the row's reduce runs one block early
    2: ("  if (lane == 0) cnt[t] = 0;\n", "", 1),                                                  # the counter is never put back
    3: ("lane < 24 ? __fmul_rn(a2, r) : 0.f", "lane < 24 ? a2 : 0.f", 1),                                    # the rsqrt scale of the dots is dropped
    4: ("for (int s = 0; s < S; s++) ss +=", "for (int s = 0; s < S - 1; s++) ss +=", 1),           # the last split's sum of squares is missing
    5: ("part[((size_t)t * 25 + i) * S + sp] = acc;", "part[((size_t)t * 25 + i) * S + (sp ^ 1)] = acc;", 1),  # the partials of two splits swap places
    6: ("  if (cpu_mask & 4) v +=", "  if (cpu_mask & 2) v +=", 1),                                # combine_post_rows: slot 3 is read as slot 2
    7: ("hr[k * dim + i] = bf16r(hr[k * dim + i] + pr[k] * y);", "hr[k * dim + i] = bf16r(hr[k * dim + i] + pr[0] * y);", 1),  # one post weight for all four streams
    8: ("hc_post_elem(hr, i, dim, mixes + r * 24, av);", "hc_post_elem(hr, i, dim, mixes + r * 24, v);", 1),  # hc_post reads the unrounded sum
    9: ("const float *pr = post_prev + r * 24;", "const float *pr = post_prev;", 1),                # every row takes row 0's previous post weights
    10: ("m = fmaxf(m, fabsf(v));\n  }\n  act_f16_row(xr,", "m = fmaxf(m, v);\n  }\n  act_f16_row(xr,", 1),  # round_act_f16: the max of the values, not of their magnitudes
    11: ("14 - ilogbf(m)", "13 - ilogbf(m)", 1),                                                   # act_f16_row: the scale is one binade low
    12: ("fminf(fmaxf(u[(size_t)t * ldgu + i], -lim), lim)", "fminf(u[(size_t)t * ldgu + i], lim)", 1),  # swiglu_act_f16: the up projection is not clamped from below
    13: ("    xr[i] = v;\n", "", 1),                                                                # round_act_f16 does not write the rounded values back
    14: ("const float v = round ? bf16r(v0) : v0;\n    o[i] = v;", "const float v = v0;\n    o[i] = v;", 1),  # rms_act_f16 never rounds
    15: ("if (j == (int)blockIdx.x) {\n        y[i] = v;", "if (j == 0) {\n        y[i] = v;", 1),  # hc_pre_norm_act_rows: every block writes the first chunk
    16: ("[(base >> 3) + threadIdx.x]", "[(base >> 4) + threadIdx.x]", 1),                         # the f16 chunk lands in the wrong place
    17: ("((float *)(x16 + (size_t)gridDim.y * d))[blockIdx.y]", "((float *)(x16 + (size_t)gridDim.y * d))[0]", 1),  # every row's scale goes to slot 0
    18: ("else if (j <= WB) body[blk * WB + (j - 1)] = v;", "else if (j < WB) body[blk * WB + (j - 1)] = v;", 1),  # repack: the last body word of each block is lost
    19: ("if (j == 0) dd[blk] = v;", "if (j == 0) dd[blk + 1] = v;", 1),                           # repack: d lands one block late
    20: ("const size_t n = min((size_t)blockDim.x, nb_total - b0);", "const size_t n = blockDim.x;", 1),  # repack: the last CUDA block runs past the matrix
    21: ("else tail[blk * WT + (j - 1 - WB)] = v;", "else tail[blk * WT + (j - WB)] = v;", 1),       # repack: the tail words shift by one
    22: ("if (BODY == 0) {  // plain copy\n    uint16_t *d = (uint16_t *)dst + b0 * W;", "if (BODY == 0) {  // plain copy\n    uint16_t *d = (uint16_t *)dst + b0 * W + 1;", 1),  # repack: the plain copy is shifted by a word
    23: ("case 22: repack_move<82, 64, 16>(src, dst, nb); return;", "case 22: repack_move<82, 64, 8>(src, dst, nb); return;", 1),  # repack: IQ2_S's tail is 8 bytes, not 16
    24: ("  __threadfence();\n  __syncthreads();\n  if (threadIdx.x == 0) last =", "  __syncthreads();\n  if (threadIdx.x == 0) last = 0 &&", 1),  # hc_part_fin: no row ever finishes (the mixes stay unwritten)
}
if mutant:
    old, new, n = M[mutant]
    in_ef = mutant in (18, 19, 20, 21, 22, 23)
    target = ef if in_ef else w10
    assert target.count(old) == n, f"mutant {mutant}: {old!r} appears {target.count(old)} times, expected {n}"
    target = target.replace(old, new)
    if in_ef: ef = target
    else: w10 = target

parts = []
# macros of the exchange layout
parts.append("\n".join(re.findall(r"^#define XCH_.*$", dsx, re.M)))
parts.append("#define MAXT 8")
parts.append(extract(sm75, "__device__ __forceinline__ uint32_t pack_f16(float a, float b)"))
for head in ["__device__ __forceinline__ float warp_sum(float v)", "__device__ __forceinline__ float warp_max(float v)", "__device__ __forceinline__ float bf16r(float x)",
             "__device__ __forceinline__ void hc_post_elem(", "__device__ float block_sum(float v, float *sh)"]:
    parts.append(extract(dsx, head))
for head in ['extern "C" __global__ void round_bf16(', 'extern "C" __global__ void rmsnorm(', 'extern "C" __global__ void hc_post(', 'extern "C" __global__ void swiglu(',
             'extern "C" __global__ void combine_experts(', 'extern "C" __global__ void hc_add_post_rows(', 'extern "C" __global__ void hc_part(',
             'extern "C" __global__ void hc_reduce(', "__device__ __forceinline__ void hc_finish_warp(", 'extern "C" __global__ void hc_finish_w(']:
    parts.append(extract(dsx, head))
parts.append(extract(tc, 'extern "C" __global__ void __launch_bounds__(256) q6k_act_f16_75('))
parts.append(extract(b32, 'extern "C" __global__ void __launch_bounds__(1024) hc_pre_norm_rows('))
# repack: its helpers, the original body, its reference kernel, the new kernels (expert_fast.cuh from the section's comment to prefill's dequant)
i = ef.index("// ---------------------------------------------------------------- upload-time repacking")
j = ef.index("// weight (r, c) of a repacked matrix")
parts.append(ef[i:j])
parts.append(w10)
open(dst, "w").write("\n\n".join(parts) + "\n")
PY
c++ -std=c++17 -O1 -pthread -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unknown-pragmas -Wno-deprecated-declarations -Wno-unused-function -Wno-unused-variable \
  -DWAVE10A_GEN="\"$out/gen_$1.h\"" "$here/wave10a_host_emu.cpp" -o "$2"
}

if [ "${MUTANT:-0}" = all ]; then
  n=$(grep -c '^    [0-9]*: (' "$0")
  missed=0
  for m in $(seq 1 "$n"); do
    build "$m" "$out/emu_$m"
    # the suite that targets the mutant (hc_part_fin alone takes minutes: not every mutant should wait behind it)
    case $m in 1|2|3|4|5|24) t=hc_part_fin ;; 6|7|8|9) t=combine ;; 10|11|13) t=round ;; 12) t=swiglu ;; 14) t=rms ;; 15|16|17) t=hc_pre_norm_act ;; *) t=repack ;; esac
    if EMU_FAIL_FAST=1 "$out/emu_$m" "${test_name:-$t}" > "$out/mutant_$m.log" 2>&1; then
      echo "mutant $m: NOT CAUGHT"
      missed=$((missed + 1))
    else
      echo "mutant $m: caught ($(grep -m1 -E '^(FAIL|DEADLOCK)' "$out/mutant_$m.log" | cut -c1-110))"
    fi
  done
  [ "$missed" = 0 ] && echo "all $n mutants caught" || { echo "$missed of $n mutants not caught"; exit 1; }
  exit 0
fi
build "${MUTANT:-0}" "$out/emu"
# a mutant only has to be caught: stop at its first failing check
if [ "${MUTANT:-0}" != 0 ]; then export EMU_FAIL_FAST=1; fi
"$out/emu" $test_name
