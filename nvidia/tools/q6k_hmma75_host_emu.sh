#!/bin/sh
# Builds and runs the host emulation of the fused Q6 HMMA GEMM (q6k_hmma75_host_emu.cpp) on the kernel source as it is in turing_custom.cuh:
# q6k_gemm_hmma75_{m16,m32}_{r64,r32,r16} and q6k_gemm_hmma75_m8_{r32,r16} against an independent double model, and m8 / m16 / m32 bit for bit against each other;
# Wave 11B: q6k_gemm_hmma75_m8_r16_pair, q6k_gemm_hmma75_m8_r16_swiglu and the q6k_gemm_hmma75_m8_{r32,r16}_k512 kernels bit for bit against the single-matrix kernels.
# Wave 12B: q6k_gemm_hmma75_m8_r16_pair_k512 and q6k_gemm_hmma75_m8_{r32,r16}_k512t (k512 with the k % 512 == 256 tail) the same way, and every global load must stay inside the case's buffers.
# usage: nvidia/tools/q6k_hmma75_host_emu.sh [outdir]   (default: <repo>/logs/q6k-host-emu, gitignored)
#   FULL=1: the real row counts of the big matrices (slow)
#   MUTANT=1..35: inject one bug into the extracted kernel text; the run must FAIL (see the table below)
#   MUTANT=all: run every mutant, each must be detected (exit 0 only if all are); detected = the emulator itself reported the first failure (not a build error)
#   SAN=1: build the emulator with AddressSanitizer + UBSan (out-of-bounds reads and writes of the kernel text are errors)
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../../logs/q6k-host-emu"}
mkdir -p "$out"
if [ "${MUTANT:-0}" = all ]; then
  n=$(sed -n 's/^# MUTANT_COUNT=//p' "$0")
  missed=0
  for m in $(seq 1 "$n"); do
    MUTANT=$m "$0" "$out/mutant$m" > "$out/mutant$m.log" 2>&1 || true
    if grep -q '^FAILED (first failure, Q6EMU_FAILFAST)' "$out/mutant$m.log"; then
      echo "MUTANT $m: detected ($(sed -n 's/^MUTANT [0-9]*: //p' "$out/mutant$m.log" | head -1 | cut -c1-110))"
    else
      echo "MUTANT $m: NOT DETECTED or the run broke (see $out/mutant$m.log)"
      missed=$((missed + 1))
    fi
  done
  echo "$missed of $n mutants not detected"
  [ "$missed" = 0 ]
  exit
fi
python3 - "$here/../src/kernels/turing_custom.cuh" "$out" "${MUTANT:-0}" <<'PY'
import sys
src, out, mutant = sys.argv[1:4]
t = open(src).read()
a, b = t.index("// q6h:begin"), t.index("// q6h:end")
reg = t[a:b]
assert "q6k_gemm_hmma75_m8_r16_pair" in reg and "q6k_gemm_hmma75_m32_r16" in reg and "q6k_gemm_hmma75_m8_r32_k512" in reg and "q6k_gemm_hmma75_m8_r16_pair_k512" in reg and "q6k_gemm_hmma75_m8_r16_k512t" in reg, "the markers no longer wrap the kernels"
# MUTANT table (text, replacement); every one must make the emulation FAIL
MUT = {
    1: (": (p * SG) >> 3", ": (p >> 1)"),                                            # the chunk's d: wrong chunk for an SG = 8 pass
    2: ("if (!tail && (SG != 4 || (p & 1))) fold(", "if (!tail && (p & 1)) fold("),                       # the d fold only on odd passes: an SG = 8 chunk is one pass
    3: ("SG == 4 || q == 0 ||", "SG == 4 || q == 1 ||"),                              # d fetched into the wrong record: the fold reads 0
    4: (": nch * 8 / SG;", ": nch * 2;"),                                   # twice the passes at SG = 8
    5: ("(size_t)p * (SG * 32)", "(size_t)p * 128"),                                  # activations of the SG = 4 pass width
    6: ("gi = (size_t)p * SG + q", "gi = (size_t)p * 4 + q"),                          # weight group of the SG = 4 pass width
    7: ("const int gi = gj * KSPLIT + ks;", "const int gi = ks * (SG / KSPLIT) + gj;"),  # other warp owns other groups: at SG = 16 the chunk fold breaks (the model check sees it); 24 is the SG < 16 form
    8: ("(hw << 2) & 0x30303030u", "(hw << 3) & 0x30303030u"),                        # hi 2-bit code field of the second 4 weights
    9: ("acc[s][tt][2] += d1 * part[s][tt][2];", "acc[s][tt][2] += d0 * part[s][tt][2];"),  # the lower half rows fold the other row's d
    10: ("if (ks > 0) {", "if (ks > 1) {"),                                          # a K-split partial is lost
    11: ("pre[j] = t < T && (", "pre[j] = t + 1 < T && ("),                                  # the last token's activations are not loaded
    12: ("hi + row * (k >> 2) + gi * 8", "hi + row * (k >> 2) + gi * 4"),              # hi plane offset
    13: ("lo + row * (k >> 1) + gi * 16", "lo + row * (k >> 1) + gi * 8"),             # lo plane offset
    14: ("s1 ? bx - nb0 : bx", "s1 ? bx : bx"),                                        # pair: the second matrix's blocks start at its row nb0 * 16, not 0
    15: ("s1 ? sc1 : sc0, s1 ? d1 : d0", "s1 ? sc1 : sc0, d0"),                      # pair: the second matrix folds the first one's d
    16: ("T, ldx, s1 ? rows1 : rows0, s1 ? hi1", "T, ldx, rows0, s1 ? hi1"),           # pair: the second matrix stores with the first one's row stride
    17: ("s1 ? lo1 : lo0, x, xs", "lo0, x, xs"),                                       # pair: the second matrix reads the first one's lo plane
    18: ("fmaxf(u, -lim)", "fmaxf(u, -4.f * lim)"),                                    # swiglu: the up clamp is wider on the negative side
    19: ("acc[NSET - 1][tt][e] * si", "acc[0][tt][e] * si"),                           # swiglu: up = gate in the lower half rows of the first token pair
    20: ("const uint8_t *plo = upset ? up.lo : lo,", "const uint8_t *plo = lo,"),      # swiglu: the up rows are staged from the gate's lo plane
    21: ("if (SG == 16 && gj == SG / KSPLIT / 2 - 1) fold(0);", "if (SG == 16 && gj == SG / KSPLIT / 2 - 1) fold(8);"),  # k512: the first chunk folds the second one's d
    22: ("(p * SG + q) >> 3", "(p * SG) >> 3"),                                        # k512: both chunks of a pass fetch the first chunk's d
    23: ("* TT + tt) * NSET + s) * 4 + e) * 32 + lane] = acc[s][tt][e]", "* TT + tt) * NSET) * 4 + e) * 32 + lane] = acc[s][tt][e]"),  # swiglu: the K-split partials of gate and up share one slot
    24: ("const int gi = gj * KSPLIT + ks;", "const int gi = (SG == 16) ? (gj * KSPLIT + ks) : (ks * (SG / KSPLIT) + gj);"),  # 7 for SG 4 / 8 only: other fp32 order, same sums to rounding: only the bitwise m8 == m16 check sees it
    25: ("const int nb0 = (rows0 + WR * 16 - 1) / (WR * 16)", "const int nb0 = rows0 / (WR * 16)"),                  # pair: the boundary block of a row count that is not a multiple of 16 is dropped
    26: ("gj == SG / KSPLIT / 2 - 1", "gj == SG / KSPLIT / 2"),                                                                # k512: the first chunk's fold one group late
    27: ("npass = KT ? (nch + 1) >> 1 : nch * 8 / SG", "npass = KT ? nch >> 1 : nch * 8 / SG"),                               # k512t: the half pass of an odd chunk count is dropped
    28: ("(NPAIR % NT == 0 || pp < NPAIR) && (!KT || p * SG + q < nch * 8)", "(NPAIR % NT == 0 || pp < NPAIR)"),              # k512t: the half pass reads the weights past the row end (out of bounds)
    29: ("t < T && (!KT || p * (SG * 32) + q * 8 < k)", "t < T"),                                                              # k512t: the half pass reads x past the row end (out of bounds)
    30: ("q6h_run<1, 4, 1, 16, true>(", "q6h_run<1, 4, 1, 16, false>("),                                                      # k512t r16 without the k tail
    31: ("q6h_run<2, 2, 1, 16, true>(", "q6h_run<2, 2, 1, 16, false>("),                                                      # k512t r32 without the k tail
    32: ("q6h_run_pair<1, 4, 1, 16>(lo0, hi0, sc0, d0, y0, rows0, lo1,", "q6h_run_pair<1, 4, 1, 16>(lo1, hi0, sc0, d0, y0, rows0, lo1,"),  # pair_k512: matrix 0 reads matrix 1's lo plane
    33: ("q6h_run_pair<1, 4, 1, 16>(lo0, hi0, sc0, d0, y0, rows0, lo1, hi1, sc1, d1,", "q6h_run_pair<1, 4, 1, 16>(lo0, hi0, sc0, d0, y0, rows0, lo1, hi1, sc1, d0,"),  # pair_k512: matrix 1 folds matrix 0's d
    34: ("if (KT && tail && gj == SG / KSPLIT / 2) break;", "if (KT && tail && gj == SG / KSPLIT / 2 - 1) break;"),                     # k512t: the half pass stops one group early (and skips the fold)
    35: ("(nch & 1) && p == npass - 1", "(nch & 2) && p == npass - 1"),                                                           # k512t: a half pass where there is none
}
m = int(mutant)
if m:
    was, now = MUT[m]
    assert reg.count(was) == 1, f"mutant {m}: text not found exactly once: {was!r}"
    reg = reg.replace(was, now)
    print(f"MUTANT {m}: {was!r} -> {now!r}")
open(f"{out}/q6h_region.inc", "w").write(reg)
PY
c++ -std=c++17 -O1 -pthread -fno-strict-aliasing -Wall -Wno-unknown-pragmas ${SAN:+-fsanitize=address,undefined -fno-omit-frame-pointer} -I"$out" "$here/q6k_hmma75_host_emu.cpp" -o "$out/emu"
if [ "${MUTANT:-0}" != 0 ]; then
  Q6EMU_FAILFAST=1 "$out/emu"
else
  "$out/emu"
fi
# MUTANT_COUNT=35
