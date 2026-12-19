#!/bin/sh
# Builds and runs the host emulation of the fused Q6 HMMA GEMM (q6k_hmma75_host_emu.cpp) on the kernel source as it is in turing_custom.cuh:
# q6k_gemm_hmma75_{m16,m32}_{r64,r32,r16} and q6k_gemm_hmma75_m8_{r32,r16} against an independent double model, and m8 / m16 / m32 bit for bit against each other.
# usage: nvidia/tools/q6k_hmma75_host_emu.sh [outdir]   (default: <repo>/logs/q6k-host-emu, gitignored)
#   FULL=1: the real row counts of the big matrices (slow)
#   MUTANT=1..13: inject one bug into the extracted kernel text; the run must FAIL (see the table below)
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
assert "q6k_gemm_hmma75_m8_r16" in reg and "q6k_gemm_hmma75_m32_r16" in reg, "the markers no longer wrap the kernels"
# MUTANT table (text, replacement); every one must make the emulation FAIL
MUT = {
    1: ("((p * SG) >> 3)", "(p >> 1)"),                                              # the chunk's d: wrong chunk for an SG = 8 pass
    2: ("if (SG == 8 || (p & 1)) {", "if (p & 1) {"),                                 # the d fold only on odd passes: an SG = 8 chunk is one pass
    3: ("const bool need_d = SG == 4 || q == 0;", "const bool need_d = SG == 4 || q == 1;"),  # d fetched into the wrong record: the fold reads 0
    4: ("npass = nch * (8 / SG)", "npass = nch * 2"),                                 # twice the passes at SG = 8
    5: ("(size_t)p * (SG * 32)", "(size_t)p * 128"),                                  # activations of the SG = 4 pass width
    6: ("gi = (size_t)p * SG + q", "gi = (size_t)p * 4 + q"),                          # weight group of the SG = 4 pass width
    7: ("const int gi = gj * KSPLIT + ks;", "const int gi = ks * (SG / KSPLIT) + gj;"),  # other warp owns other groups, other fp32 order (r32 and m8): only the bitwise m8 == m16 check sees it
    8: ("(hw << 2) & 0x30303030u", "(hw << 3) & 0x30303030u"),                        # hi 2-bit code field of the second 4 weights
    9: ("acc[tt][2] += d1 * part[tt][2];", "acc[tt][2] += d0 * part[tt][2];"),         # the lower half rows fold the other row's d
    10: ("if (ks > 0) {", "if (ks > 1) {"),                                          # a K-split partial is lost
    11: ("pre[j] = t < T ?", "pre[j] = t + 1 < T ?"),                                  # the last token's activations are not loaded
    12: ("hi + row * (k >> 2) + gi * 8", "hi + row * (k >> 2) + gi * 4"),              # hi plane offset
    13: ("lo + row * (k >> 1) + gi * 16", "lo + row * (k >> 1) + gi * 8"),             # lo plane offset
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
# MUTANT_COUNT=13
