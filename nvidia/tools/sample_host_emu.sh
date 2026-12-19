#!/bin/sh
# Builds and runs the host emulation of sample_f32_batch (sample_host_emu.cpp) on the kernel source as it is in nvidia/src/kernels/sample.cuh,
# against independent models of the CPU's argmax and `Sampler::dist` / `Sampler::sample`.
# usage: nvidia/tools/sample_host_emu.sh [outdir]   (default: <repo>/logs/sample-host-emu, gitignored)
#   MUTANT=1..21: inject one bug into a copy of the kernel text, the run must FAIL (see the table below)
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../../logs/sample-host-emu"}
mkdir -p "$out"
out=$(cd "$out" && pwd)  # absolute: the emulator #includes the kernel text from there
python3 -I - "$here/../src/kernels/sample.cuh" "$out/sample_mut.cuh" "${MUTANT:-0}" <<'PY'
import sys
src, dst, mutant = sys.argv[1], sys.argv[2], int(sys.argv[3])
text = open(src).read()
# (old, new, occurrences replaced: the number `old` must appear), one row per mutant
M = {
    1: ("if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }", "if (v > bv || (v == bv && i > bi)) { bv = v; bi = i; }", 1),  # a later equal logit wins inside a thread
    2: ("if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }", "if (!(v <= bv) || (v == bv && i < bi)) { bv = v; bi = i; }", 1),  # a NaN wins
    3: ("(ov == bv && oi < bi)", "(ov == bv && oi > bi)", 2),  # a later equal logit wins across lanes and warps
    4: ("(bi == 0x7fffffff || bv == -INFINITY) ? 0 : bi;", "(bi == 0x7fffffff || bv == -INFINITY) ? 1 : bi;", 1),  # an all-NaN row
    5: ("bad |= !isfinite(v);", "bad |= isnan(v);", 1),  # +-inf do not set the flag
    6: ("l >= th", "l > th", 2),  # the cutoff excludes a logit exactly at it
    7: ("__fmul_rn(30.f, d.temperature)", "__fmul_rn(20.f, d.temperature)", 1),  # the wrong cutoff
    8: ("const int seg = (n + SAMPLE_THREADS - 1) / SAMPLE_THREADS;", "const int seg = n / SAMPLE_THREADS;", 1),  # the tail of the row is nobody's
    9: ("if (lane >= o) p += q;", "if (lane > o) p += q;", 1),  # the warp scan drops a step
    10: ("if (lane == 31) base[wid] = p;", "if (lane == 30) base[wid] = p;", 1),  # the wrong warp total
    11: ("if (r < incl) atomicMin(&s_win, tid);", "if (r < incl) atomicMax(&s_win, tid);", 1),  # the last thread past r, not the first
    12: ("if (rr < 0.0) break;", ";", 1),  # the walk never stops: the slice's last candidate
    13: ("const float *lg = logits + (size_t)row * ld;", "const float *lg = logits + (size_t)row * n;", 1),  # the row stride is ignored
    14: ("|| !isfinite(inv_t) ", "", 1),  # 1 / T overflows into NaN weights
    15: ("if (mass > 0.0) {", "if (true) {", 1),  # the fallback thread may hold no candidate
    16: ("double rr = hit ? r - (incl - mass) : INFINITY;", "double rr = hit ? r : INFINITY;", 1),  # the walk forgets the mass of the threads before it
    17: ("for (int w = 0; w < 32; w++) { double t = base[w]; base[w] = acc; acc += t; }", "for (int w = 0; w < 32; w++) { double t = base[w]; acc += t; base[w] = acc; }", 1),  # warp bases include their own mass
    18: ("__fsub_rn(l, mx)", "__fsub_rn(mx, l)", 2),  # the weight of a token rises with its distance below the maximum
    19: ("out[2 * row + 1] = bad ? 1u : 0u;\n  }\n}", "out[2 * row + 1] = 0u;\n  }\n}", 1),  # a drawn row loses its non-finite flag
    20: ("if (!d.active ||", "if (d.active ||", 1),  # draws and argmax swapped
    21: ("(bi == 0x7fffffff || bv == -INFINITY) ? 0 : bi;", "(bi == 0x7fffffff) ? 0 : bi;", 1),  # a row whose largest logit is -inf takes its first -inf, not token 0
}
if mutant:
    old, new, n = M[mutant]
    assert text.count(old) == n, f"mutant {mutant}: {old!r} appears {text.count(old)} times, expected {n}"
    text = text.replace(old, new)
open(dst, "w").write(text)
PY
c++ -std=c++17 -O1 -pthread -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unknown-pragmas -Wno-deprecated-declarations -DSAMPLE_CUH="\"$out/sample_mut.cuh\"" "$here/sample_host_emu.cpp" -o "$out/emu"
# a mutant only has to be caught: stop at its first failing check
if [ "${MUTANT:-0}" != 0 ]; then export EMU_FAIL_FAST=1; fi
"$out/emu"
