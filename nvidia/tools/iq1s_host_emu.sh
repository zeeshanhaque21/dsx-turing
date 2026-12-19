#!/bin/sh
# Builds and runs the host emulation of the IQ1_S decode tile (tile_iq1s + iq1s_fill + repack_expert) on the kernel source as it is in
# nvidia/src/kernels/expert_fast.cuh, against an independent double model and bit for bit against the previous tile (BASE).
# usage: nvidia/tools/iq1s_host_emu.sh [outdir]   (default: <repo>/logs/iq1s-host-emu, gitignored)
#   BASE=<git rev of the previous kernel, default 9cb6494>   FULL=1: every row tile of the big shapes (minutes)
#   MUTANT=1..15: inject one bug into the extracted text, the run must FAIL (see the table below)
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/../../logs/iq1s-host-emu"}
mkdir -p "$out"
python3 - "$here/../src/kernels" "$out" "${BASE:-9cb6494}" "${MUTANT:-0}" <<'PY'
import subprocess, sys
kdir, out, base, mutant = sys.argv[1:5]
src = open(f"{kdir}/expert_fast.cuh").read()
grid = open(f"{kdir}/iq2grid.cuh").read()
old = subprocess.check_output(["git", "-C", kdir, "show", f"{base}:nvidia/src/kernels/expert_fast.cuh"], text=True)

def grab(text, anchor, semi=False):
    assert text.count(anchor) == 1, f"anchor not unique/found: {anchor!r}"
    a = text.index(anchor)
    i = text.index("{", a)
    depth = 0
    while True:
        c = text[i]
        depth += c == "{"
        depth -= c == "}"
        i += 1
        if depth == 0:
            break
    if semi and text[i] == ";":
        i += 1
    return text[a:i] + "\n"

def array(text, anchor):
    assert text.count(anchor) == 1, anchor
    a = text.index(anchor)
    return text[a:text.index("};", a) + 2] + "\n"

# the tile and its table fill, between the markers
a, b = src.index("// iq1s:begin"), src.index("// iq1s:end")
new = src[a:b]
# the previous tile (no fill, grid through L1)
oldtile = grab(old, "template <int NM, bool DP>\n__device__ __forceinline__ void tile_iq1s(")
helpers = "".join([
    grab(src, "struct XQ {", True),
    grab(src, "__device__ __forceinline__ int comp4("),
    grab(src, "struct Lane {", True),
    grab(src, "__device__ __forceinline__ void load_x("),
    grab(src, "template <bool DP>\n__device__ __forceinline__ void mma32t("),
    grab(src, "template <int NM>\n__device__ __forceinline__ bool ks_sum("),
])
gridinc = array(grid, "__device__ const unsigned iq1s_grid4[2048] = {") + array(grid, "__device__ const unsigned long long iq1s_grid[2048] = {") \
    + grab(grid, "__device__ __forceinline__ float iq1s_value(")
r0 = src.index("// ---------------------------------------------------------------- upload-time repacking")
r1 = src.index("// weight (r, c) of a repacked matrix")
repack = src[r0:r1]
assert "repack_expert" in repack and "ty == 19" in repack

# MUTANT table: (region, text, replacement); every one must make the emulation FAIL
MUT = {
    1: ("new", "(3 - 4 * (L.q & 1))", "(3 - 4 * (1 - (L.q & 1)))"),        # nibble halves swapped
    2: ("new", "& 0x3fcu", "& 0x3f8u"),                                    # qs byte offset mask
    3: ("new", "& 0x1c00u", "& 0x1800u"),                                  # qh high bits mask
    4: ("new", "? 0x77777777u : 0x79797979u, Cb", "? 0x79797979u : 0x77777777u, Cb"),  # delta sign constants swapped (row a)
    5: ("new", "const int rh0 = 10 - 3 * l0", "const int rh0 = 9 - 3 * l0"),
    6: ("new", "(wa & (0x8000u << hs))", "(wa & (0x4000u << hs))"),       # sign bit position
    7: ("new", "(wa >> (12 + hs)) & 7", "(wa >> (13 + hs)) & 7"),          # scale field position
    8: ("new", "const int hs = 16 * (ib & 1);", "const int hs = 8 * (ib & 1);"),
    9: ("new", "if (i < 2048) iq_tab[i] = v[u];", "if (i < 2040) iq_tab[i] = v[u];"),                  # table fill short
    10: ("new", "& 0x78787878u", "& 0x08080808u"),                              # (0x38.. / 0x18.. are equivalent: the nibbles are 0, 1, 2)
    11: ("new", "l1 = 2 + (L.q >> 1)", "l1 = 1 + (L.q >> 1)"),
    12: ("new", "    iq1s_fill();\n    __syncthreads();", "    iq1s_fill();"),   # no barrier between the fill and the first lookup
    13: ("new", "const unsigned wa = (unsigned)comp4(A2, ib >> 1), wb = (unsigned)comp4(B2, ib >> 1);", "const unsigned wa = (unsigned)comp4(A2, ib >> 1), wb = (unsigned)comp4(B2, (ib >> 1) ^ 1);"),
    14: ("repack", "dst[bid * body + j] = s[2 + j];", "dst[bid * body + j] = s[3 + j];"),
    15: ("repack", "dst[rows * nb * (body + tail) + bid * 2 + 1] = s[1];", "dst[rows * nb * (body + tail) + bid * 2 + 1] = s[0];"),
}
m = int(mutant)
if m:
    reg, was, now = MUT[m]
    tgt = {"new": new, "repack": repack}[reg]
    assert tgt.count(was) >= 1, f"mutant {m}: text not found: {was!r}"
    tgt = tgt.replace(was, now)
    if reg == "new":
        new = tgt
    else:
        repack = tgt
    print(f"MUTANT {m}: {reg}: {was!r} -> {now!r}")
for name, text in [("helpers", helpers), ("grid", gridinc), ("tile_new", new), ("tile_old", oldtile), ("repack", repack)]:
    open(f"{out}/{name}.inc", "w").write(text)
PY
grep -q tile_iq1s "$out/tile_new.inc"  # the markers still wrap the tile
c++ -std=c++17 -O2 -pthread -fno-strict-aliasing -Wall -Wno-unknown-pragmas -Wno-unused-function -I"$out" "$here/iq1s_host_emu.cpp" -o "$out/emu"
"$out/emu"
