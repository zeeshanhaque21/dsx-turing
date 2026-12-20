#!/bin/sh
# Builds and runs the host emulation of the IQ1_S decode tile (tile_iq1s + iq1s_fill + repack_expert) on the kernel source as it is in
# nvidia/src/kernels/expert_fast.cuh, against an independent double model and bit for bit against the previous tile (BASE); and (Wave 12A) the
# IQ1_S-only kernels moe_gu_fast_iq1s / moe_down_fast_iq1s (between the `iq1s2:begin` / `iq1s2:end` markers: block-wide, RT row tiles per block, the
# shared table fill, the partial sums through the dead table, the arrival counters) bit for bit against the merged moe_gu_fast_k / moe_down_fast_k
# they replace for an IQ1_S layer (extracted unchanged, their format dispatch folded to tile_iq1s).
# usage: nvidia/tools/iq1s_host_emu.sh [outdir]   (default: <repo>/logs/iq1s-host-emu, gitignored)
#   BASE=<git rev of the previous kernel, default 9cb6494>   FULL=1: every row tile of the big shapes (minutes)   SMALL=1: the small shapes only (the mutant runs; far shorter than the full run)
#   MUTANT=1..25: inject one bug into the extracted text, the run must FAIL (see the table below)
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
# the IQ1_S-only kernels (Wave 12A) and the merged kernels they replace, and ExpSlot
a2, b2 = src.index("// iq1s2:begin"), src.index("// iq1s2:end")
v2 = src[a2:b2]
slot = grab(open(f"{kdir}/moe.cuh").read(), "struct ExpSlot {", True)
oldk = grab(src, "template <bool DP>\n__device__ __forceinline__ void moe_gu_fast_k(") + grab(src, "template <bool DP>\n__device__ __forceinline__ void moe_down_fast_k(")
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
    14: ("repack", "else if (j <= WB) body[blk * WB + (j - 1)] = v;", "else if (j <= WB) body[blk * WB + ((j - 1) ^ 1)] = v;"),   # repack_move (Wave 10A: the IQ1_S path of repack_expert) swaps two body words
    15: ("repack", "if (j == 0) dd[blk] = v;", "if (j == 0) dd[blk] = (uint16_t)(v >> 8 | v << 8);"),                                  # repack_move writes d byte swapped
    # the IQ1_S-only kernels (v2): each must make the kernel-level comparison FAIL
    16: ("v2", "if (i < 2048) iq_tab[i] = v[u];", "if (i < 2040) iq_tab[i] = v[u];"),                                          # table fill short
    17: ("v2", "sh[((tw * (KS - 1) + kw - 1) * NM * 4 + j) * 32 + lane] = acc[j >> 2][j & 3];", "sh[((kw - 1) * NM * 4 + j) * 32 + lane] = acc[j >> 2][j & 3];"),  # the tiles of a block share partial slots
    18: ("v2", "const int r0 = ((int)blockIdx.x * ((int)blockDim.x / (32 * KS)) + w / KS) * 16;", "const int r0 = ((int)blockIdx.x * ((int)blockDim.x / (32 * KS)) + w % KS) * 16;"),  # a warp's row tile
    19: ("v2", "const uint8_t *mj[1] = {store + (j ? s.up : s.gate)};", "const uint8_t *mj[1] = {store + s.gate};"),                # the up pass reads the gate matrix
    20: ("v2", "last[threadIdx.x] = tj * 16 < dim && atomicAdd(cnt + tj, 1) == n - 1;", "last[threadIdx.x] = atomicAdd(cnt + tj, 1) == n - 1;"),  # counts a tile past the last row tile (out of cnt)
    21: ("v2", "if (threadIdx.x == 0) cnt[tj] = 0;", ""),                                                                         # the arrival counter is not reset
    22: ("v2", "if (jt >= 0 && r < inter) {", "if (jt >= 0) {"),                                                                  # gate / up store past the last row
    23: ("v2", "  __syncthreads();  // every warp is out of its x-block loop: the table is dead\n", ""),                           # partials written while a warp still reads the table
    24: ("v2", "for (int v = 0; v < KS - 1; v++)", "for (int v = KS - 1; v < KS - 1; v++)"),                                       # warp 0 does not add the other warp's partial
    25: ("v2", "if (r < dim) part[((size_t)u * 8 + t) * dim + r] = acc[0][i];  // inactive tokens: 0", "part[((size_t)u * 8 + t) * dim + r] = acc[0][i];"),  # part written past dim
}
m = int(mutant)
if m:
    reg, was, now = MUT[m]
    tgt = {"new": new, "repack": repack, "v2": v2}[reg]
    assert tgt.count(was) >= 1, f"mutant {m}: text not found: {was!r}"
    tgt = tgt.replace(was, now)
    if reg == "new":
        new = tgt
    elif reg == "v2":
        v2 = tgt
    else:
        repack = tgt
    print(f"MUTANT {m}: {reg}: {was!r} -> {now!r}")
for name, text in [("helpers", helpers), ("grid", gridinc), ("tile_new", new), ("tile_old", oldtile), ("repack", repack), ("v2", v2), ("slot", slot), ("oldk", oldk)]:
    open(f"{out}/{name}.inc", "w").write(text)
PY
grep -q tile_iq1s "$out/tile_new.inc"  # the markers still wrap the tile
c++ -std=c++17 -O2 -pthread -fno-strict-aliasing -Wall -Wno-unknown-pragmas -Wno-unused-function -I"$out" "$here/iq1s_host_emu.cpp" -o "$out/emu"
"$out/emu"
