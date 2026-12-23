//! CPU expert matvec: int8 activations (256-blocks) x GGUF weight rows, AVX2 with AVX-VNNI, AVX-512 VNNI or neither
//! (`isa`, picked once at run time).
//! Rows are read once and used for up to 8 token vectors (verify batches).
//!
//! Per-format activation layouts (built once per token, so weights need no shuffles):
//!   Q2_0  : per 128 (two blocks) byte 32k + 16j + m = q[64j + 4m + k], so bit-plane k of the
//!           two blocks' qs (loaded as one ymm) lines up with plane k of the activations
//!   PTQ1_0: per 128-block 160 bytes, plane n (32 bytes) = q at the weights of trit n of block bytes 0..32
//!           (bytes 26..32 and the 5th trit of qh are zero slots)
//!   Q3_K, Q8_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S: natural order
//! The offset formats (code - 1, trit - 1, Q3_K's -4) get the subtrahend from per-dword sums (`q2n`, `t1n`,
//! stored negated so they seed the accumulator) or per-16 sums (`s16`).

use crate::formats::dequant_row;
use crate::gguf::GType;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const QK: usize = 256;
/// tokens per kernel pass (larger batches are split)
pub const MAX_T: usize = 8;

const fn q2_idx() -> [u8; 128] {
    let mut t = [0u8; 128];
    let mut k = 0;
    while k < 4 {
        let mut j = 0;
        while j < 2 {
            let mut m = 0;
            while m < 16 {
                t[32 * k + 16 * j + m] = (64 * j + 4 * m + k) as u8;
                m += 1;
            }
            j += 1;
        }
        k += 1;
    }
    t
}
const fn t1_idx() -> [u8; 160] {
    let mut t = [255u8; 160];
    let mut n = 0;
    while n < 5 {
        let mut j = 0;
        while j < 32 {
            t[32 * n + j] = if j < 16 {
                (16 * n + j) as u8
            } else if j < 24 {
                (80 + 8 * n + j - 16) as u8
            } else if j < 26 && n < 4 {
                (120 + 2 * n + j - 24) as u8
            } else {
                255
            };
            j += 1;
        }
        n += 1;
    }
    t
}
static Q2_IDX: [u8; 128] = q2_idx();
static T1_IDX: [u8; 160] = t1_idx();
/// 1 KB L1d-resident sign byte masks for `KSIGNS_IQ2XS` (128 entries x 8 bytes: 0xFF = -1, 0x01 = +1).
/// Replaces the 6-instruction vector sign expansion in `rows_iq2_xs` and the 256 KB L2-thrashing table in `rows_iq2_xxs`.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernels use it
fn ksigns_mask() -> &'static [u64; 128] {
    static T: std::sync::OnceLock<[u64; 128]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        std::array::from_fn(|si| {
            let sb = crate::iqgrid::KSIGNS_IQ2XS[si];
            let b: [u8; 8] = std::array::from_fn(|j| if (sb >> j) & 1 != 0 { 0xFFu8 } else { 0x01u8 });
            u64::from_le_bytes(b)
        })
    })
}

/// 2 KB L1d-resident sign byte masks for arbitrary 8-bit sign bytes (`IQ2_S`): 0xFF = -1, 0x01 = +1.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernels use it
fn sign_mask_256() -> &'static [u64; 256] {
    static T: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        std::array::from_fn(|sb| {
            let b: [u8; 8] = std::array::from_fn(|j| if (sb >> j) & 1 != 0 { 0xFFu8 } else { 0x01u8 });
            u64::from_le_bytes(b)
        })
    })
}

/// `iq2xxs_prep`'s output for up to 32 blocks: sign dwords and scale dwords, 8 per block.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Iq2Scratch {
    s: [u32; 256],
    l: [u32; 256],
}

/// `iq1s_prep`'s output for one 256-weight IQ1_S block (128 bytes, so `rows_iq1_s_asm` addresses it with one register):
/// everything the 8 sub-blocks of 32 weights need that is not a table lookup.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Iq1Blk {
    /// codebook row of group `4 * ib + l` (ib = sub-block, l = group of 8 weights): `qs` byte | 3 bits of `qh[ib]` << 8
    ix: [u16; 32],
    /// `2 * s + 1` (s = the sub-block's 3-bit scale) in both 16-bit halves of dword `ib`: the `madd` factor
    ls: [u32; 8],
    /// `+-(2 * s + 1)` for the two 16-weight halves of each sub-block (words `2 * ib` and `2 * ib + 1`), the sign being
    /// the sub-block's delta sign: `madd`ed with the per-16 activation sums it gives the shift term of the sub-block
    cd: [i16; 16],
}
#[cfg(target_arch = "x86_64")]
const _: () = assert!(std::mem::size_of::<Iq1Blk>() == 128);

/// Bytes of one IQ1_S "R2" block (256 weights): IQ1_S repacked losslessly to 2 bits per weight with no codebook, 74 against
/// IQ1_S's 50 (`rows_iq1_s_r2` reads it; `repack_iq1s_r2` writes it). Every IQ1_S weight is `d (2 s + 1) (g + delta)` with
/// the grid value g in {-1, 0, 1} and delta = +-1/8, so the codebook only ever supplied 3 distinct values per weight.
///   0..2    d, fp16, as in IQ1_S
///   2..10   meta[ib], one byte per sub-block of 32 weights: bit 7 the sign of its shift (set: -1/8), bits 4..6 its scale s,
///           bits 0..3 zero. The byte is its own offset into the 256-byte `IQ1S_R2_LUT` rows.
///   10..74  qs, two halves of 32 bytes: byte m of half h holds in bits 2k..2k+1 (k = 0..3) the code of weight
///           128 h + 32 k + m, that is of sub-block 4 h + k: 0, 1, 2 for g = -1, 0, 1 (3 is never written)
/// The activations stay in natural order: sub-block ib = 4 h + k is bit-plane k of half h, `(qs >> 2k) & 3` in one ymm.
///
/// Byte budget of the 74 (audited for Wave 9A; the kernel streams it at ~48 of 55 GB/s of DDR4 and reads a row once per up to `MAX_T` = 8 tokens
/// (`dot_rows_impl` runs `rows_iq1_s_r2::<T>` on each chunk of the tokens that picked the expert), so the weight bytes are the cost, not the token count):
///   d 2 B (needed) + meta 8 B (4 bits of information each, 32 bits in all: 4 B are the zero low nibbles) + qs 64 B (2 bits a weight for 3 codes: 1.585
///   bits of information, the 4th code and 13 B of the 64 carry nothing). The most a lossless repack can drop without a codebook is the 4 B of meta
///   (nibble-packed pairs): 70 B, -5.4 percent of the DRAM bytes, i.e. at most ~0.5 ms of the ~9 ms CPU wait of a divergent B = 8 step (1 percent of the
///   52.6 ms step). Not done: each plane's `lut[k & 1].add(meta)` offset is a loaded byte today (movzx, 1 uop); from nibbles it is a shift + and + shift
///   (3 uops x 8 planes, ~24 more of ~90 uops a block at T = 1: an estimate from the instruction count, not a measurement), which would cut a
///   core's streaming rate by about a quarter and so lose the byte win wherever too few worker cores stream to saturate DRAM. Measure the per-core GB/s
///   of `rows_iq1_s_r2::<1>` against the thread count in `cpubench` before any format change. 68 B would need `d` or a scale to shrink (not lossless); the
///   codebook-free minimum is ~57 B (1.585 bits a weight) with a decode no `vpshufb` does.
pub const IQ1S_R2_BLOCK: usize = 74;

/// Bytes of one row of `cols` weights in the R2 format.
pub fn iq1s_r2_row_bytes(cols: usize) -> usize {
    cols / QK * IQ1S_R2_BLOCK
}

/// The bias that makes a sub-block's weight bytes unsigned: `rows_iq1_s_r2` multiplies `u = 15 + (2 s + 1) g` (0 to 30)
/// with the int8 activations by `vpmaddubsw`, and `QActRaw::r2_corr` supplies the exact `-15 * sum(x)` per lane.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernel uses it
const IQ1S_R2_BIAS: i32 = 15;

/// The largest meta byte (255) plus the 16 bytes of a row load: the length of an `IQ1S_R2_LUT` table.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernel uses it
const IQ1S_R2_LUT_LEN: usize = 255 + 16;

/// `vpshufb` tables of `rows_iq1_s_r2`, 16 rows (neg << 3 | s) of 16 bytes, so a meta byte indexes its row directly. Table 0
/// is for the bit-planes 0 and 2 (the code `(qs >> 2k) & 3` is the byte index), table 1 for planes 1 and 3 (the code
/// `qs & 0xC` is 4 x the index, as the plane is not shifted down): `IQ1S_R2_BIAS + (2 s + 1) g` at the slot of code g + 1.
/// 15 bytes longer than the 16 rows, so that the 16-byte row load at any meta byte (`dot_rows_sel_r2` is a safe function and
/// takes any bytes; `repack_iq1s_r2` only writes multiples of 16) stays inside the table.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernel uses it
static IQ1S_R2_LUT: [[u8; IQ1S_R2_LUT_LEN]; 2] = {
    let mut t = [[IQ1S_R2_BIAS as u8; IQ1S_R2_LUT_LEN]; 2];
    let mut n = 0;
    while n < 16 {
        let ls = (2 * (n % 8) + 1) as u8;
        let bias = IQ1S_R2_BIAS as u8;
        t[0][16 * n] = bias - ls;
        t[0][16 * n + 2] = bias + ls;
        t[1][16 * n] = bias - ls;
        t[1][16 * n + 8] = bias + ls;
        n += 1;
    }
    t
};

/// Repack IQ1_S blocks (`src`, whole 50-byte blocks) into R2 blocks (`dst`, the same number of `IQ1S_R2_BLOCK`-byte ones). Exact:
/// the grid values, scales and shift signs of every sub-block come through unchanged (test `iq1s_r2_repack_is_lossless`).
pub fn repack_iq1s_r2(src: &[u8], dst: &mut [u8]) {
    // SAFETY: `MaybeUninit<u8>` has the layout of `u8`, and an initialised byte is a valid `MaybeUninit<u8>`
    repack_iq1s_r2_uninit(src, unsafe { &mut *(dst as *mut [u8] as *mut [std::mem::MaybeUninit<u8>]) })
}

/// `repack_iq1s_r2` into memory that holds nothing yet (the shadow's buffer): every byte of `dst` is written, none is read.
pub fn repack_iq1s_r2_uninit(src: &[u8], dst: &mut [std::mem::MaybeUninit<u8>]) {
    assert!(src.len() % 50 == 0 && dst.len() == src.len() / 50 * IQ1S_R2_BLOCK);
    fn put(d: &mut [std::mem::MaybeUninit<u8>], at: usize, bytes: &[u8]) {
        for (o, &b) in d[at..at + bytes.len()].iter_mut().zip(bytes) {
            o.write(b);
        }
    }
    let grid = &crate::iqgrid::IQ1S_GRID;
    for (s, d) in src.chunks_exact(50).zip(dst.chunks_exact_mut(IQ1S_R2_BLOCK)) {
        put(d, 0, &s[..2]);
        let qh: [usize; 8] = std::array::from_fn(|ib| u16::from_le_bytes([s[34 + 2 * ib], s[35 + 2 * ib]]) as usize);
        for (ib, &q) in qh.iter().enumerate() {
            put(d, 2 + ib, &[((q >> 8) & 0x80 | ((q >> 12) & 7) << 4) as u8]);
        }
        for h in 0..2 {
            for l in 0..4 {
                // the four sub-blocks' group l (8 weights each, one byte per weight in {0xFF, 0, 1}) side by side as codes
                // 0, 1, 2: (g & 0x7F) + 1 is 0x80 for g = -1 (its low bits are the code 0), 1 and 2 otherwise
                let mut v = 0u64;
                for k in 0..4 {
                    let ib = 4 * h + k;
                    let g = grid[s[2 + 4 * ib + l] as usize | ((qh[ib] >> (3 * l)) & 7) << 8];
                    v |= (((g & 0x7f7f_7f7f_7f7f_7f7f) + 0x0101_0101_0101_0101) & 0x0303_0303_0303_0303) << (2 * k);
                }
                put(d, 10 + 32 * h + 8 * l, &v.to_le_bytes());
            }
        }
    }
}

/// IQ2_XXS kernel choice: 0 = auto (`rows_iq2_xxs_asm` on Haswell/Broadwell-class Intel CPUs for 1 to 4 tokens,
/// `rows_iq2_xxs_v2` for the token counts it is measurably faster at, the default kernel otherwise), 1 = always the default,
/// 2 = always `rows_iq2_xxs_v2`, 3 = `rows_iq2_xxs_asm` for 1 to 4 tokens (the default kernel beyond).
/// DSX_CPU_IQ2XXS=auto|old|v2|asm sets it at start.
#[cfg(target_arch = "x86_64")]
fn iq2xxs_mode() -> &'static std::sync::atomic::AtomicU8 {
    static MODE: std::sync::OnceLock<std::sync::atomic::AtomicU8> = std::sync::OnceLock::new();
    MODE.get_or_init(|| {
        std::sync::atomic::AtomicU8::new(match std::env::var("DSX_CPU_IQ2XXS").as_deref() {
            Ok("old") | Ok("v1") => 1,
            Ok("v2") => 2,
            Ok("asm") => 3,
            _ => 0,
        })
    })
}

/// Auto mode runs `rows_iq2_xxs_v2` for exactly the token counts in this mask (bit t): only 6. Interleaved A/B on a
/// Xeon E5-2698 v4 (`cpubench ab`, best of 10, 8 and 16 threads, 6-expert calls streamed from RAM): the default kernel's
/// T=6 instantiation runs at 2.5 / 4.5 GB/s, slower than its own T=8 (4.3 / 6.6), against 4.5 / 8.3 for v2 (1.8x); at
/// every other T from 1 to 8 the two are within 10% of each other (v2 slightly behind at T=2, 5 and 8).
#[cfg(target_arch = "x86_64")]
const IQ2XXS_V2_TOKENS: u16 = 1 << 6;

/// Auto mode runs `rows_iq2_xxs_asm` for the token counts in this mask: 1 to 4 (it holds the token sums in 4 ymm registers).
/// Measured on a Xeon E5-2698 v4 (numbers in the doc of `rows_iq2_xxs_asm`).
#[cfg(target_arch = "x86_64")]
const IQ2XXS_ASM_TOKENS: u16 = 0b1_1110;

/// True on Intel Haswell and Broadwell cores (client and server): `vpmaddubsw` and `vpmaddwd` on port 0 only, one 256-bit
/// shuffle port, the machine `rows_iq2_xxs_asm` was written and timed on. Other AVX2 CPUs keep the intrinsics kernels
/// (`DSX_CPU_IQ2XXS=asm` forces the asm kernel anywhere with AVX2 and FMA).
#[cfg(target_arch = "x86_64")]
fn haswell_broadwell() -> bool {
    static YES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *YES.get_or_init(|| {
        let r = std::arch::x86_64::__cpuid(0);
        if !(r.ebx == 0x756e_6547 && r.edx == 0x4965_6e69 && r.ecx == 0x6c65_746e) {
            return false; // not GenuineIntel
        }
        let eax = std::arch::x86_64::__cpuid(1).eax;
        let family = (eax >> 8) & 0xf;
        let model = ((eax >> 4) & 0xf) | (((eax >> 16) & 0xf) << 4);
        // Haswell 0x3C 0x3F 0x45 0x46, Broadwell 0x3D 0x47 0x4F 0x56
        family == 6 && matches!(model, 0x3C | 0x3F | 0x45 | 0x46 | 0x3D | 0x47 | 0x4F | 0x56)
    })
}

#[cfg(target_arch = "x86_64")]
fn iq2xxs_v2(t: usize) -> bool {
    match iq2xxs_mode().load(std::sync::atomic::Ordering::Relaxed) {
        1 | 3 => false,
        2 => true,
        _ => IQ2XXS_V2_TOKENS >> t & 1 == 1,
    }
}

#[cfg(target_arch = "x86_64")]
fn iq2xxs_asm(isa: Isa, t: usize) -> bool {
    match iq2xxs_mode().load(std::sync::atomic::Ordering::Relaxed) {
        3 => t <= 4,
        0 => isa == Isa::Avx2 && IQ2XXS_ASM_TOKENS >> t & 1 == 1 && haswell_broadwell(),
        _ => false,
    }
}

/// The IQ2_XXS kernels, for `set_iq2xxs_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Iq2xxsKernel {
    /// the measured best per token count (the default)
    Auto,
    /// `rows_iq2_xxs`
    Old,
    /// `rows_iq2_xxs_v2` for every token count
    V2,
    /// `rows_iq2_xxs_asm` for 1 to 4 tokens, `rows_iq2_xxs` beyond
    Asm,
}

/// Force an IQ2_XXS kernel (or `Auto`) for the calls that follow, for A/B runs inside one process. Not for use while
/// another thread is inside `dot_rows`: it would just switch kernels mid-run.
pub fn set_iq2xxs_mode(k: Iq2xxsKernel) {
    #[cfg(target_arch = "x86_64")]
    iq2xxs_mode().store(
        match k {
            Iq2xxsKernel::Auto => 0,
            Iq2xxsKernel::Old => 1,
            Iq2xxsKernel::V2 => 2,
            Iq2xxsKernel::Asm => 3,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    #[cfg(not(target_arch = "x86_64"))]
    let _ = k;
}

/// Force the default IQ2_XXS kernel (`Some(false)`), `rows_iq2_xxs_v2` for every token count (`Some(true)`) or the
/// auto choice (`None`) for the calls that follow, for A/B runs inside one process (`cpubench ab`). Not for use while
/// another thread is inside `dot_rows`: it would just switch kernels mid-run.
pub fn set_iq2xxs_kernel(v2: Option<bool>) {
    set_iq2xxs_mode(match v2 {
        None => Iq2xxsKernel::Auto,
        Some(false) => Iq2xxsKernel::Old,
        Some(true) => Iq2xxsKernel::V2,
    });
}

/// IQ1_S kernel choice: 0 = auto (`rows_iq1_s_asm` on Haswell/Broadwell-class Intel CPUs for 1 to 4 tokens,
/// `rows_iq1_s_v2` otherwise), 1 = always the reference kernel `rows_iq1_s`, 2 = always `rows_iq1_s_v2`,
/// 3 = `rows_iq1_s_asm` for 1 to 4 tokens (`rows_iq1_s_v2` beyond), 4 = `rows_iq1_s_t1` for one token (as 3 beyond).
/// `DSX_IQ1S_REF=1` pins the reference kernel (A/B speed and parity runs); `DSX_CPU_IQ1S=auto|ref|v2|asm|t1` picks any of them.
#[cfg(target_arch = "x86_64")]
fn iq1s_mode() -> &'static std::sync::atomic::AtomicU8 {
    static MODE: std::sync::OnceLock<std::sync::atomic::AtomicU8> = std::sync::OnceLock::new();
    MODE.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok();
        std::sync::atomic::AtomicU8::new(iq1s_mode_from_env(var("DSX_IQ1S_REF").as_deref(), var("DSX_CPU_IQ1S").as_deref()))
    })
}

/// The `iq1s_mode` value for the values of `DSX_IQ1S_REF` (anything but unset, empty or 0 pins the reference kernel and wins
/// over the rest) and `DSX_CPU_IQ1S`.
#[cfg(target_arch = "x86_64")]
fn iq1s_mode_from_env(pin: Option<&str>, kernel: Option<&str>) -> u8 {
    if pin.is_some_and(|v| !matches!(v, "" | "0")) {
        return 1;
    }
    match kernel {
        Some("ref") | Some("old") => 1,
        Some("v2") => 2,
        Some("asm") => 3,
        Some("t1") => 4,
        _ => 0,
    }
}

/// The IQ1_S kernel a call runs.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Iq1sPick {
    Reference,
    V2,
    Asm,
    /// `rows_iq1_s_t1`: one token only, never picked for another token count
    T1,
}

/// The IQ1_S kernel for `t` tokens under `mode` (see `iq1s_mode`). The asm kernel holds its token sums in 4 ymm registers,
/// so it is for 1 to 4 tokens; in auto mode only on the cores it was written for (`haswell_broadwell`). The one-token
/// kernel is opt-in (mode 4) until `cpubench ab iq1s` has timed it against the asm kernel on the target core.
#[cfg(target_arch = "x86_64")]
fn iq1s_pick(mode: u8, isa: Isa, t: usize) -> Iq1sPick {
    match mode {
        1 => Iq1sPick::Reference,
        4 if t == 1 => Iq1sPick::T1,
        3 | 4 if t <= 4 => Iq1sPick::Asm,
        0 if t <= 4 && isa == Isa::Avx2 && haswell_broadwell() => Iq1sPick::Asm,
        _ => Iq1sPick::V2,
    }
}

/// True when no IQ1_S kernel is pinned (`DSX_IQ1S_REF`, `DSX_CPU_IQ1S`, `set_iq1s_mode`): the 2-bit shadow is only for the
/// default dispatch, so that a parity or A/B run that pins a kernel reads the weights it pinned the kernel for.
pub fn iq1s_kernel_is_auto() -> bool {
    #[cfg(target_arch = "x86_64")]
    return iq1s_mode().load(std::sync::atomic::Ordering::Relaxed) == 0;
    #[cfg(not(target_arch = "x86_64"))]
    true
}

/// True where `dot_rows_sel_r2` can run: x86_64 with the AVX2 kernels (not `DSX_CPU_ISA=scalar`).
pub fn iq1s_r2_supported() -> bool {
    cfg!(target_arch = "x86_64") && isa() != Isa::Scalar
}

/// True on the cores `rows_iq1_s_r2` was written for (plain AVX2 on a Haswell/Broadwell-class Intel part, where the codebook
/// kernels are issue-bound), the default of `DSX_IQ1S_REPACK=auto`.
pub fn iq1s_r2_auto() -> bool {
    #[cfg(target_arch = "x86_64")]
    return isa() == Isa::Avx2 && haswell_broadwell();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The IQ1_S kernels, for `set_iq1s_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Iq1sKernel {
    /// `rows_iq1_s_asm` for 1 to 4 tokens on Haswell/Broadwell, `rows_iq1_s_v2` otherwise (the default; not yet timed,
    /// `cpubench ab iq1s` is the A/B against `Reference`)
    Auto,
    /// `rows_iq1_s`, the reference kernel (`DSX_IQ1S_REF=1`)
    Reference,
    /// `rows_iq1_s_v2` for every token count
    V2,
    /// `rows_iq1_s_asm` for 1 to 4 tokens, `rows_iq1_s_v2` beyond
    Asm,
    /// `rows_iq1_s_t1` for one token (`DSX_CPU_IQ1S=t1`), else as `Asm`
    T1,
}

/// Force an IQ1_S kernel (or `Auto`) for the calls that follow, for A/B runs inside one process. Not for use while
/// another thread is inside `dot_rows`: it would just switch kernels mid-run.
pub fn set_iq1s_mode(k: Iq1sKernel) {
    #[cfg(target_arch = "x86_64")]
    iq1s_mode().store(
        match k {
            Iq1sKernel::Auto => 0,
            Iq1sKernel::Reference => 1,
            Iq1sKernel::V2 => 2,
            Iq1sKernel::Asm => 3,
            Iq1sKernel::T1 => 4,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    #[cfg(not(target_arch = "x86_64"))]
    let _ = k;
}

/// Wave 18A / 19A A/B of `rows_iq1_s_r2`: 0 follows `DSX_WAVE18A` (`r2t`) / `DSX_WAVE19A` (`r2t24`), else the forced
/// kernel (`set_r2_variant`).
#[cfg(target_arch = "x86_64")]
static R2_SCREEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Force the `rows_iq1_s_r2` kernel for the calls that follow: 1 = the pre-Wave-18A one-row kernel, 2 = the row-pair
/// kernel for every T (the Wave 18A default at T = 5..8 and Wave 19A `r2t24` at T = 2..4), 0 = follow the flags. For A/B
/// runs inside one process (`cpubench r2t`). Not for use while another thread is inside `dot_rows`.
pub fn set_r2_variant(v: u8) {
    #[cfg(target_arch = "x86_64")]
    R2_SCREEN.store(v, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = v;
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn r2_pair_for(t: usize) -> bool {
    let s = R2_SCREEN.load(std::sync::atomic::Ordering::Relaxed);
    if s == 1 {
        false
    } else if s == 2 {
        true
    } else if t >= 5 {
        super::wave18a().r2t
    } else if t >= 2 {
        super::wave19a().r2t24
    } else {
        false
    }
}

/// True on x86_64 CPUs with fast hardware BMI2 `pdep` (Intel Haswell/Broadwell+ and AMD Zen 3+).
#[cfg(target_arch = "x86_64")]
fn fast_bmi2() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| {
        if !is_x86_feature_detected!("bmi2") {
            return false;
        }
        // Check CPUID vendor: Intel always has 3-cycle 1/clk hardware pdep on BMI2 CPUs.
        let r = std::arch::x86_64::__cpuid(0);
        let is_intel = r.ebx == 0x756e_6547 && r.edx == 0x4965_6e69 && r.ecx == 0x6c65_746e; // "GenuineIntel"
        if is_intel {
            return true;
        }
        // AMD Zen 3+ (family >= 0x19) also has fast hardware pdep.
        let r1 = std::arch::x86_64::__cpuid(1);
        let base_fam = (r1.eax >> 8) & 0xf;
        let ext_fam = (r1.eax >> 20) & 0xff;
        let fam = if base_fam == 0xf { base_fam + ext_fam } else { base_fam };
        fam >= 0x19
    })
}

const L_Q2: u8 = 1;
const L_T1: u8 = 2;
/// the per-lane `-15 * sum(x)` of `rows_iq1_s_r2`; set only by `QAct::reset_r2`, never by a weight type
const L_R2: u8 = 4;

fn grow<V: Default + Clone>(v: &mut Vec<V>, len: usize) {
    if v.len() < len {
        v.resize(len, V::default())
    }
}

fn layout_bit(t: GType) -> u8 {
    match t {
        GType::Q2_0 => L_Q2,
        GType::Ptq1_0 => L_T1,
        GType::Q2K | GType::Iq3Xxs | GType::Q3K | GType::Q8_0 | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq2S | GType::Iq1S => 0,
        _ => panic!("{t:?}: no CPU kernel"),
    }
}

/// T quantized activation vectors of n (multiple of 256). Buffers are reused across `reset`s.
#[derive(Default)]
pub struct QAct {
    pub t: usize,
    pub n: usize,
    layouts: u8,
    d: Vec<f32>,   // [t][n/256]
    q: Vec<i8>,    // [t][n]
    s16: Vec<i16>, // [t][n/16]
    q2: Vec<i8>,   // [t][n]
    q2n: Vec<i32>, // [t][n/128][8]
    t1: Vec<i8>,   // [t][n/128*160]
    t1n: Vec<i32>, // [t][n/128][8]
    r2c: Vec<i32>, // [t][n/256][8]
}

/// Raw view of a QAct's buffers so several threads can quantize disjoint blocks.
#[derive(Clone, Copy)]
pub struct QActRaw {
    n: usize,
    layouts: u8,
    d: *mut f32,
    q: *mut i8,
    s16: *mut i16,
    q2: *mut i8,
    q2n: *mut i32,
    t1: *mut i8,
    t1n: *mut i32,
    r2c: *mut i32,
}
unsafe impl Send for QActRaw {}
unsafe impl Sync for QActRaw {}

impl QAct {
    pub fn new(x: &[f32], t: usize, n: usize, tys: &[GType]) -> QAct {
        let mut a = QAct::default();
        a.reset(t, n, tys);
        a.quantize(x);
        a
    }

    /// Size for t vectors of n with the layouts the weight types `tys` need.
    pub fn reset(&mut self, t: usize, n: usize, tys: &[GType]) {
        self.reset_r2(t, n, tys, false)
    }

    /// `reset`, and with `r2` (and an IQ1_S type in `tys`) also the per-lane sums `dot_rows_sel_r2` needs (`has_r2`).
    pub fn reset_r2(&mut self, t: usize, n: usize, tys: &[GType], r2: bool) {
        assert!(n % QK == 0, "activation length {n} is not a multiple of {QK}");
        self.t = t;
        self.n = n;
        self.layouts = tys.iter().fold(0, |a, &ty| a | layout_bit(ty));
        grow(&mut self.d, t * n / QK);
        grow(&mut self.q, t * n);
        grow(&mut self.s16, t * n / 16);
        if r2 && tys.contains(&GType::Iq1S) {
            self.layouts |= L_R2;
            grow(&mut self.r2c, t * n / 32);
        }
        if self.layouts & L_Q2 != 0 {
            grow(&mut self.q2, t * n);
            grow(&mut self.q2n, t * n / 16);
        }
        if self.layouts & L_T1 != 0 {
            grow(&mut self.t1, t * n / 128 * 160);
            grow(&mut self.t1n, t * n / 16);
        }
    }

    pub fn has(&self, ty: GType) -> bool {
        let b = layout_bit(ty);
        self.layouts & b == b
    }

    /// True when the vectors carry the per-lane sums of `reset_r2` (what `dot_rows_sel_r2` reads).
    pub fn has_r2(&self) -> bool {
        self.layouts & L_R2 != 0
    }

    /// x: [t][n]
    pub fn quantize(&mut self, x: &[f32]) {
        assert_eq!(x.len(), self.t * self.n);
        let r = self.raw();
        for tok in 0..self.t {
            for b in 0..self.n / QK {
                unsafe { r.quantize_block(tok, b, &x[tok * self.n + b * QK..][..QK]) };
            }
        }
    }

    pub fn raw(&mut self) -> QActRaw {
        QActRaw {
            n: self.n,
            layouts: self.layouts,
            d: self.d.as_mut_ptr(),
            q: self.q.as_mut_ptr(),
            s16: self.s16.as_mut_ptr(),
            q2: self.q2.as_mut_ptr(),
            q2n: self.q2n.as_mut_ptr(),
            t1: self.t1.as_mut_ptr(),
            t1n: self.t1n.as_mut_ptr(),
            r2c: self.r2c.as_mut_ptr(),
        }
    }

    pub fn scale(&self, tok: usize, blk: usize) -> f32 {
        self.d[tok * self.n / QK + blk]
    }
    pub fn qs(&self, tok: usize) -> &[i8] {
        &self.q[tok * self.n..][..self.n]
    }
    /// Dequantized vector (q * d).
    pub fn dequant(&self, tok: usize) -> Vec<f32> {
        self.qs(tok)
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * self.scale(tok, i / QK))
            .collect()
    }

    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernels use it
    fn tok(&self, tok: usize, ty: GType) -> Tok {
        assert!(self.has(ty), "activation lacks the {ty:?} layout");
        let n = self.n;
        unsafe {
            match ty {
                GType::Q2_0 => Tok {
                    x: self.q2.as_ptr().add(tok * n),
                    o: self.q2n.as_ptr().add(tok * n / 16),
                    s: std::ptr::null(),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
                GType::Ptq1_0 => Tok {
                    x: self.t1.as_ptr().add(tok * n / 128 * 160),
                    o: self.t1n.as_ptr().add(tok * n / 16),
                    s: std::ptr::null(),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
                _ => Tok {
                    x: self.q.as_ptr().add(tok * n),
                    // IQ1_S: the per-lane sums of `reset_r2`, when there are any
                    o: if ty == GType::Iq1S && self.has_r2() { self.r2c.as_ptr().add(tok * n / 32) } else { std::ptr::null() },
                    s: self.s16.as_ptr().add(tok * n / 16),
                    d: self.d.as_ptr().add(tok * n / QK),
                },
            }
        }
    }
}

impl QActRaw {
    /// Quantize 256 values into block `blk` of token `tok`: d = amax / 127, q = round(x / d) (ties to even).
    /// Safety: buffers sized by `reset`; no other thread touches this (tok, blk).
    pub unsafe fn quantize_block(&self, tok: usize, blk: usize, x: &[f32]) {
        let x: &[f32; QK] = x.try_into().unwrap();
        unsafe { self.quantize_block_isa(tok, blk, x) };
        if self.layouts & L_R2 != 0 {
            unsafe { self.r2_corr(tok, blk) };
        }
    }

    unsafe fn quantize_block_isa(&self, tok: usize, blk: usize, x: &[f32; QK]) {
        #[cfg(target_arch = "x86_64")]
        match isa() {
            Isa::Vnni => return unsafe { vnni::quantize_block(self, tok, blk, x) },
            Isa::Vnni512 => return unsafe { vnni512::quantize_block(self, tok, blk, x) },
            Isa::Avx2 => return unsafe { avx2::quantize_block(self, tok, blk, x) },
            Isa::Scalar => {}
        }
        unsafe { self.quantize_block_scalar(tok, blk, x) }
    }

    /// The correction `rows_iq1_s_r2` starts its sums from, 8 i32 lanes: `-15 * sum of x[32 ib + 4 i ..][..4] over the 8
    /// sub-blocks ib` for lane i. Its weight bytes are `15 + (2 s + 1) g`, so the sums it makes are those of the IQ1_S
    /// kernels plus `15 * sum(x)` per lane, and this takes the second part out exactly (integers).
    unsafe fn r2_corr(&self, tok: usize, blk: usize) {
        let q = unsafe { std::slice::from_raw_parts(self.q.add(tok * self.n + blk * QK), QK) };
        let mut sum = [0i32; 8];
        for sub in q.chunks_exact(32) {
            for (s, g) in sum.iter_mut().zip(sub.chunks_exact(4)) {
                *s += g.iter().map(|&v| v as i32).sum::<i32>();
            }
        }
        for (i, s) in sum.iter().enumerate() {
            unsafe { *self.r2c.add((tok * self.n / QK + blk) * 8 + i) = -IQ1S_R2_BIAS * s };
        }
    }

    unsafe fn quantize_block_scalar(&self, tok: usize, blk: usize, x: &[f32; QK]) {
        let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut q = [0i8; QK];
        for (q, &v) in q.iter_mut().zip(x) {
            *q = (v * id).round_ties_even() as i8;
        }
        let n = self.n;
        let e0 = tok * n + blk * QK; // element offset
        unsafe {
            *self.d.add(e0 / QK) = d;
            std::ptr::copy_nonoverlapping(q.as_ptr(), self.q.add(e0), QK);
            for g in 0..16 {
                *self.s16.add(e0 / 16 + g) = q[16 * g..16 * g + 16].iter().map(|&v| v as i16).sum();
            }
            if self.layouts & L_Q2 != 0 {
                for h in 0..2 {
                    let src = &q[128 * h..128 * h + 128];
                    let dst = std::slice::from_raw_parts_mut(self.q2.add(e0 + 128 * h), 128);
                    for (o, &i) in dst.iter_mut().zip(&Q2_IDX) {
                        *o = src[i as usize];
                    }
                    let neg = std::slice::from_raw_parts_mut(self.q2n.add((e0 + 128 * h) / 16), 8);
                    dword_neg_sums(dst, neg);
                }
            }
            if self.layouts & L_T1 != 0 {
                for h in 0..2 {
                    let src = &q[128 * h..128 * h + 128];
                    let b128 = (e0 + 128 * h) / 128;
                    let dst = std::slice::from_raw_parts_mut(self.t1.add(b128 * 160), 160);
                    for (o, &i) in dst.iter_mut().zip(&T1_IDX) {
                        *o = if i == 255 { 0 } else { src[i as usize] };
                    }
                    let neg = std::slice::from_raw_parts_mut(self.t1n.add(b128 * 8), 8);
                    dword_neg_sums(dst, neg);
                }
            }
        }
    }
}

/// neg[l] = -(sum of bytes 4l..4l+4 of every 32-byte plane)
fn dword_neg_sums(planes: &[i8], neg: &mut [i32]) {
    neg.fill(0);
    for p in planes.chunks_exact(32) {
        for (l, o) in neg.iter_mut().enumerate() {
            *o -= p[4 * l..4 * l + 4].iter().map(|&v| v as i32).sum::<i32>();
        }
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernels use it
struct Tok {
    x: *const i8,
    o: *const i32,
    s: *const i16,
    d: *const f32,
}

/// The CPU kernels' instruction set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    /// AVX2 + AVX-VNNI (Alder Lake and later desktops)
    Vnni,
    /// AVX2 + AVX-512 VNNI on ymm (Ice Lake and later Xeons, Zen 4/5)
    Vnni512,
    /// AVX2 alone (Zen 2/3, Haswell to Comet Lake)
    Avx2,
    Scalar,
}

impl Isa {
    pub fn supported(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let base = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
            match self {
                Isa::Vnni => base && is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("bmi2"),
                Isa::Vnni512 => base && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("bmi2"),
                Isa::Avx2 => base,
                Isa::Scalar => true,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        matches!(self, Isa::Scalar)
    }
}

/// The best supported instruction set; DSX_CPU_ISA=vnni|avx512vnni|avx2|scalar picks a lower one.
pub fn isa() -> Isa {
    use std::sync::OnceLock;
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let all = [Isa::Vnni, Isa::Vnni512, Isa::Avx2, Isa::Scalar];
        let want = match std::env::var("DSX_CPU_ISA").as_deref() {
            Ok("vnni") => Some(Isa::Vnni),
            Ok("avx512vnni") => Some(Isa::Vnni512),
            Ok("avx2") => Some(Isa::Avx2),
            Ok("scalar") => Some(Isa::Scalar),
            _ => None,
        };
        let isa = want.filter(|i| i.supported()).unwrap_or_else(|| all.into_iter().find(|i| i.supported()).unwrap());
        if isa != Isa::Vnni {
            eprintln!("cpu kernels: {isa:?}");
        }
        isa
    })
}

pub fn simd_ok() -> bool {
    isa() != Isa::Scalar
}

/// out[j][r] = row r . token j, for all act.t tokens; rows = contiguous rows of `cols` weights.
pub fn dot_rows(ty: GType, rows: &[u8], cols: usize, act: &QAct, out: &mut [f32]) {
    let nr = rows.len() / ty.row_bytes(cols);
    let toks: Vec<usize> = (0..act.t).collect();
    dot_rows_sel(ty, rows, cols, act, &toks, out, nr);
}

/// out[j * ostride + r] = row r . token toks[j].
pub fn dot_rows_sel(ty: GType, rows: &[u8], cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    dot_rows_isa(isa(), ty, rows, cols, act, toks, out, ostride)
}

/// `dot_rows_sel` for IQ1_S rows repacked by `repack_iq1s_r2` (`rows` = whole rows of `iq1s_r2_row_bytes(cols)` bytes), to the
/// bits `dot_rows_sel(GType::Iq1S, ..)` gives on the same rows before the repack. `act` must come from `QAct::reset_r2` with
/// `r2` set (`has_r2`), and the CPU must run the AVX2 kernels (`isa() != Isa::Scalar`).
pub fn dot_rows_sel_r2(rows: &[u8], cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    dot_rows_impl(isa(), GType::Iq1S, true, rows, cols, act, toks, out, ostride)
}

#[allow(clippy::too_many_arguments)]
fn dot_rows_isa(isa: Isa, ty: GType, rows: &[u8], cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    dot_rows_impl(isa, ty, false, rows, cols, act, toks, out, ostride)
}

/// `dot_rows_isa`, or with `r2` the IQ1_S R2 kernel on R2 rows.
#[allow(clippy::too_many_arguments)]
fn dot_rows_impl(isa: Isa, ty: GType, r2: bool, rows: &[u8], cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    let rb = if r2 { iq1s_r2_row_bytes(cols) } else { ty.row_bytes(cols) };
    assert!(rows.len() % rb == 0 && act.n == cols);
    let nr = rows.len() / rb;
    if nr == 0 || toks.is_empty() {
        return;
    }
    assert!(out.len() >= (toks.len() - 1) * ostride + nr && ostride >= nr);
    assert!(!r2 || act.has_r2(), "IQ1_S R2 rows need an activation built by QAct::reset_r2");
    if isa == Isa::Scalar {
        assert!(!r2, "IQ1_S R2 rows need the AVX2 kernels");
        return dot_rows_scalar(ty, rows, cols, act, toks, out, ostride);
    }
    #[cfg(target_arch = "x86_64")]
    for (c, tc) in toks.chunks(MAX_T).enumerate() {
        let mut tp = [Tok {
            x: std::ptr::null(),
            o: std::ptr::null(),
            s: std::ptr::null(),
            d: std::ptr::null(),
        }; MAX_T];
        for (p, &t) in tp.iter_mut().zip(tc) {
            *p = act.tok(t, ty);
        }
        let o = out[c * MAX_T * ostride..].as_mut_ptr();
        macro_rules! run {
            ($m:ident, $f:ident) => {
                unsafe {
                    match tc.len() {
                        1 => $m::$f::<1>(rows, nr, cols, &tp, o, ostride),
                        2 => $m::$f::<2>(rows, nr, cols, &tp, o, ostride),
                        3 => $m::$f::<3>(rows, nr, cols, &tp, o, ostride),
                        4 => $m::$f::<4>(rows, nr, cols, &tp, o, ostride),
                        5 => $m::$f::<5>(rows, nr, cols, &tp, o, ostride),
                        6 => $m::$f::<6>(rows, nr, cols, &tp, o, ostride),
                        7 => $m::$f::<7>(rows, nr, cols, &tp, o, ostride),
                        _ => $m::$f::<8>(rows, nr, cols, &tp, o, ostride),
                    }
                }
            };
        }
        macro_rules! go {
            ($f:ident) => {
                match isa {
                    Isa::Vnni => run!(vnni, $f),
                    Isa::Vnni512 => run!(vnni512, $f),
                    _ if fast_bmi2() => run!(avx2_bmi2, $f),
                    _ => run!(avx2, $f),
                }
            };
        }
        match ty {
            GType::Q2_0 => go!(rows_q2_0),
            GType::Ptq1_0 => go!(rows_ptq1_0),
            GType::Q2K => go!(rows_q2_k),
            GType::Iq3Xxs => go!(rows_iq3_xxs),
            GType::Q3K => go!(rows_q3_k),
            GType::Q8_0 => go!(rows_q8_0),
            GType::Iq2Xxs if iq2xxs_asm(isa, tc.len()) => go!(rows_iq2_xxs_asm),
            GType::Iq2Xxs if iq2xxs_v2(tc.len()) => go!(rows_iq2_xxs_v2),
            GType::Iq2Xxs => go!(rows_iq2_xxs),
            GType::Iq1S if r2 => go!(rows_iq1_s_r2),
            GType::Iq1S => match iq1s_pick(iq1s_mode().load(std::sync::atomic::Ordering::Relaxed), isa, tc.len()) {
                Iq1sPick::Asm => go!(rows_iq1_s_asm),
                Iq1sPick::T1 => go!(rows_iq1_s_t1),
                Iq1sPick::V2 => go!(rows_iq1_s_v2),
                Iq1sPick::Reference => go!(rows_iq1_s),
            },
            GType::Iq2Xs => go!(rows_iq2_xs),
            GType::Iq2S => go!(rows_iq2_s),
            _ => panic!("{ty:?}: no CPU kernel"),
        }
    }
}

/// Reference: formats::dequant_row weights x the int8 activations, exact per weight block, f64 across blocks.
pub fn dot_rows_scalar(
    ty: GType,
    rows: &[u8],
    cols: usize,
    act: &QAct,
    toks: &[usize],
    out: &mut [f32],
    ostride: usize,
) {
    let rb = ty.row_bytes(cols);
    let wb = ty.block().0.min(QK); // weight blocks never straddle a 256-block
    let mut w = vec![0f32; cols];
    for (r, row) in rows.chunks_exact(rb).enumerate() {
        dequant_row(ty, row, &mut w);
        for (j, &t) in toks.iter().enumerate() {
            let q = act.qs(t);
            let mut acc = 0f64;
            for b in 0..cols / wb {
                // code * d * q is exact in f32 and so is the block sum (multiples of d, < 2^24 units)
                let s: f32 = (b * wb..(b + 1) * wb).map(|i| w[i] * q[i] as f32).sum();
                acc += s as f64 * act.scale(t, b * wb / QK) as f64;
            }
            out[j * ostride + r] = acc as f32;
        }
    }
}

#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only the x86_64 kernels use it
fn q3k_scales(raw: &[u8]) -> [i8; 16] {
    let a = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
    let (a0, a1, tmp) = (a(0), a(1), a(2));
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let s = [
        (a0 & k2) | ((tmp & k1) << 4),
        (a1 & k2) | (((tmp >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
    ];
    let mut o = [0i8; 16];
    for i in 0..16 {
        o[i] = (s[i / 4] >> (8 * (i % 4))) as u8 as i8 - 32;
    }
    o
}

/// Inline-asm building blocks of `rows_iq2_xxs_asm` (defined outside `isa_kernels!`: a `macro_rules!` nested in it would
/// capture its `$` fragments). One 32-weight group is decoded into ymm0 (grid row: 4 `vpbroadcastq` table loads merged by 3
/// `vpblendd`, none of them a port-5 shuffle), ymm1 (+-1 sign bytes from the prep scratch, `vpshufb` + `vpand` + `vpcmpeqb` +
/// `vpor`) and ymm2 (the 2 * scale + 1 `madd` factor), then every token adds
/// `madd(maddubs(grid, sign(x, signs)), factor)` to its accumulator ymm5 + j. Registers are fixed: ymm0..3 temporaries,
/// ymm5..8 token sums, ymm9..11 constants, ymm12..15 float accumulators; there is nothing for the compiler to spill.
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_dec {
    ($g:literal) => {
        concat!(
            "movzx {i0:e}, byte ptr [{p} + 8*", $g, "]\n",
            "movzx {i1:e}, byte ptr [{p} + 8*", $g, " + 1]\n",
            "vpbroadcastq ymm0, qword ptr [{grid} + {i0:r}*8]\n",
            "vpbroadcastq ymm1, qword ptr [{grid} + {i1:r}*8]\n",
            "movzx {i0:e}, byte ptr [{p} + 8*", $g, " + 2]\n",
            "movzx {i1:e}, byte ptr [{p} + 8*", $g, " + 3]\n",
            "vpbroadcastq ymm2, qword ptr [{grid} + {i0:r}*8]\n",
            "vpbroadcastq ymm3, qword ptr [{grid} + {i1:r}*8]\n",
            "vpblendd ymm0, ymm0, ymm1, 0xCC\n",
            "vpblendd ymm2, ymm2, ymm3, 0xCC\n",
            "vpblendd ymm0, ymm0, ymm2, 0xF0\n",
            "vpbroadcastd ymm1, dword ptr [{sb} + 4*", $g, "]\n",
            "vpshufb ymm1, ymm1, ymm9\n",
            "vpand ymm1, ymm1, ymm10\n",
            "vpcmpeqb ymm1, ymm1, ymm10\n",
            "vpor ymm1, ymm1, ymm11\n",
            "vpbroadcastd ymm2, dword ptr [{sb} + 1024 + 4*", $g, "]\n",
        )
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_tok {
    ($t:literal, $j:literal, $g:literal) => {
        concat!(
            "vmovdqu ymm3, ymmword ptr [{x", $j, "} + 32*", $g, "]\n",
            "vpsignb ymm3, ymm3, ymm1\n",
            "vpmaddubsw ymm3, ymm0, ymm3\n",
            "vpmaddwd ymm3, ymm3, ymm2\n",
            "vpaddd ymm", $t, ", ymm", $t, ", ymm3\n",
        )
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_g1 {
    ($g:literal) => {
        concat!(iq2x_dec!($g), iq2x_tok!(5, 0, $g))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_g2 {
    ($g:literal) => {
        concat!(iq2x_dec!($g), iq2x_tok!(5, 0, $g), iq2x_tok!(6, 1, $g))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_g3 {
    ($g:literal) => {
        concat!(iq2x_dec!($g), iq2x_tok!(5, 0, $g), iq2x_tok!(6, 1, $g), iq2x_tok!(7, 2, $g))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_g4 {
    ($g:literal) => {
        concat!(iq2x_dec!($g), iq2x_tok!(5, 0, $g), iq2x_tok!(6, 1, $g), iq2x_tok!(7, 2, $g), iq2x_tok!(8, 3, $g))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_block {
    ($gm:ident) => {
        concat!($gm!(0), $gm!(1), $gm!(2), $gm!(3), $gm!(4), $gm!(5), $gm!(6), $gm!(7))
    };
}
/// block epilogue of token j: float accumulator ymm($a) += float(sum ymm($t)) * the block scale
#[cfg(target_arch = "x86_64")]
macro_rules! iq2x_ep {
    ($t:literal, $a:literal, $j:literal) => {
        concat!(
            "vcvtdq2ps ymm", $t, ", ymm", $t, "\n",
            "vbroadcastss ymm0, dword ptr [{sc} + 4*", $j, "]\n",
            "vfmadd231ps ymm", $a, ", ymm", $t, ", ymm0\n",
        )
    };
}

/// Inline-asm building blocks of `rows_iq1_s_asm`, on the register plan of the `iq2x_*` ones (which supply the token step
/// `iq2x_tok!`, the 8-group block `iq2x_block!` and the epilogue `iq2x_ep!`). One 32-weight sub-block is decoded into
/// ymm0 (|w|, the u8 operand of `vpmaddubsw`), ymm1 (w in {-1, 0, 1}, whose sign `vpsignb` applies to the activations: four
/// `vpbroadcastq` rows from the 16 KB grid, merged by three `vpblendd`, none of them a shuffle-port uop; `rows_iq1_s` gets
/// its vector from four `vmovq`, two `vpunpcklqdq` and a `vinserti128`, three shuffle-port uops) and ymm2 (the
/// `2 * s + 1` `madd` factor, one broadcast from `Iq1Blk::ls`). The codebook indices come from `Iq1Blk::ix` (`iq1s_prep`),
/// so the decode is 13 instructions with no index extraction, and the +-1/8 shift term (a scalar loop per token in the
/// reference kernel) is not in the asm at all: the caller adds it per block with `iq1s_dsum`.
#[cfg(target_arch = "x86_64")]
macro_rules! iq1s_dec {
    ($g:literal) => {
        concat!(
            "movzx {i0:e}, word ptr [{sb} + 8*", $g, "]\n",
            "movzx {i1:e}, word ptr [{sb} + 8*", $g, " + 2]\n",
            "vpbroadcastq ymm0, qword ptr [{grid} + {i0:r}*8]\n",
            "vpbroadcastq ymm1, qword ptr [{grid} + {i1:r}*8]\n",
            "movzx {i0:e}, word ptr [{sb} + 8*", $g, " + 4]\n",
            "movzx {i1:e}, word ptr [{sb} + 8*", $g, " + 6]\n",
            "vpbroadcastq ymm2, qword ptr [{grid} + {i0:r}*8]\n",
            "vpbroadcastq ymm3, qword ptr [{grid} + {i1:r}*8]\n",
            "vpblendd ymm0, ymm0, ymm1, 0xCC\n",
            "vpblendd ymm2, ymm2, ymm3, 0xCC\n",
            "vpblendd ymm1, ymm0, ymm2, 0xF0\n",
            "vpabsb ymm0, ymm1\n",
            "vpbroadcastd ymm2, dword ptr [{sb} + 64 + 4*", $g, "]\n",
        )
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq1s_g1 {
    ($g:literal) => {
        concat!(iq1s_dec!($g), iq2x_tok!(5, 0, $g))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq1s_g2 {
    ($g:literal) => {
        concat!(iq1s_dec!($g), iq2x_tok!(5, 0, $g), iq2x_tok!(6, 1, $g))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq1s_g3 {
    ($g:literal) => {
        concat!(iq1s_dec!($g), iq2x_tok!(5, 0, $g), iq2x_tok!(6, 1, $g), iq2x_tok!(7, 2, $g))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! iq1s_g4 {
    ($g:literal) => {
        concat!(iq1s_dec!($g), iq2x_tok!(5, 0, $g), iq2x_tok!(6, 1, $g), iq2x_tok!(7, 2, $g), iq2x_tok!(8, 3, $g))
    };
}

/// The SIMD kernels, compiled once per instruction set (`isa`). They differ only in `dp`, the u8 x i8 -> i32
/// dot product of four byte pairs added to s: AVX-VNNI's and AVX-512 VNNI's vpdpbusd, or AVX2's
/// vpmaddubsw + vpmaddwd. The AVX2 form is exact here because no byte pair sums past i16: the largest is
/// Q8_0's 2 * 128 * 127 = 32512.
macro_rules! isa_kernels {
    ($m:ident, $feat:literal, $pdep:literal, |$s:ident, $a:ident, $b:ident| $dp:expr) => {
        #[cfg(target_arch = "x86_64")]
        mod $m {
            use super::*;
            use std::arch::asm;

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn dp($s: __m256i, $a: __m256i, $b: __m256i) -> __m256i {
                $dp
            }

            #[allow(dead_code)] // the `avx2_bmi2` copy is not dispatched to (quantization runs the plain AVX2 one)
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn quantize_block(r: &QActRaw, tok: usize, blk: usize, x: &[f32; QK]) {
                let xp = x.as_ptr();
                let mut m = _mm256_setzero_ps();
                let sign = _mm256_set1_ps(-0.0);
                for i in 0..QK / 8 {
                    m = _mm256_max_ps(m, _mm256_andnot_ps(sign, unsafe { _mm256_loadu_ps(xp.add(8 * i)) }));
                }
                let m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
                let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehdup_ps(m2)));
                let d = amax / 127.0;
                let id = _mm256_set1_ps(if d > 0.0 { 1.0 / d } else { 0.0 });
                let e0 = tok * r.n + blk * QK;
                let ones = _mm256_set1_epi8(1);
                unsafe {
                    *r.d.add(e0 / QK) = d;
                    let q = r.q.add(e0);
                    let fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
                    for g in 0..QK / 32 {
                        // cvtps rounds to nearest even (MXCSR default), like round_ties_even
                        let c = |k: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp.add(32 * g + 8 * k)), id));
                        let ab = _mm256_packs_epi32(c(0), c(1));
                        let cd = _mm256_packs_epi32(c(2), c(3));
                        let v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), fix);
                        _mm256_storeu_si256(q.add(32 * g) as *mut __m256i, v);
                        // per-16 sums: sad of q + 128 over 8 bytes
                        let sad = _mm256_sad_epu8(_mm256_xor_si256(v, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
                        let mut e = [0u64; 4];
                        _mm256_storeu_si256(e.as_mut_ptr() as *mut __m256i, sad);
                        *r.s16.add(e0 / 16 + 2 * g) = (e[0] + e[1]) as i16 - 2048;
                        *r.s16.add(e0 / 16 + 2 * g + 1) = (e[2] + e[3]) as i16 - 2048;
                    }
                    if r.layouts & L_Q2 != 0 {
                        // per 128: 4x4 byte transpose in each 16-byte group, then a 4x4 dword transpose
                        let t4 = _mm256_setr_epi8(
                            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7,
                            11, 15,
                        );
                        for h in 0..2 {
                            let src = q.add(128 * h);
                            let v: [__m256i; 4] = std::array::from_fn(|g| {
                                let lo = _mm_loadu_si128(src.add(16 * g) as *const __m128i);
                                let hi = _mm_loadu_si128(src.add(64 + 16 * g) as *const __m128i);
                                _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), t4)
                            });
                            let t0 = _mm256_unpacklo_epi32(v[0], v[1]);
                            let t1 = _mm256_unpacklo_epi32(v[2], v[3]);
                            let t2 = _mm256_unpackhi_epi32(v[0], v[1]);
                            let t3 = _mm256_unpackhi_epi32(v[2], v[3]);
                            let p = [
                                _mm256_unpacklo_epi64(t0, t1),
                                _mm256_unpackhi_epi64(t0, t1),
                                _mm256_unpacklo_epi64(t2, t3),
                                _mm256_unpackhi_epi64(t2, t3),
                            ];
                            let dst = r.q2.add(e0 + 128 * h);
                            let mut s = _mm256_setzero_si256();
                            for k in 0..4 {
                                _mm256_storeu_si256(dst.add(32 * k) as *mut __m256i, p[k]);
                                s = dp(s, ones, p[k]);
                            }
                            let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                            _mm256_storeu_si256(r.q2n.add((e0 + 128 * h) / 16) as *mut __m256i, neg);
                        }
                    }
                    if r.layouts & L_T1 != 0 {
                        for h in 0..2 {
                            let src = q.add(128 * h);
                            let b128 = (e0 + 128 * h) / 128;
                            let dst = r.t1.add(b128 * 160);
                            let mut s = _mm256_setzero_si256();
                            for n in 0..5 {
                                let lo = _mm_loadu_si128(src.add(16 * n) as *const __m128i);
                                let mut hi = _mm_loadl_epi64(src.add(80 + 8 * n) as *const __m128i);
                                if n < 4 {
                                    let w = std::ptr::read_unaligned(src.add(120 + 2 * n) as *const i16);
                                    hi = _mm_insert_epi16(hi, w as i32, 4);
                                }
                                let p = _mm256_set_m128i(hi, lo);
                                _mm256_storeu_si256(dst.add(32 * n) as *mut __m256i, p);
                                s = dp(s, ones, p);
                            }
                            let neg = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                            _mm256_storeu_si256(r.t1n.add(b128 * 8) as *mut __m256i, neg);
                        }
                    }
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn hsum(v: __m256) -> f32 {
                let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                let a = _mm_add_ps(a, _mm_movehl_ps(a, a));
                _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)))
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn f16_ld(p: *const u8) -> f32 {
                let bits = unsafe { std::ptr::read_unaligned(p as *const u16) };
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn ld(p: *const i8) -> __m256i {
                unsafe { _mm256_loadu_si256(p as *const __m256i) }
            }

            /// Q2_0: two blocks per step; qs of both in one ymm (lane = block), plane k = (v >> 2k) & 3.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q2_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 64 * 18;
                let m3 = _mm256_set1_epi8(3);
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    let mut acc = [_mm256_setzero_ps(); T];
                    for p in 0..cols / 128 {
                        unsafe {
                            let b = row.add(36 * p);
                            let v = _mm256_set_m128i(
                                _mm_loadu_si128(b.add(20) as *const __m128i),
                                _mm_loadu_si128(b.add(2) as *const __m128i),
                            );
                            let c = [
                                _mm256_and_si256(v, m3),
                                _mm256_and_si256(_mm256_srli_epi16(v, 2), m3),
                                _mm256_and_si256(_mm256_srli_epi16(v, 4), m3),
                                _mm256_and_si256(_mm256_srli_epi16(v, 6), m3),
                            ];
                            let (d0, d1) = (
                                std::ptr::read_unaligned(b as *const i16),
                                std::ptr::read_unaligned(b.add(18) as *const i16),
                            );
                            let dw = _mm256_cvtph_ps(_mm_set_epi16(d1, d1, d1, d1, d0, d0, d0, d0));
                            for j in 0..T {
                                let t = &tp[j];
                                let x = t.x.add(128 * p);
                                let mut s = _mm256_loadu_si256(t.o.add(8 * p) as *const __m256i);
                                s = dp(s, c[0], ld(x));
                                s = dp(s, c[1], ld(x.add(32)));
                                s = dp(s, c[2], ld(x.add(64)));
                                s = dp(s, c[3], ld(x.add(96)));
                                let sc = _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(p / 2)));
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), sc, acc[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            /// PTQ1_0: one block per step, 32-byte load (26 used); trit planes by u <- 3u (mod 256) on u = q ^ 0x80,
            /// trit = (u > -43) + (u > 42): the decoder's ((q * 3^n) & 255) * 3 >> 8 without byte multiplies.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_ptq1_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 128 * 28;
                let (k80, lo, hi) = (_mm256_set1_epi8(-128), _mm256_set1_epi8(-43), _mm256_set1_epi8(42));
                let zero = _mm256_setzero_si256();
                let mut tail = [0u8; 32];
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..cols / 128 {
                        let off = r * rb + 28 * b;
                        unsafe {
                            let p = if off + 32 <= w.len() {
                                w.as_ptr().add(off)
                            } else {
                                tail[..28].copy_from_slice(&w[off..off + 28]);
                                tail.as_ptr()
                            };
                            let mut u = _mm256_xor_si256(_mm256_loadu_si256(p as *const __m256i), k80);
                            let mut c = [zero; 5];
                            for cn in c.iter_mut() {
                                let (m1, m2) = (_mm256_cmpgt_epi8(u, lo), _mm256_cmpgt_epi8(u, hi));
                                *cn = _mm256_sub_epi8(_mm256_sub_epi8(zero, m1), m2);
                                u = _mm256_add_epi8(u, _mm256_add_epi8(u, u));
                                // keep LLVM from folding the chain into byte multiplies by 3^n (pmullw/pmaddubsw emulation)
                                std::arch::asm!("/* {0} */", inout(ymm_reg) u, options(pure, nomem, nostack, preserves_flags));
                            }
                            let dw = _mm256_set1_ps(f16_ld(p.add(26)));
                            for j in 0..T {
                                let t = &tp[j];
                                let x = t.x.add(160 * b);
                                let mut s = _mm256_loadu_si256(t.o.add(8 * b) as *const __m256i);
                                for n in 0..5 {
                                    s = dp(s, c[n], ld(x.add(32 * n)));
                                }
                                acc[j] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(s),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 2))),
                                    acc[j],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }


            /// Q2_K: exact unsigned scaled codes <=45, plus the separate minimum contribution.
            /// Codes and per-16 scales are expanded in registers (shift/and, pshufb, one vpmullw); the byte
            /// vectors fed to `dp` are the same as the former scalar build, so the result is bit-identical.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q2_k<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let nb = cols / 256;
                let rb = nb * 84;
                assert!(w.len() >= nr * rb);
                let m3 = _mm256_set1_epi8(3);
                let m15 = _mm_set1_epi8(15);
                // group g (32 weights): lane 0 uses scale byte 2g, lane 1 byte 2g + 1.
                // sw: the scale as the low byte of every i16 (high byte zeroed by index -128); since a lane's
                // scale is uniform and code * scale <= 45, vpmullw yields both bytes' products without carry.
                let sw: [__m256i; 8] = std::array::from_fn(|g| {
                    let c: [i8; 32] = std::array::from_fn(|i| if i % 2 == 0 { (2 * g + i / 16) as i8 } else { -128 });
                    unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
                });
                // sb: the scale byte broadcast to every byte of its lane (for the minimum codes)
                let sb: [__m256i; 8] = std::array::from_fn(|g| {
                    let c: [i8; 32] = std::array::from_fn(|i| (2 * g + i / 16) as i8);
                    unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
                });
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..nb {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 84 * b);
                            let s = _mm_loadu_si128(p as *const __m128i);
                            let slo = _mm256_broadcastsi128_si256(_mm_and_si128(s, m15));
                            let shi = _mm256_broadcastsi128_si256(_mm_and_si128(_mm_srli_epi16(s, 4), m15));
                            let qs = [_mm256_loadu_si256(p.add(16) as *const __m256i), _mm256_loadu_si256(p.add(48) as *const __m256i)];
                            let mut plus = [_mm256_setzero_si256(); T];
                            let mut minus = [_mm256_setzero_si256(); T];
                            for g in 0..8 {
                                let q = qs[g / 4];
                                let c = match g % 4 {
                                    0 => q,
                                    1 => _mm256_srli_epi16(q, 2),
                                    2 => _mm256_srli_epi16(q, 4),
                                    _ => _mm256_srli_epi16(q, 6),
                                };
                                let vv = _mm256_mullo_epi16(_mm256_and_si256(c, m3), _mm256_shuffle_epi8(slo, sw[g]));
                                let mm = _mm256_shuffle_epi8(shi, sb[g]);
                                for j in 0..T {
                                    let x = ld(tp[j].x.add(b * 256 + g * 32));
                                    plus[j] = dp(plus[j], vv, x);
                                    minus[j] = dp(minus[j], mm, x);
                                }
                            }
                            let d = _mm256_set1_ps(f16_ld(p.add(80)));
                            let dm = _mm256_set1_ps(f16_ld(p.add(82)));
                            for j in 0..T {
                                let v = _mm256_sub_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(plus[j])), _mm256_mul_ps(dm, _mm256_cvtepi32_ps(minus[j])));
                                acc[j] = _mm256_fmadd_ps(v, _mm256_broadcast_ss(&*tp[j].d.add(b)), acc[j]);
                            }
                        }
                    }
                    for j in 0..T { unsafe { *out.add(j * os + r) = hsum(acc[j]); } }
                }
            }

            /// Former scalar-build Q2_K kernel, kept only as the bit-identity reference for `rows_q2_k`.
            #[cfg(test)]
            #[allow(dead_code)] // the tests compare the vnni, vnni512 and avx2 copies; the avx2_bmi2 copy is the same source
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q2_k_v1<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let nb = cols / 256;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..nb {
                        let p = &w[(r * nb + b) * 84..][..84];
                        let mut plus = [_mm256_setzero_si256(); T];
                        let mut minus = [_mm256_setzero_si256(); T];
                        for g in 0..8 {
                            let mut v = [0u8; 32];
                            let mut m = [0u8; 32];
                            for i in 0..32 {
                                let sc = p[2 * g + i / 16];
                                v[i] = ((p[16 + (g / 4) * 32 + i] >> (2 * (g % 4))) & 3) * (sc & 15);
                                m[i] = sc >> 4;
                            }
                            unsafe {
                                let vv = ld(v.as_ptr() as *const i8);
                                let mm = ld(m.as_ptr() as *const i8);
                                for j in 0..T {
                                    let x = ld(tp[j].x.add(b * 256 + g * 32));
                                    plus[j] = dp(plus[j], vv, x);
                                    minus[j] = dp(minus[j], mm, x);
                                }
                            }
                        }
                        unsafe {
                            let d = _mm256_set1_ps(f16_ld(p.as_ptr().add(80)));
                            let dm = _mm256_set1_ps(f16_ld(p.as_ptr().add(82)));
                            for j in 0..T {
                                let v = _mm256_sub_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(plus[j])), _mm256_mul_ps(dm, _mm256_cvtepi32_ps(minus[j])));
                                acc[j] = _mm256_fmadd_ps(v, _mm256_broadcast_ss(&*tp[j].d.add(b)), acc[j]);
                            }
                        }
                    }
                    for j in 0..T { unsafe { *out.add(j * os + r) = hsum(acc[j]); } }
                }
            }

            /// IQ3_XXS: 4-weight grid entries, sign patterns, and odd integer scale per 32.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq3_xxs<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                use crate::iqgrid::{IQ3XXS_GRID, KSIGNS_IQ2XS};
                let nb = cols / 256;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..nb {
                        let p = &w[(r * nb + b) * 98..][..98];
                        let mut tot = [_mm256_setzero_si256(); T];
                        for g in 0..8 {
                            let sg = u32::from_le_bytes(p[66 + 4*g..70 + 4*g].try_into().unwrap());
                            // Keep codebook bytes unsigned; expand 4 sign masks with SIMD.
                            let grids: [u32; 8] = std::array::from_fn(|q|
                                IQ3XXS_GRID[p[2 + 8*g + q] as usize]);
                            let signs = u32::from_le_bytes(std::array::from_fn(|q|
                                KSIGNS_IQ2XS[((sg >> (7*q)) & 127) as usize]));
                            unsafe {
                                let av = _mm256_loadu_si256(grids.as_ptr() as *const __m256i);
                                let broadcast = _mm256_setr_epi8(
                                    0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,
                                    2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
                                let bits = _mm256_setr_epi8(
                                    1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128,
                                    1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128);
                                let flags = _mm256_and_si256(
                                    _mm256_shuffle_epi8(_mm256_set1_epi32(signs as i32), broadcast), bits);
                                let negative = _mm256_xor_si256(
                                    _mm256_cmpeq_epi8(flags, _mm256_setzero_si256()),
                                    _mm256_set1_epi8(-1));
                                let v = _mm256_or_si256(negative, _mm256_set1_epi8(1));
                                let sc = _mm256_set1_epi32((2 * (sg >> 28) + 1) as i32);
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(b*256+g*32)), v);
                                    let dot = dp(_mm256_setzero_si256(), av, x);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_mullo_epi32(dot, sc));
                                }
                            }
                        }
                        unsafe {
                            let dw = _mm256_set1_ps(f16_ld(p.as_ptr()) * 0.25);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(b))), acc[j]);
                            }
                        }
                    }
                    for j in 0..T { unsafe { *out.add(j * os + r) = hsum(acc[j]); } }
                }
            }

            /// Q3_K: chunk (h, j) of 32 weights = 128h + 32j + l, natural order; code u = low2 | hbit << 2 in 0..7 (q = u - 4).
            /// maddubs + madd by the two 16-weight sub-scales, then -4 * sum(scale * s16) per block.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q3_k<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 256 * 110;
                let (m3, m4) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
                // lane 0 <- i16 element 2j, lane 1 <- 2j + 1
                let shuf: [__m256i; 4] = std::array::from_fn(|j| {
                    let c: [i8; 32] = std::array::from_fn(|i| (4 * j + 2 * (i / 16) + i % 2) as i8);
                    unsafe { _mm256_loadu_si256(c.as_ptr() as *const __m256i) }
                });
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 110 * blk);
                            let hm = _mm256_loadu_si256(p as *const __m256i);
                            let qs = [
                                _mm256_loadu_si256(p.add(32) as *const __m256i),
                                _mm256_loadu_si256(p.add(64) as *const __m256i),
                            ];
                            let sc8 = q3k_scales(std::slice::from_raw_parts(p.add(96), 12));
                            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc8.as_ptr() as *const __m128i));
                            let half = [
                                _mm256_permute2x128_si256(sc16, sc16, 0x00),
                                _mm256_permute2x128_si256(sc16, sc16, 0x11),
                            ];
                            let mut u = [_mm256_setzero_si256(); 8];
                            let mut sc = [_mm256_setzero_si256(); 8];
                            for h in 0..2 {
                                for j in 0..4 {
                                    let low = match j {
                                        0 => qs[h],
                                        1 => _mm256_srli_epi16(qs[h], 2),
                                        2 => _mm256_srli_epi16(qs[h], 4),
                                        _ => _mm256_srli_epi16(qs[h], 6),
                                    };
                                    // hmask bit 4h + j -> bit 2
                                    let hb = match 4 * h + j {
                                        0 => _mm256_slli_epi16(hm, 2),
                                        1 => _mm256_slli_epi16(hm, 1),
                                        2 => hm,
                                        3 => _mm256_srli_epi16(hm, 1),
                                        4 => _mm256_srli_epi16(hm, 2),
                                        5 => _mm256_srli_epi16(hm, 3),
                                        6 => _mm256_srli_epi16(hm, 4),
                                        _ => _mm256_srli_epi16(hm, 5),
                                    };
                                    u[4 * h + j] = _mm256_or_si256(_mm256_and_si256(low, m3), _mm256_and_si256(hb, m4));
                                    sc[4 * h + j] = _mm256_shuffle_epi8(half[h], shuf[j]);
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p.add(108)));
                            for jt in 0..T {
                                let t = &tp[jt];
                                let x = t.x.add(256 * blk);
                                let s16 = _mm256_loadu_si256(t.s.add(16 * blk) as *const __m256i);
                                let mut s = _mm256_slli_epi32(_mm256_madd_epi16(sc16, s16), 2);
                                s = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                                for c in 0..8 {
                                    s = _mm256_add_epi32(
                                        s,
                                        _mm256_madd_epi16(_mm256_maddubs_epi16(u[c], ld(x.add(32 * c))), sc[c]),
                                    );
                                }
                                acc[jt] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(s),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(blk))),
                                    acc[jt],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            /// IQ2_XXS prep for `nb` consecutive 66-byte blocks of one row: per block 8 dwords of sign bytes and 8 dwords of
            /// scales, group `ib` at dword `ib`. A sign dword holds the group's four sign bytes (7 stored bits
            /// per 8 weights spread to one byte each, bit 7 = their parity, as `KSIGNS_IQ2XS`); a scale dword holds
            /// `2 * sc + 1` in both 16-bit halves (the `madd` operand). 8 groups at once in ymm replace the per-group table
            /// lookups of `rows_iq2_xxs`: about 2 vector uops per group against 4 loads and 3 shuffles.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq2xxs_prep(p: *const u8, nb: usize, s: *mut u32, l: *mut u32) {
                let m0 = _mm256_set1_epi32(0x0FFF_FFFF);
                let m1 = _mm256_set1_epi32(0x0000_3FFF);
                let m2 = _mm256_set1_epi32(0x0FFF_C000);
                let m3 = _mm256_set1_epi32(0x007F_007F);
                let m4 = _mm256_set1_epi32(0x3F80_3F80);
                let m5 = _mm256_set1_epi8(0x0F);
                let m6 = _mm256_set1_epi32(0x1E);
                let m7 = _mm256_set1_epi32(1);
                // parity of a nibble, as bit 7: 0x80 where the nibble has an odd number of bits
                let par = _mm256_setr_epi8(
                    0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0, 0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0,
                    -128, -128, 0,
                );
                for i in 0..nb {
                    unsafe {
                        let q = p.add(66 * i);
                        // dwords (g0 a0 g1 a1 g2 a2 g3 a3) and (g4 a4 .. g7 a7): the odd dwords are the sign/scale words
                        let qa = _mm256_loadu_si256(q.add(2) as *const __m256i);
                        let qb = _mm256_loadu_si256(q.add(34) as *const __m256i);
                        let aux = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(qa), _mm256_castsi256_ps(qb), 0xDD));
                        // (a0 a1 a4 a5 | a2 a3 a6 a7) -> a0 .. a7
                        let aux = _mm256_permutevar8x32_epi32(aux, _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
                        // spread the four 7-bit fields (bits 0-6, 7-13, 14-20, 21-27) to one byte each
                        let t = _mm256_and_si256(aux, m0);
                        let t1 = _mm256_or_si256(_mm256_and_si256(t, m1), _mm256_slli_epi32(_mm256_and_si256(t, m2), 2));
                        let t2 = _mm256_or_si256(_mm256_and_si256(t1, m3), _mm256_slli_epi32(_mm256_and_si256(t1, m4), 1));
                        // bit 7 = parity of the 7 bits: fold the byte onto its low nibble, look the nibble's parity up
                        let f = _mm256_xor_si256(t2, _mm256_srli_epi16(t2, 4));
                        let bit7 = _mm256_shuffle_epi8(par, _mm256_and_si256(f, m5));
                        _mm256_store_si256(s.add(8 * i) as *mut __m256i, _mm256_or_si256(t2, bit7));
                        let ls = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(aux, 27), m6), m7);
                        _mm256_store_si256(l.add(8 * i) as *mut __m256i, _mm256_or_si256(ls, _mm256_slli_epi32(ls, 16)));
                    }
                }
            }

            /// IQ2_XXS, the alternative kernel (`DSX_CPU_IQ2XXS=v2` forces it; by default only 6-token calls use it, see
            /// `IQ2XXS_V2_TOKENS`): per 32 weights four codebook rows (L1d-resident 2 KB grid of 8 magnitudes each: 8, 25
            /// or 43), signs and the 2 * scale + 1 `madd` factor. Exact: bit-identical results to `rows_iq2_xxs` (the
            /// integer sums are the same, the float steps unchanged; test `iq2xxs_v2_bit_identical_to_default`).
            ///
            /// STATUS: a speed-up only at T=6, where the default kernel's instantiation is pathologically slow when
            /// streaming weights (1.8x measured); within +-10% of it at T=1..5, 7 and 8. A standalone prototype of this
            /// design ran 1.24x (T=1) the old kernel, but compiled inside this crate (LLVM schedules and spills the
            /// unrolled groups differently) the advantage is gone, so the default stays the old kernel everywhere else.
            ///
            /// The design: the old kernel is bound by the dependency chain of each group's decode, not by any one port.
            ///  - signs and scales for a chunk of blocks are decoded by `iq2xxs_prep`, 8 groups per ymm; per group one
            ///    `vpbroadcastd` + `vpshufb` + `vpand` + `vpcmpeqb` + `vpor` builds the +-1 mask (the old: 4 table loads,
            ///    4 index extractions and 3 shuffles), and the scale is one broadcast load (the old: shift + 2 shuffles);
            ///  - the four grid indices are read straight from the weight bytes (`read_volatile`: LLVM otherwise merges
            ///    them into one vector load + `vpextrb`, two uops each on Intel);
            ///  - software pipelined: group g + 1 (the next block's first group after g = 7) is decoded before the
            ///    multiply-adds of group g, so the load -> shuffle -> multiply chain of a group overlaps the previous
            ///    group's work instead of filling the scheduler with waiting uops.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_xxs_v2<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                const NBC: usize = 32; // blocks prepared at once (8192 columns; longer rows go in chunks)
                let grid = crate::iqgrid::IQ2XXS_GRID.as_ptr();
                let rb = cols / 256 * 66;
                let nb = cols / 256;
                // expand a sign dword to a byte mask: weight j of quarter q (8 weights) takes bit j of sign byte q
                // (lane 0 holds quarters 0 and 1, lane 1 quarters 2 and 3)
                let ctl = _mm256_setr_epi8(
                    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                );
                let bits = _mm256_setr_epi8(
                    1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                );
                let one = _mm256_set1_epi8(1);
                let mut scr = std::mem::MaybeUninit::<Iq2Scratch>::uninit();
                let (s, l) = unsafe {
                    let p = scr.as_mut_ptr();
                    ((*p).s.as_mut_ptr(), (*p).l.as_mut_ptr())
                };
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    let mut acc = [_mm256_setzero_ps(); T];
                    let mut c0 = 0;
                    while c0 < nb {
                        let nbc = (nb - c0).min(NBC);
                        unsafe { iq2xxs_prep(row.add(66 * c0), nbc, s, l) };
                        // decode the group at weight pointer `gp` (its four grid bytes) and flat chunk group `g`: (grid row, +-1
                        // mask, madd factor)
                        macro_rules! dec {
                            ($gp:expr, $g:expr) => {{
                                unsafe {
                                    let p: *const u8 = $gp;
                                    let i0 = std::ptr::read_volatile(p) as usize;
                                    let i1 = std::ptr::read_volatile(p.add(1)) as usize;
                                    let i2 = std::ptr::read_volatile(p.add(2)) as usize;
                                    let i3 = std::ptr::read_volatile(p.add(3)) as usize;
                                    let aw = _mm256_set_epi64x(*grid.add(i3) as i64, *grid.add(i2) as i64, *grid.add(i1) as i64, *grid.add(i0) as i64);
                                    let sb = _mm256_set1_epi32(*s.add($g) as i32);
                                    let m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(sb, ctl), bits), bits);
                                    (aw, _mm256_or_si256(m, one), _mm256_set1_epi32(*l.add($g) as i32))
                                }
                            }};
                        }
                        let mut xp: [*const i8; T] = std::array::from_fn(|j| unsafe { tp[j].x.add(256 * c0) });
                        // one group's multiply-adds with a decoded (grid row, mask, factor) against the activations at `xp + $off`
                        macro_rules! mul {
                            ($c:expr, $off:expr, $tot:ident) => {{
                                let (aw, sm, ls) = $c;
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(unsafe { ld(xp[j].add($off)) }, sm);
                                    $tot[j] = _mm256_add_epi32($tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, x), ls));
                                }
                            }};
                        }
                        let mut ca = dec!(row.add(66 * c0 + 2), 0usize);
                        for i in 0..nbc {
                            let mut tot = [_mm256_setzero_si256(); T];
                            // the block's first group is at +2; groups are 8 bytes apart, and the next block's first is 10 past
                            // the last. Two groups per turn, ping-ponging ca / cb so nothing is copied; each group's
                            // successor is decoded before its multiply-adds (software pipeline). The 4-turn trip count is
                            // opaque: unrolled, LLVM hoists the loads of the whole block ahead of the math and spills them
                            // (120+ stack accesses per block).
                            let bp = unsafe { row.add(66 * (c0 + i) + 2) };
                            for pair in 0..std::hint::black_box(4usize) {
                                let g = 8 * i + 2 * pair;
                                let cb = dec!(bp.add(8 * (2 * pair + 1)), g + 1);
                                mul!(ca, 0usize, tot);
                                if i + 1 < nbc || pair < 3 {
                                    // pair 3: the next block's first group
                                    ca = dec!(bp.wrapping_add(8 * (2 * pair + 2) + if pair == 3 { 2 } else { 0 }), g + 2);
                                }
                                mul!(cb, 32usize, tot);
                                for x in xp.iter_mut() {
                                    *x = unsafe { x.add(64) };
                                }
                            }
                            let blk = c0 + i;
                            let dw = _mm256_set1_ps(unsafe { f16_ld(row.add(66 * blk)) } * 0.125);
                            for j in 0..T {
                                unsafe {
                                    acc[j] = _mm256_fmadd_ps(
                                        _mm256_cvtepi32_ps(tot[j]),
                                        _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))),
                                        acc[j],
                                    );
                                }
                            }
                        }
                        c0 += nbc;
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }

            /// IQ2_XXS (ggml's format and tables): per 32 weights, four signed codebook rows from `iq2_signed` (one
            /// IQ2_XXS: L1d-resident 2 KB magnitude grid + 1 KB sign-byte table (replaces 256 KB L2-thrashing table)
            /// and 2-row register-blocked inner loop for Broadwell ILP + activation reuse.
            /// The default kernel (`rows_iq2_xxs_v2` takes over for 6-token calls).
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_xxs<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let grid = crate::iqgrid::IQ2XXS_GRID.as_ptr();
                let km = ksigns_mask().as_ptr();
                let rb = cols / 256 * 66;
                let mut r = 0;
                while r + 2 <= nr {
                    let mut acc0 = [_mm256_setzero_ps(); T];
                    let mut acc1 = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p0 = w.as_ptr().add(r * rb + 66 * blk);
                            let p1 = p0.add(rb);
                            let mut tot0 = [_mm256_setzero_si256(); T];
                            let mut tot1 = [_mm256_setzero_si256(); T];
                            for ib in 0..8 {
                                let g0 = std::ptr::read_unaligned(p0.add(2 + 8 * ib) as *const u32);
                                let sg0 = std::ptr::read_unaligned(p0.add(6 + 8 * ib) as *const u32);
                                let aw0 = _mm256_set_epi64x(
                                    *grid.add(((g0 >> 24) & 255) as usize) as i64,
                                    *grid.add(((g0 >> 16) & 255) as usize) as i64,
                                    *grid.add(((g0 >> 8) & 255) as usize) as i64,
                                    *grid.add((g0 & 255) as usize) as i64,
                                );
                                let sm0 = _mm256_set_epi64x(
                                    *km.add(((sg0 >> 21) & 127) as usize) as i64,
                                    *km.add(((sg0 >> 14) & 127) as usize) as i64,
                                    *km.add(((sg0 >> 7) & 127) as usize) as i64,
                                    *km.add((sg0 & 127) as usize) as i64,
                                );
                                let ls0 = _mm256_set1_epi16(2 * (sg0 >> 28) as i16 + 1);

                                let g1 = std::ptr::read_unaligned(p1.add(2 + 8 * ib) as *const u32);
                                let sg1 = std::ptr::read_unaligned(p1.add(6 + 8 * ib) as *const u32);
                                let aw1 = _mm256_set_epi64x(
                                    *grid.add(((g1 >> 24) & 255) as usize) as i64,
                                    *grid.add(((g1 >> 16) & 255) as usize) as i64,
                                    *grid.add(((g1 >> 8) & 255) as usize) as i64,
                                    *grid.add((g1 & 255) as usize) as i64,
                                );
                                let sm1 = _mm256_set_epi64x(
                                    *km.add(((sg1 >> 21) & 127) as usize) as i64,
                                    *km.add(((sg1 >> 14) & 127) as usize) as i64,
                                    *km.add(((sg1 >> 7) & 127) as usize) as i64,
                                    *km.add((sg1 & 127) as usize) as i64,
                                );
                                let ls1 = _mm256_set1_epi16(2 * (sg1 >> 28) as i16 + 1);

                                for j in 0..T {
                                    let xv = ld(tp[j].x.add(256 * blk + 32 * ib));
                                    let x0 = _mm256_sign_epi8(xv, sm0);
                                    let x1 = _mm256_sign_epi8(xv, sm1);
                                    tot0[j] = _mm256_add_epi32(tot0[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, x0), ls0));
                                    tot1[j] = _mm256_add_epi32(tot1[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, x1), ls1));
                                }
                            }
                            let dw0 = _mm256_set1_ps(f16_ld(p0) * 0.125);
                            let dw1 = _mm256_set1_ps(f16_ld(p1) * 0.125);
                            for j in 0..T {
                                let xd = _mm256_broadcast_ss(&*tp[j].d.add(blk));
                                acc0[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0[j]), _mm256_mul_ps(dw0, xd), acc0[j]);
                                acc1[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1[j]), _mm256_mul_ps(dw1, xd), acc1[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe {
                            *out.add(j * os + r) = hsum(acc0[j]);
                            *out.add(j * os + r + 1) = hsum(acc1[j]);
                        }
                    }
                    r += 2;
                }
                while r < nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 66 * blk);
                            let mut tot = [_mm256_setzero_si256(); T];
                            for ib in 0..8 {
                                let g = std::ptr::read_unaligned(p.add(2 + 8 * ib) as *const u32);
                                let sg = std::ptr::read_unaligned(p.add(6 + 8 * ib) as *const u32);
                                let aw = _mm256_set_epi64x(
                                    *grid.add(((g >> 24) & 255) as usize) as i64,
                                    *grid.add(((g >> 16) & 255) as usize) as i64,
                                    *grid.add(((g >> 8) & 255) as usize) as i64,
                                    *grid.add((g & 255) as usize) as i64,
                                );
                                let sm = _mm256_set_epi64x(
                                    *km.add(((sg >> 21) & 127) as usize) as i64,
                                    *km.add(((sg >> 14) & 127) as usize) as i64,
                                    *km.add(((sg >> 7) & 127) as usize) as i64,
                                    *km.add((sg & 127) as usize) as i64,
                                );
                                let ls = _mm256_set1_epi16(2 * (sg >> 28) as i16 + 1);
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), sm);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, x), ls));
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p) * 0.125);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(tot[j]),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))),
                                    acc[j],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                    r += 1;
                }
            }

            /// IQ2_XXS for Haswell/Broadwell-class AVX2 CPUs (plain AVX2, no VNNI), 1 to 4 tokens: the same arithmetic as
            /// `rows_iq2_xxs` (bit-identical results) as one inline-asm block per 256 weights with every register named,
            /// so the compiler cannot reorder, hoist or spill anything inside it. `rows_iq2_xxs` spills ymm registers from
            /// T = 3 up (4, 9, 15, 23, 37 and 47 stack stores at T = 3..8, counted with objdump) and runs 44 uops per 32
            /// weights at T = 1; this one runs 28 (IQ2XXS_ASM_TOKENS, `DSX_CPU_IQ2XXS=asm`). Per group:
            ///  - the grid row is four `vpbroadcastq` loads from the 2 KB table merged by three `vpblendd` (the old kernel
            ///    builds it with `vmovq` + `vpinsrq` + `vinserti128`: three port-5 shuffles);
            ///  - the signs and scales of a chunk of blocks come from `iq2xxs_prep` (as `rows_iq2_xxs_v2`), one broadcast
            ///    load each, and the +-1 byte mask is `vpshufb` + `vpand` + `vpcmpeqb` + `vpor`;
            ///  - each token does `vmovdqu`, `vpsignb`, `vpmaddubsw`, `vpmaddwd`, `vpaddd`; the float step per block is the
            ///    old kernel's (`float(sum) * (d * 0.125 * dx)` fused into the accumulator), so the results do not change.
            /// Xeon E5-2698 v4, `cpubench ab` (best of four interleaved runs, GB/s, default dispatch before -> after): one
            /// thread in L2, T = 1..4: 2.48 -> 3.07, 2.25 -> 2.58, 1.93 -> 2.24, 1.72 -> 1.93; the 6-expert pool streaming from
            /// RAM, T = 1, 18 / 20 / 36 threads: 27.4 -> 29.5, 27.4 -> 29.2, 29.5 -> 36.5 (T = 2: +15%, +17%, +10%).
            /// More than 4 tokens would need a second pass over the row (the decode runs again), which measured no faster
            /// than `rows_iq2_xxs`; those calls (only reachable by forcing the mode) run `rows_iq2_xxs`.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_xxs_asm<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                if T > 4 {
                    return unsafe { rows_iq2_xxs::<T>(w, nr, cols, tp, out, os) };
                }
                const NBC: usize = 32; // blocks prepared at once (8192 columns; longer rows go in chunks)
                let grid = crate::iqgrid::IQ2XXS_GRID.as_ptr();
                let rb = cols / 256 * 66;
                let nb = cols / 256;
                let (ctl, bits, one) = (
                    _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3),
                    _mm256_setr_epi8(
                        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                    ),
                    _mm256_set1_epi8(1),
                );
                let mut scr = std::mem::MaybeUninit::<Iq2Scratch>::uninit();
                let (s, l) = unsafe {
                    let p = scr.as_mut_ptr();
                    ((*p).s.as_mut_ptr(), (*p).l.as_mut_ptr())
                };
                debug_assert!(unsafe { l.offset_from(s) } == 256); // the asm reads the scale dwords 1024 bytes after the sign dwords
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    // plain locals, bound to ymm12..15 by the asm operands: nothing for the compiler to move through the stack
                    let (mut a0, mut a1, mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                    let mut c0 = 0;
                    while c0 < nb {
                        let nbc = (nb - c0).min(NBC);
                        unsafe { iq2xxs_prep(row.add(66 * c0), nbc, s, l) };
                        for i in 0..nbc {
                            unsafe {
                                let b = c0 + i;
                                let p = row.add(66 * b);
                                let dw = f16_ld(p) * 0.125;
                                let mut sc = [0f32; 4];
                                let mut xs = [std::ptr::null::<i8>(); 4];
                                for j in 0..T {
                                    sc[j] = dw * *tp[j].d.add(b);
                                    xs[j] = tp[j].x.add(256 * b);
                                }
                                let (p, sb, sc) = (p.add(2), s.add(8 * i) as *const u32, sc.as_ptr());
                                match T {
                                    1 => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", iq2x_block!(iq2x_g1), iq2x_ep!(5, 12, 0),
                                            p = in(reg) p, sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) sc, x0 = in(reg) xs[0],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            in("ymm9") ctl, in("ymm10") bits, in("ymm11") one,
                                            inout("ymm12") a0,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _,
                                            options(nostack, readonly));
                                    }
                                    2 => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", "vpxor ymm6, ymm6, ymm6\n",
                                            iq2x_block!(iq2x_g2), iq2x_ep!(5, 12, 0), iq2x_ep!(6, 13, 1),
                                            p = in(reg) p, sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) sc,
                                            x0 = in(reg) xs[0], x1 = in(reg) xs[1],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            in("ymm9") ctl, in("ymm10") bits, in("ymm11") one,
                                            inout("ymm12") a0, inout("ymm13") a1,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _, out("ymm6") _,
                                            options(nostack, readonly));
                                    }
                                    3 => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", "vpxor ymm6, ymm6, ymm6\n", "vpxor ymm7, ymm7, ymm7\n",
                                            iq2x_block!(iq2x_g3), iq2x_ep!(5, 12, 0), iq2x_ep!(6, 13, 1), iq2x_ep!(7, 14, 2),
                                            p = in(reg) p, sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) sc,
                                            x0 = in(reg) xs[0], x1 = in(reg) xs[1], x2 = in(reg) xs[2],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            in("ymm9") ctl, in("ymm10") bits, in("ymm11") one,
                                            inout("ymm12") a0, inout("ymm13") a1, inout("ymm14") a2,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                                            options(nostack, readonly));
                                    }
                                    _ => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", "vpxor ymm6, ymm6, ymm6\n", "vpxor ymm7, ymm7, ymm7\n", "vpxor ymm8, ymm8, ymm8\n",
                                            iq2x_block!(iq2x_g4), iq2x_ep!(5, 12, 0), iq2x_ep!(6, 13, 1), iq2x_ep!(7, 14, 2), iq2x_ep!(8, 15, 3),
                                            p = in(reg) p, sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) sc,
                                            x0 = in(reg) xs[0], x1 = in(reg) xs[1], x2 = in(reg) xs[2], x3 = in(reg) xs[3],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            in("ymm9") ctl, in("ymm10") bits, in("ymm11") one,
                                            inout("ymm12") a0, inout("ymm13") a1, inout("ymm14") a2, inout("ymm15") a3,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _, out("ymm6") _, out("ymm7") _, out("ymm8") _,
                                            options(nostack, readonly));
                                    }
                                }
                            }
                        }
                        c0 += nbc;
                    }
                    unsafe {
                        *out.add(r) = hsum(a0);
                        if T > 1 {
                            *out.add(os + r) = hsum(a1);
                        }
                        if T > 2 {
                            *out.add(2 * os + r) = hsum(a2);
                        }
                        if T > 3 {
                            *out.add(3 * os + r) = hsum(a3);
                        }
                    }
                }
            }

            /// IQ1_S (ggml's format and table): per 32 weights four ternary codebook rows (2048 x 8 bytes, L1-resident),
            /// |w| x sign(x, w) by maddubs and madd by the group's 2s + 1; the +-1/8 shift is (2s + 1) x sum(x) from the
            /// per-16 activation sums, kept as a scalar. d per 256-block.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq1_s<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let grid = crate::iqgrid::IQ1S_GRID.as_ptr();
                let rb = cols / 256 * 50;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    let mut accd = [0f32; T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 50 * blk);
                            let mut tot = [_mm256_setzero_si256(); T];
                            let mut dsum = [0i32; T];
                            for ib in 0..8 {
                                let qs = std::ptr::read_unaligned(p.add(2 + 4 * ib) as *const u32) as u64;
                                let qh = std::ptr::read_unaligned(p.add(34 + 2 * ib) as *const u16) as u64;
                                // four 11-bit indices in u16 lanes: low byte from qs, high 3 bits from qh
                                let ix = if $pdep {
                                    _pdep_u64(qs, 0x00ff_00ff_00ff_00ff) | _pdep_u64(qh, 0x0700_0700_0700_0700)
                                } else {
                                    (0..4).fold(0u64, |a, l| a | ((qs >> (8 * l)) & 255) << (16 * l) | ((qh >> (3 * l)) & 7) << (16 * l + 8))
                                };
                                let e = |l: usize| *grid.add((ix >> (16 * l)) as u16 as usize);
                                let lo = _mm_set_epi64x(e(1) as i64, e(0) as i64);
                                let hi = _mm_set_epi64x(e(3) as i64, e(2) as i64);
                                let wv = _mm256_set_m128i(hi, lo);
                                let aw = _mm256_abs_epi8(wv);
                                let l1 = 2 * ((qh >> 12) & 7) as i32 + 1;
                                let ls = _mm256_set1_epi16(l1 as i16);
                                let neg = qh & 0x8000 != 0;
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), wv);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, x), ls));
                                    let sx = *tp[j].s.add(16 * blk + 2 * ib) as i32 + *tp[j].s.add(16 * blk + 2 * ib + 1) as i32;
                                    dsum[j] += if neg { -l1 * sx } else { l1 * sx };
                                }
                            }
                            let dw = f16_ld(p);
                            for j in 0..T {
                                let dd = dw * *tp[j].d.add(blk);
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_set1_ps(dd), acc[j]);
                                accd[j] += dd * 0.125 * dsum[j] as f32;
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) + accd[j] };
                    }
                }
            }

            /// IQ1_S prep for `nb` consecutive 50-byte blocks of one row (layout in `Iq1Blk`): per block the 32 codebook
            /// row indices, the `2 * s + 1` `madd` factors and the signed shift factors of all 8 sub-blocks at once in ymm,
            /// where `rows_iq1_s` extracts them one scalar at a time per sub-block. A `qh` word holds the high 3 bits of
            /// the sub-block's four indices (bits 0..11), its scale s (bits 12..14) and the sign of its +-1/8 shift (bit
            /// 15). The index high bits go to bits 8..10 of each lane by `vpshufb` (a word to its four groups), `vpmullw`
            /// (left shifts by 8, 5 and 2 for groups 0 to 2) and `vpmulhuw` (right shift by 1 for group 3: bits 9..11 to
            /// 8..10), then `& 0x700`, then `| qs`.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq1s_prep(p: *const u8, nb: usize, o: *mut Iq1Blk) {
                let sh0 = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
                let sh1 = _mm256_setr_epi8(
                    8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15,
                );
                let mullo = _mm256_setr_epi16(256, 32, 4, 0, 256, 32, 4, 0, 256, 32, 4, 0, 256, 32, 4, 0);
                let mulhi = _mm256_setr_epi16(0, 0, 0, i16::MIN, 0, 0, 0, i16::MIN, 0, 0, 0, i16::MIN, 0, 0, 0, i16::MIN);
                let m700 = _mm256_set1_epi16(0x0700);
                let (c7, c1) = (_mm_set1_epi16(7), _mm_set1_epi16(1));
                for i in 0..nb {
                    unsafe {
                        let b = p.add(50 * i);
                        let blk = o.add(i);
                        let qh = _mm_loadu_si128(b.add(34) as *const __m128i);
                        let qq = _mm256_broadcastsi128_si256(qh);
                        let hi = |sh: __m256i| {
                            let h = _mm256_shuffle_epi8(qq, sh);
                            _mm256_and_si256(_mm256_or_si256(_mm256_mullo_epi16(h, mullo), _mm256_mulhi_epu16(h, mulhi)), m700)
                        };
                        let q0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(b.add(2) as *const __m128i));
                        let q1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(b.add(18) as *const __m128i));
                        let ix = (&raw mut (*blk).ix) as *mut __m256i;
                        _mm256_store_si256(ix, _mm256_or_si256(q0, hi(sh0)));
                        _mm256_store_si256(ix.add(1), _mm256_or_si256(q1, hi(sh1)));
                        // 2 s + 1, and the same with the sign of bit 15 applied ((x ^ m) - m with m = all ones where it is set)
                        let l1 = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), c7), 1), c1);
                        let neg = _mm_srai_epi16(qh, 15);
                        let cs = _mm_sub_epi16(_mm_xor_si128(l1, neg), neg);
                        // one word per sub-block to a dword holding it twice
                        let (l1d, csd) = (_mm256_cvtepu16_epi32(l1), _mm256_cvtepu16_epi32(cs));
                        _mm256_store_si256((&raw mut (*blk).ls) as *mut __m256i, _mm256_or_si256(l1d, _mm256_slli_epi32(l1d, 16)));
                        _mm256_store_si256((&raw mut (*blk).cd) as *mut __m256i, _mm256_or_si256(csd, _mm256_slli_epi32(csd, 16)));
                    }
                }
            }

            /// The shift terms of one 256-weight block for the tokens 0..T: i32 lane j (0 for j >= T) is the sum over the 8
            /// sub-blocks of `cd` x (token j's two per-16 activation sums), which is exactly `rows_iq1_s`'s scalar
            /// `dsum[j]`: integer arithmetic, so the order of the sums cannot matter. One `madd` per token, then the
            /// lanes of up to four tokens are folded together by two rounds of `hadd`.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq1s_dsum<const T: usize>(tp: &[Tok; MAX_T], blk: usize, cd: __m256i) -> __m256i {
                let m = |j: usize| {
                    if j < T { unsafe { _mm256_madd_epi16(_mm256_loadu_si256(tp[j].s.add(16 * blk) as *const __m256i), cd) } } else { _mm256_setzero_si256() }
                };
                // tokens a..a+3: after the two rounds dword j of the low lane is token a + j's sum of its lanes 0..3 and the
                // high lane's is lanes 4..7
                let fold = |a: usize| {
                    let h = _mm256_hadd_epi32(_mm256_hadd_epi32(m(a), m(a + 1)), _mm256_hadd_epi32(m(a + 2), m(a + 3)));
                    _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1))
                };
                _mm256_set_m128i(if T > 4 { fold(4) } else { _mm_setzero_si128() }, fold(0))
            }

            /// `accd + (dd * 0.125) * float(ds)` per lane: the reference kernel's `accd[j] += dd * 0.125 * dsum[j] as f32`
            /// (the same multiplications in the same order, no fused multiply-add), for the shift terms of all tokens.
            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn iq1s_shift(accd: __m256, dd: __m256, ds: __m256i) -> __m256 {
                _mm256_add_ps(accd, _mm256_mul_ps(_mm256_mul_ps(dd, _mm256_set1_ps(0.125)), _mm256_cvtepi32_ps(ds)))
            }

            /// IQ1_S, the multi-token kernel for 1 to 8 tokens: the same arithmetic as `rows_iq1_s` (bit-identical results;
            /// test `iq1s_kernels_bit_identical_to_reference`) with the per-sub-block work that does not depend on the
            /// token moved out of the token loop:
            ///  - indices, scales and shift signs of a chunk of blocks come from `iq1s_prep`, 8 sub-blocks at once, where
            ///    the reference kernel recomputes them with scalar shifts per sub-block;
            ///  - the codebook rows of a sub-block are decoded once for all tokens (written as four broadcasts and three
            ///    blends; LLVM lowers them to four `vmovq`, two `vpunpcklqdq` and a `vinserti128`, as the reference kernel's
            ///    `_mm_set_epi64x` pairs come out too: `rows_iq1_s_asm` is the one that pins the shuffle-free form);
            ///  - the +-1/8 shift of a block is one `madd` per token against `Iq1Blk::cd` and one `hadd` fold for all tokens
            ///    (`iq1s_dsum`), where the reference kernel runs a scalar multiply-add chain per token and sub-block.
            /// The sub-block loop has an opaque trip count: unrolled, LLVM hoists the decodes of the whole block ahead of the
            /// math and spills them (see `rows_iq2_xxs_v2`).
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq1_s_v2<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                const NBC: usize = 16; // blocks prepared at once (4096 columns; longer rows go in chunks)
                let grid = crate::iqgrid::IQ1S_GRID.as_ptr();
                let (rb, nb) = (cols / 256 * 50, cols / 256);
                let mut scr = std::mem::MaybeUninit::<[Iq1Blk; NBC]>::uninit();
                let sp = scr.as_mut_ptr() as *mut Iq1Blk;
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    let mut acc = [_mm256_setzero_ps(); T];
                    let mut accd = _mm256_setzero_ps();
                    let mut c0 = 0;
                    while c0 < nb {
                        let nbc = (nb - c0).min(NBC);
                        unsafe { iq1s_prep(row.add(50 * c0), nbc, sp) };
                        for i in 0..nbc {
                            unsafe {
                                let blk = c0 + i;
                                let bp = sp.add(i);
                                let (ix, ls) = ((&raw const (*bp).ix) as *const u16, (&raw const (*bp).ls) as *const u32);
                                let xp: [*const i8; T] = std::array::from_fn(|j| tp[j].x.add(256 * blk));
                                let mut tot = [_mm256_setzero_si256(); T];
                                for g in 0..std::hint::black_box(8usize) {
                                    let e = |l: usize| _mm256_set1_epi64x(*grid.add(*ix.add(4 * g + l) as usize) as i64);
                                    let wv = _mm256_blend_epi32(_mm256_blend_epi32(e(0), e(1), 0xCC), _mm256_blend_epi32(e(2), e(3), 0xCC), 0xF0);
                                    let aw = _mm256_abs_epi8(wv);
                                    let lsv = _mm256_set1_epi32(*ls.add(g) as i32);
                                    for j in 0..T {
                                        let x = _mm256_sign_epi8(ld(xp[j].add(32 * g)), wv);
                                        tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, x), lsv));
                                    }
                                }
                                let dw = f16_ld(row.add(50 * blk));
                                let mut sc = [0f32; 8];
                                for j in 0..T {
                                    sc[j] = dw * *tp[j].d.add(blk);
                                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_set1_ps(sc[j]), acc[j]);
                                }
                                let dd = _mm256_setr_ps(sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]);
                                accd = iq1s_shift(accd, dd, iq1s_dsum::<T>(tp, blk, _mm256_load_si256((&raw const (*bp).cd) as *const __m256i)));
                            }
                        }
                        c0 += nbc;
                    }
                    let mut sd = [0f32; 8];
                    unsafe { _mm256_storeu_ps(sd.as_mut_ptr(), accd) };
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) + sd[j] };
                    }
                }
            }

            /// IQ1_S for Haswell/Broadwell-class AVX2 CPUs (plain AVX2, no VNNI), 1 to 4 tokens: the arithmetic of
            /// `rows_iq1_s_v2` (and so of `rows_iq1_s`, bit for bit) with the 256-weight main loop as one inline-asm block
            /// per token count, every register named, so the compiler cannot reorder, hoist or spill anything in it. The
            /// registers are fixed: ymm0..3 temporaries, ymm5..8 the token sums of the block, ymm12..15 the float
            /// accumulators (plain locals bound to them by the operands), and 9 general registers at most. Per sub-block of
            /// 32 weights `iq1s_dec!` is 13 instructions, each token adds 5 (`iq2x_tok!`); the epilogue per block and token is
            /// the reference kernel's `float(sum) * (d * dx)` fused into the accumulator. The +-1/8 shift term, which has
            /// no per-sub-block work in the asm, is added per block outside it (`iq1s_dsum`, `iq1s_shift`).
            /// More than 4 tokens would not fit the token sums in the registers; those calls (only reachable by forcing the
            /// mode) run `rows_iq1_s_v2`.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq1_s_asm<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                if T > 4 {
                    return unsafe { rows_iq1_s_v2::<T>(w, nr, cols, tp, out, os) };
                }
                const NBC: usize = 16; // blocks prepared at once (4096 columns; longer rows go in chunks)
                let grid = crate::iqgrid::IQ1S_GRID.as_ptr();
                let (rb, nb) = (cols / 256 * 50, cols / 256);
                let mut scr = std::mem::MaybeUninit::<[Iq1Blk; NBC]>::uninit();
                let sp = scr.as_mut_ptr() as *mut Iq1Blk;
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    // plain locals, bound to ymm12..15 by the asm operands: nothing for the compiler to move through the stack
                    let (mut a0, mut a1, mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                    let mut accd = _mm256_setzero_ps();
                    let mut c0 = 0;
                    while c0 < nb {
                        let nbc = (nb - c0).min(NBC);
                        unsafe { iq1s_prep(row.add(50 * c0), nbc, sp) };
                        for i in 0..nbc {
                            unsafe {
                                let blk = c0 + i;
                                let sb = sp.add(i);
                                let dw = f16_ld(row.add(50 * blk));
                                let mut sc = [0f32; 4];
                                let mut xs = [std::ptr::null::<i8>(); 4];
                                for j in 0..T {
                                    sc[j] = dw * *tp[j].d.add(blk);
                                    xs[j] = tp[j].x.add(256 * blk);
                                }
                                let scp = sc.as_ptr();
                                match T {
                                    1 => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", iq2x_block!(iq1s_g1), iq2x_ep!(5, 12, 0),
                                            sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) scp, x0 = in(reg) xs[0],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            inout("ymm12") a0,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _,
                                            options(nostack, readonly));
                                    }
                                    2 => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", "vpxor ymm6, ymm6, ymm6\n",
                                            iq2x_block!(iq1s_g2), iq2x_ep!(5, 12, 0), iq2x_ep!(6, 13, 1),
                                            sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) scp,
                                            x0 = in(reg) xs[0], x1 = in(reg) xs[1],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            inout("ymm12") a0, inout("ymm13") a1,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _, out("ymm6") _,
                                            options(nostack, readonly));
                                    }
                                    3 => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", "vpxor ymm6, ymm6, ymm6\n", "vpxor ymm7, ymm7, ymm7\n",
                                            iq2x_block!(iq1s_g3), iq2x_ep!(5, 12, 0), iq2x_ep!(6, 13, 1), iq2x_ep!(7, 14, 2),
                                            sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) scp,
                                            x0 = in(reg) xs[0], x1 = in(reg) xs[1], x2 = in(reg) xs[2],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            inout("ymm12") a0, inout("ymm13") a1, inout("ymm14") a2,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                                            options(nostack, readonly));
                                    }
                                    _ => {
                                        asm!("vpxor ymm5, ymm5, ymm5\n", "vpxor ymm6, ymm6, ymm6\n", "vpxor ymm7, ymm7, ymm7\n", "vpxor ymm8, ymm8, ymm8\n",
                                            iq2x_block!(iq1s_g4), iq2x_ep!(5, 12, 0), iq2x_ep!(6, 13, 1), iq2x_ep!(7, 14, 2), iq2x_ep!(8, 15, 3),
                                            sb = in(reg) sb, grid = in(reg) grid, sc = in(reg) scp,
                                            x0 = in(reg) xs[0], x1 = in(reg) xs[1], x2 = in(reg) xs[2], x3 = in(reg) xs[3],
                                            i0 = out(reg) _, i1 = out(reg) _,
                                            inout("ymm12") a0, inout("ymm13") a1, inout("ymm14") a2, inout("ymm15") a3,
                                            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _, out("ymm6") _, out("ymm7") _, out("ymm8") _,
                                            options(nostack, readonly));
                                    }
                                }
                                // The scales are read back from memory: the asm clobbers 8 of the 16 ymm registers, the four
                                // accumulators and `accd` live across it, and holding the scales there too would spill one.
                                let s = |j: usize| std::ptr::read_volatile(scp.add(j));
                                let dd = _mm256_setr_ps(s(0), s(1), s(2), s(3), 0.0, 0.0, 0.0, 0.0);
                                accd = iq1s_shift(accd, dd, iq1s_dsum::<T>(tp, blk, _mm256_load_si256((&raw const (*sb).cd) as *const __m256i)));
                            }
                        }
                        c0 += nbc;
                    }
                    let mut sd = [0f32; 8];
                    unsafe {
                        _mm256_storeu_ps(sd.as_mut_ptr(), accd);
                        *out.add(r) = hsum(a0) + sd[0];
                        if T > 1 {
                            *out.add(os + r) = hsum(a1) + sd[1];
                        }
                        if T > 2 {
                            *out.add(2 * os + r) = hsum(a2) + sd[2];
                        }
                        if T > 3 {
                            *out.add(3 * os + r) = hsum(a3) + sd[3];
                        }
                    }
                }
            }

            /// IQ1_S for one token on Haswell/Broadwell-class AVX2 CPUs (`DSX_CPU_IQ1S=t1`; other token counts run
            /// `rows_iq1_s_asm`): the arithmetic of `rows_iq1_s_asm::<1>`, bit for bit, with two changes that follow
            /// from where the time goes. llvm-mca's Broadwell model puts the compiled `rows_iq1_s_asm::<1>` at 187 uops per
            /// 256-weight block in the main loop plus 51 in `iq1s_prep`, 3.97 uops per cycle: it is bound by the 4-wide
            /// issue (the 80 loads per block are 40 cycles on two ports, the issue is 59.5), not by a port or by the
            /// registers (it leaves 8 of 16 ymm unused, which is irrelevant at this IPC), so a second row sharing the
            /// activation load would save 1 uop in 18. What is not the sub-block work is 35 uops per block there
            /// (vinsertps/vshufps/vmovss assembling a 4-lane scale vector for one token, the scale stored and read back
            /// through memory, a generic hadd fold of three zero token lanes), and this kernel takes them out:
            ///  - the block's epilogue and its +-1/8 shift term are in the asm block: `float(sum)` fused into the
            ///    accumulator by the scale `dd` (one `vbroadcastss` from the register it is passed in), and the shift
            ///    term as one `madd` against `Iq1Blk::cd`, the eight lanes summed by a three-step shuffle ladder, then
            ///    `accd += (dd * 0.125) * float(sum)` as the same three scalar ops, in the same order and operands, as
            ///    `iq1s_shift` (no fusing), `accd` and `0.125` living in xmm13 and xmm15;
            ///  - the 800 bytes of weights after this chunk (14 lines, from any alignment) are software-prefetched before
            ///    this chunk is prepared and consumed, so the pool's streams do not wait for the hardware prefetcher to
            ///    restart at every 4 KB page (it does not cross one; a page holds 82 blocks of 50 bytes, 5 chunks).
            ///
            /// The integer sums and every float step are the reference kernel's, so the result is bit-identical (test
            /// `iq1s_kernels_bit_identical_to_reference`). Modelled, not measured: `cpubench ab iq1s` with
            /// `CPUB_IQ1S_OLD=asm CPUB_IQ1S_NEW=t1` is the A/B.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq1_s_t1<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                if T != 1 {
                    return unsafe { rows_iq1_s_asm::<T>(w, nr, cols, tp, out, os) };
                }
                const NBC: usize = 16; // blocks prepared at once (4096 columns; longer rows go in chunks)
                const PF_LINES: usize = (NBC * 50).div_ceil(64) + 1; // cache lines 800 bytes span from any alignment
                let grid = crate::iqgrid::IQ1S_GRID.as_ptr();
                let (rb, nb) = (cols / 256 * 50, cols / 256);
                let mut scr = std::mem::MaybeUninit::<[Iq1Blk; NBC]>::uninit();
                let sp = scr.as_mut_ptr() as *mut Iq1Blk;
                let t0 = &tp[0];
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    // bound to ymm12 / xmm13 by the asm operands: nothing for the compiler to move through the stack
                    let mut a0 = _mm256_setzero_ps();
                    let mut accd = 0f32;
                    let mut c0 = 0;
                    while c0 < nb {
                        let nbc = (nb - c0).min(NBC);
                        // the 16 blocks after this chunk: this row's next chunk, or past the row's end whatever follows it (the
                        // next row's start when the row is a multiple of 16 blocks long; a prefetch of an unmapped address is
                        // dropped); wrapping_add, as the address may leave `w`
                        let next = row.wrapping_add(50 * (c0 + NBC));
                        for k in 0..PF_LINES {
                            _mm_prefetch::<_MM_HINT_T0>(next.wrapping_add(64 * k) as *const i8);
                        }
                        unsafe { iq1s_prep(row.add(50 * c0), nbc, sp) };
                        for i in 0..nbc {
                            unsafe {
                                let blk = c0 + i;
                                let sb = sp.add(i);
                                let dd = f16_ld(row.add(50 * blk)) * *t0.d.add(blk);
                                asm!("vpxor ymm5, ymm5, ymm5\n", iq2x_block!(iq1s_g1),
                                    // float(sum) * dd into the accumulator
                                    "vcvtdq2ps ymm5, ymm5\n",
                                    "vbroadcastss ymm0, xmm4\n",
                                    "vfmadd231ps ymm12, ymm5, ymm0\n",
                                    // the shift term: sum over the 8 sub-blocks of cd x (the two per-16 activation sums), the
                                    // 8 lanes added by shuffles (all four lanes of xmm1 end up holding the total), then
                                    // accd += (dd * 0.125) * float(total)
                                    "vmovdqa ymm1, ymmword ptr [{sb} + 96]\n",
                                    "vpmaddwd ymm1, ymm1, ymmword ptr [{ssum}]\n",
                                    "vextracti128 xmm2, ymm1, 1\n",
                                    "vpaddd xmm1, xmm1, xmm2\n",
                                    "vpshufd xmm2, xmm1, 0x4E\n",
                                    "vpaddd xmm1, xmm1, xmm2\n",
                                    "vpshufd xmm2, xmm1, 0xB1\n",
                                    "vpaddd xmm1, xmm1, xmm2\n",
                                    "vcvtdq2ps xmm1, xmm1\n",
                                    "vmulss xmm2, xmm4, xmm15\n",
                                    "vmulss xmm1, xmm2, xmm1\n",
                                    "vaddss xmm13, xmm13, xmm1\n",
                                    sb = in(reg) sb, grid = in(reg) grid, ssum = in(reg) t0.s.add(16 * blk), x0 = in(reg) t0.x.add(256 * blk),
                                    i0 = out(reg) _, i1 = out(reg) _,
                                    in("xmm4") dd, in("xmm15") 0.125f32,
                                    inout("ymm12") a0, inout("xmm13") accd,
                                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm5") _,
                                    options(nostack, readonly));
                            }
                        }
                        c0 += nbc;
                    }
                    unsafe { *out.add(r) = hsum(a0) + accd };
                }
            }

            /// IQ1_S in the R2 format (`IQ1S_R2_BLOCK`; rows from `repack_iq1s_r2`), 1 to 8 tokens: the integer sums, the float
            /// steps and the +-1/8 shift of `rows_iq1_s` on the same weights, so the same bits (test
            /// `iq1s_r2_kernel_bit_identical_to_reference`), with no codebook lookup:
            ///  - the 64 code bytes of a block are two ymm loads; plane k of half h (sub-block 4 h + k) is `qs & 3` / `qs & 0xC`
            ///    of the load or of its `>> 4` (one shift for four planes), and one `vpshufb` turns it into the sub-block's
            ///    weight bytes `15 + (2 s + 1) g` (0 to 30) from the 16-byte `IQ1S_R2_LUT` row the meta byte selects (one
            ///    broadcast load): the `2 s + 1` factor is already in the byte, so there is no per-sub-block `madd` either;
            ///  - per token a half block is four `vpmaddubsw` of those bytes with the activations (a memory operand), added as
            ///    i16 (|sum| <= 4 x 2 x 30 x 128 < 32768), and one `vpmaddwd` by ones widens it to the i32 lanes;
            ///  - the bias is taken out by starting the lanes at `QActRaw::r2_corr`'s `-15 * sum(x)` (exact: the lanes then hold
            ///    `rows_iq1_s`'s sums, lane i the weights 4 i..4 i + 4 of every sub-block);
            ///  - the shift term is `rows_iq1_s_v2`'s (`iq1s_dsum`, `iq1s_shift`) on a `cd` vector built from the meta bytes.
            ///
            /// Wave 18A (`DSX_WAVE18A` `r2t`, T = 5..8) / Wave 19A (`DSX_WAVE19A` `r2t24`, T = 2..4): the row-pair kernel
            /// runs where `r2_pair_for(T)` says so, and the unchanged `rows_iq1_s_r2_one_row` otherwise (T = 1 by default,
            /// `DSX_WAVE18A=0`, `DSX_WAVE19A=0`, or variant 1). The kernel
            /// is compute-bound at T > 4 on Broadwell-class AVX2 (vpmaddubsw and vpmaddwd are port 0 only), and one row x 8
            /// tokens spilled 34 `vmovups` (llvm-mca: 113.5 cycles a block, p0 104 uops). Two rows at a time through the
            /// one-row register plan decode once per row pair and read each token's activations once for both rows; the f32
            /// accumulators are kept in volatile scratch (one load and store each per token and block), so the weight
            /// vectors and activation loads outweigh the register file less (llvm-mca: 82 cycles a block). One thread in L2:
            /// +20% at T = 7 and 8, +0 to +18% at T = 5 and 6 across runs; Wave 19A `r2t24` screening: T = 2..4 +0..18% in
            /// L2 and +3..13% on the 36-thread pool streaming from RAM (measured on the shared rig). Variant 1 is the
            /// pre-Wave-18A kernel (A/B).
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq1_s_r2<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                if !r2_pair_for(T) {
                    return unsafe { rows_iq1_s_r2_one_row::<T>(w, nr, cols, tp, out, os) };
                }
                // row pairs through the same block, the f32 accumulators in volatile scratch
                let (nb, rb) = (cols / QK, iq1s_r2_row_bytes(cols));
                let (m3, mc, ones) = (_mm256_set1_epi8(3), _mm256_set1_epi8(0x0c), _mm256_set1_epi16(1));
                let (m0f, sls) = (_mm_set1_epi8(0x0f), _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15));
                let lut = [IQ1S_R2_LUT[0].as_ptr(), IQ1S_R2_LUT[1].as_ptr()];
                let mut acc_store = std::mem::MaybeUninit::<[__m256; 2 * MAX_T]>::uninit();
                let accp = acc_store.as_mut_ptr() as *mut __m256;
                for r in (0..nr).step_by(2) {
                    let row0 = unsafe { w.as_ptr().add(r * rb) };
                    let row1 = unsafe { w.as_ptr().add((r + 1).min(nr - 1) * rb) };
                    let zero = _mm256_setzero_ps();
                    for j in 0..2 * T {
                        unsafe { std::ptr::write_volatile(accp.add(j), zero) };
                    }
                    let mut accd0 = zero;
                    let mut accd1 = zero;
                    for blk in 0..nb {
                        unsafe {
                            let p0 = row0.add(IQ1S_R2_BLOCK * blk);
                            let p1 = row1.add(IQ1S_R2_BLOCK * blk);
                            // the hardware prefetcher restarts at every 4 KB page: keep both rows' next 900 bytes coming
                            // (`wrapping_add`: the address may leave `w`, and a prefetch of an unmapped line is dropped)
                            _mm_prefetch::<_MM_HINT_T0>(p0.wrapping_add(12 * IQ1S_R2_BLOCK) as *const i8);
                            _mm_prefetch::<_MM_HINT_T0>(p0.wrapping_add(12 * IQ1S_R2_BLOCK + 64) as *const i8);
                            _mm_prefetch::<_MM_HINT_T0>(p1.wrapping_add(12 * IQ1S_R2_BLOCK) as *const i8);
                            _mm_prefetch::<_MM_HINT_T0>(p1.wrapping_add(12 * IQ1S_R2_BLOCK + 64) as *const i8);
                            let mut tot0: [__m256i; T] = std::array::from_fn(|j| _mm256_loadu_si256(tp[j].o.add(8 * blk) as *const __m256i));
                            let mut tot1: [__m256i; T] = std::array::from_fn(|j| _mm256_loadu_si256(tp[j].o.add(8 * blk) as *const __m256i));
                            for h in 0..2usize {
                                let u_of = |p: *const u8| -> [__m256i; 4] {
                                    let q = _mm256_loadu_si256(p.add(10 + 32 * h) as *const __m256i);
                                    let hi = _mm256_srli_epi16(q, 4);
                                    let ix = [_mm256_and_si256(q, m3), _mm256_and_si256(q, mc), _mm256_and_si256(hi, m3), _mm256_and_si256(hi, mc)];
                                    std::array::from_fn(|k| {
                                        let row16 = lut[k & 1].add(*p.add(2 + 4 * h + k) as usize) as *const __m128i;
                                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(row16)), ix[k])
                                    })
                                };
                                let u0 = u_of(p0);
                                let u1 = u_of(p1);
                                for j in 0..T {
                                    let x = tp[j].x.add(256 * blk + 128 * h);
                                    let (x0, x1, x2, x3) = (ld(x), ld(x.add(32)), ld(x.add(64)), ld(x.add(96)));
                                    let a0 = _mm256_add_epi16(
                                        _mm256_add_epi16(_mm256_maddubs_epi16(u0[0], x0), _mm256_maddubs_epi16(u0[1], x1)),
                                        _mm256_add_epi16(_mm256_maddubs_epi16(u0[2], x2), _mm256_maddubs_epi16(u0[3], x3)),
                                    );
                                    tot0[j] = _mm256_add_epi32(tot0[j], _mm256_madd_epi16(a0, ones));
                                    let a1 = _mm256_add_epi16(
                                        _mm256_add_epi16(_mm256_maddubs_epi16(u1[0], x0), _mm256_maddubs_epi16(u1[1], x1)),
                                        _mm256_add_epi16(_mm256_maddubs_epi16(u1[2], x2), _mm256_maddubs_epi16(u1[3], x3)),
                                    );
                                    tot1[j] = _mm256_add_epi32(tot1[j], _mm256_madd_epi16(a1, ones));
                                }
                            }
                            let dw0 = f16_ld(p0);
                            let dw1 = f16_ld(p1);
                            let mut sc0 = [0f32; 8];
                            let mut sc1 = [0f32; 8];
                            for j in 0..T {
                                let d = *tp[j].d.add(blk);
                                sc0[j] = dw0 * d;
                                sc1[j] = dw1 * d;
                                let a = std::ptr::read_volatile(accp.add(j));
                                let a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0[j]), _mm256_set1_ps(sc0[j]), a);
                                std::ptr::write_volatile(accp.add(j), a);
                                let b = std::ptr::read_volatile(accp.add(T + j));
                                let b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1[j]), _mm256_set1_ps(sc1[j]), b);
                                std::ptr::write_volatile(accp.add(T + j), b);
                            }
                            let cd = |p: *const u8| -> __m256i {
                                let nib = _mm_and_si128(_mm_srli_epi16(_mm_loadl_epi64(p.add(2) as *const __m128i), 4), m0f);
                                let c = _mm_cvtepi8_epi16(_mm_shuffle_epi8(sls, nib));
                                _mm256_set_m128i(_mm_unpackhi_epi16(c, c), _mm_unpacklo_epi16(c, c))
                            };
                            let dd0 = _mm256_setr_ps(sc0[0], sc0[1], sc0[2], sc0[3], sc0[4], sc0[5], sc0[6], sc0[7]);
                            let dd1 = _mm256_setr_ps(sc1[0], sc1[1], sc1[2], sc1[3], sc1[4], sc1[5], sc1[6], sc1[7]);
                            accd0 = iq1s_shift(accd0, dd0, iq1s_dsum::<T>(tp, blk, cd(p0)));
                            accd1 = iq1s_shift(accd1, dd1, iq1s_dsum::<T>(tp, blk, cd(p1)));
                        }
                    }
                    let mut sd0 = [0f32; 8];
                    let mut sd1 = [0f32; 8];
                    unsafe {
                        _mm256_storeu_ps(sd0.as_mut_ptr(), accd0);
                        _mm256_storeu_ps(sd1.as_mut_ptr(), accd1);
                    }
                    for j in 0..T {
                        let a = unsafe { std::ptr::read_volatile(accp.add(j)) };
                        unsafe { *out.add(j * os + r) = hsum(a) + sd0[j] };
                        if r + 1 < nr {
                            let b = unsafe { std::ptr::read_volatile(accp.add(T + j)) };
                            unsafe { *out.add(j * os + r + 1) = hsum(b) + sd1[j] };
                        }
                    }
                }
            }

            /// `rows_iq1_s_r2` for T = 1 (and every T the flags leave on the one-row path: `DSX_WAVE18A=0` above T = 4,
            /// `DSX_WAVE19A` `r2t24` off): one row at a time, the per-token i32 block sums and f32 accumulators in registers.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq1_s_r2_one_row<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let (nb, rb) = (cols / QK, iq1s_r2_row_bytes(cols));
                let (m3, mc, ones) = (_mm256_set1_epi8(3), _mm256_set1_epi8(0x0c), _mm256_set1_epi16(1));
                let (m0f, sls) = (_mm_set1_epi8(0x0f), _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15));
                let lut = [IQ1S_R2_LUT[0].as_ptr(), IQ1S_R2_LUT[1].as_ptr()];
                for r in 0..nr {
                    let row = unsafe { w.as_ptr().add(r * rb) };
                    let mut acc = [_mm256_setzero_ps(); T];
                    let mut accd = _mm256_setzero_ps();
                    for blk in 0..nb {
                        unsafe {
                            let p = row.add(IQ1S_R2_BLOCK * blk);
                            // the hardware prefetcher restarts at every 4 KB page: keep the row's next 900 bytes coming
                            // (`wrapping_add`: the address may leave `w`, and a prefetch of an unmapped line is dropped)
                            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(12 * IQ1S_R2_BLOCK) as *const i8);
                            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(12 * IQ1S_R2_BLOCK + 64) as *const i8);
                            let mut tot: [__m256i; T] = std::array::from_fn(|j| _mm256_loadu_si256(tp[j].o.add(8 * blk) as *const __m256i));
                            for h in 0..2usize {
                                let q = _mm256_loadu_si256(p.add(10 + 32 * h) as *const __m256i);
                                let hi = _mm256_srli_epi16(q, 4);
                                let ix = [_mm256_and_si256(q, m3), _mm256_and_si256(q, mc), _mm256_and_si256(hi, m3), _mm256_and_si256(hi, mc)];
                                let u: [__m256i; 4] = std::array::from_fn(|k| {
                                    let row16 = lut[k & 1].add(*p.add(2 + 4 * h + k) as usize) as *const __m128i;
                                    _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(row16)), ix[k])
                                });
                                for j in 0..T {
                                    let x = tp[j].x.add(256 * blk + 128 * h);
                                    let a = _mm256_add_epi16(
                                        _mm256_add_epi16(_mm256_maddubs_epi16(u[0], ld(x)), _mm256_maddubs_epi16(u[1], ld(x.add(32)))),
                                        _mm256_add_epi16(_mm256_maddubs_epi16(u[2], ld(x.add(64))), _mm256_maddubs_epi16(u[3], ld(x.add(96)))),
                                    );
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(a, ones));
                                }
                            }
                            // cd: +-(2 s + 1) twice per sub-block (i16 words 2 ib, 2 ib + 1), from the meta bytes' (sign, s) nibbles
                            let nib = _mm_and_si128(_mm_srli_epi16(_mm_loadl_epi64(p.add(2) as *const __m128i), 4), m0f);
                            let c = _mm_cvtepi8_epi16(_mm_shuffle_epi8(sls, nib));
                            let cd = _mm256_set_m128i(_mm_unpackhi_epi16(c, c), _mm_unpacklo_epi16(c, c));
                            let dw = f16_ld(p);
                            let mut sc = [0f32; 8];
                            for j in 0..T {
                                sc[j] = dw * *tp[j].d.add(blk);
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_set1_ps(sc[j]), acc[j]);
                            }
                            let dd = _mm256_setr_ps(sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]);
                            accd = iq1s_shift(accd, dd, iq1s_dsum::<T>(tp, blk, cd));
                        }
                    }
                    let mut sd = [0f32; 8];
                    unsafe { _mm256_storeu_ps(sd.as_mut_ptr(), accd) };
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) + sd[j] };
                    }
                }
            }

            /// IQ2_XS: 4 KB L1d grid + 1 KB L1d sign-byte mask table (eliminating 6 vector sign-expansion ops/sub-block)
            /// and 2-row register-blocked inner loop.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_xs<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let grid = crate::iqgrid::IQ2XS_GRID.as_ptr();
                let km = ksigns_mask().as_ptr();
                let rb = cols / 256 * 74;
                // i16 lane l of the scale vector: byte 2 ib (low 8 lanes = first 16 weights) or 2 ib + 1, high byte zero
                let lsi = _mm256_set_epi64x(0x8001_8001_8001_8001u64 as i64, 0x8001_8001_8001_8001u64 as i64, 0x8000_8000_8000_8000u64 as i64, 0x8000_8000_8000_8000u64 as i64);
                let mut r = 0;
                while r + 2 <= nr {
                    let mut acc0 = [_mm256_setzero_ps(); T];
                    let mut acc1 = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p0 = w.as_ptr().add(r * rb + 74 * blk);
                            let p1 = p0.add(rb);
                            let mut tot0 = [_mm256_setzero_si256(); T];
                            let mut tot1 = [_mm256_setzero_si256(); T];
                            let mk_lsb = |p: *const u8| {
                                let sc8 = _mm_loadl_epi64(p.add(66) as *const __m128i);
                                let m = _mm_set1_epi8(15);
                                let v = _mm_unpacklo_epi8(_mm_and_si128(sc8, m), _mm_and_si128(_mm_srli_epi16(sc8, 4), m));
                                _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)))
                            };
                            let lsb0 = mk_lsb(p0);
                            let lsb1 = mk_lsb(p1);
                            for ib in 0..8 {
                                let q0 = std::ptr::read_unaligned(p0.add(2 + 8 * ib) as *const u64);
                                let wv0 = _mm256_set_epi64x(
                                    *grid.add(((q0 >> 48) & 511) as usize) as i64,
                                    *grid.add(((q0 >> 32) & 511) as usize) as i64,
                                    *grid.add(((q0 >> 16) & 511) as usize) as i64,
                                    *grid.add((q0 & 511) as usize) as i64,
                                );
                                let sm0 = _mm256_set_epi64x(
                                    *km.add(((q0 >> 57) & 127) as usize) as i64,
                                    *km.add(((q0 >> 41) & 127) as usize) as i64,
                                    *km.add(((q0 >> 25) & 127) as usize) as i64,
                                    *km.add(((q0 >> 9) & 127) as usize) as i64,
                                );
                                let lsh = _mm256_add_epi8(lsi, _mm256_set1_epi8(2 * ib as i8));
                                let ls0 = _mm256_shuffle_epi8(lsb0, lsh);

                                let q1 = std::ptr::read_unaligned(p1.add(2 + 8 * ib) as *const u64);
                                let wv1 = _mm256_set_epi64x(
                                    *grid.add(((q1 >> 48) & 511) as usize) as i64,
                                    *grid.add(((q1 >> 32) & 511) as usize) as i64,
                                    *grid.add(((q1 >> 16) & 511) as usize) as i64,
                                    *grid.add((q1 & 511) as usize) as i64,
                                );
                                let sm1 = _mm256_set_epi64x(
                                    *km.add(((q1 >> 57) & 127) as usize) as i64,
                                    *km.add(((q1 >> 41) & 127) as usize) as i64,
                                    *km.add(((q1 >> 25) & 127) as usize) as i64,
                                    *km.add(((q1 >> 9) & 127) as usize) as i64,
                                );
                                let ls1 = _mm256_shuffle_epi8(lsb1, lsh);

                                for j in 0..T {
                                    let xv = ld(tp[j].x.add(256 * blk + 32 * ib));
                                    let x0 = _mm256_sign_epi8(xv, sm0);
                                    let x1 = _mm256_sign_epi8(xv, sm1);
                                    tot0[j] = _mm256_add_epi32(tot0[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv0, x0), ls0));
                                    tot1[j] = _mm256_add_epi32(tot1[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv1, x1), ls1));
                                }
                            }
                            let dw0 = _mm256_set1_ps(f16_ld(p0) * 0.125);
                            let dw1 = _mm256_set1_ps(f16_ld(p1) * 0.125);
                            for j in 0..T {
                                let xd = _mm256_broadcast_ss(&*tp[j].d.add(blk));
                                acc0[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0[j]), _mm256_mul_ps(dw0, xd), acc0[j]);
                                acc1[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1[j]), _mm256_mul_ps(dw1, xd), acc1[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe {
                            *out.add(j * os + r) = hsum(acc0[j]);
                            *out.add(j * os + r + 1) = hsum(acc1[j]);
                        }
                    }
                    r += 2;
                }
                while r < nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 74 * blk);
                            let mut tot = [_mm256_setzero_si256(); T];
                            let lsb = {
                                let sc8 = _mm_loadl_epi64(p.add(66) as *const __m128i);
                                let m = _mm_set1_epi8(15);
                                let v = _mm_unpacklo_epi8(_mm_and_si128(sc8, m), _mm_and_si128(_mm_srli_epi16(sc8, 4), m));
                                _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)))
                            };
                            for ib in 0..8 {
                                let q = std::ptr::read_unaligned(p.add(2 + 8 * ib) as *const u64);
                                let wv = _mm256_set_epi64x(
                                    *grid.add(((q >> 48) & 511) as usize) as i64,
                                    *grid.add(((q >> 32) & 511) as usize) as i64,
                                    *grid.add(((q >> 16) & 511) as usize) as i64,
                                    *grid.add((q & 511) as usize) as i64,
                                );
                                let sm = _mm256_set_epi64x(
                                    *km.add(((q >> 57) & 127) as usize) as i64,
                                    *km.add(((q >> 41) & 127) as usize) as i64,
                                    *km.add(((q >> 25) & 127) as usize) as i64,
                                    *km.add(((q >> 9) & 127) as usize) as i64,
                                );
                                let ls = _mm256_shuffle_epi8(lsb, _mm256_add_epi8(lsi, _mm256_set1_epi8(2 * ib as i8)));
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), sm);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv, x), ls));
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p) * 0.125);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))), acc[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                    r += 1;
                }
            }

            /// IQ2_S: 8 KB L1d grid + 2 KB L1d sign-byte mask table and 2-row register-blocked inner loop.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_iq2_s<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let grid = crate::iqgrid::IQ2S_GRID.as_ptr();
                let smt = sign_mask_256().as_ptr();
                let rb = cols / 256 * 82;
                let lsi = _mm256_set_epi64x(0x8001_8001_8001_8001u64 as i64, 0x8001_8001_8001_8001u64 as i64, 0x8000_8000_8000_8000u64 as i64, 0x8000_8000_8000_8000u64 as i64);
                let mut r = 0;
                while r + 2 <= nr {
                    let mut acc0 = [_mm256_setzero_ps(); T];
                    let mut acc1 = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p0 = w.as_ptr().add(r * rb + 82 * blk);
                            let p1 = p0.add(rb);
                            let mut tot0 = [_mm256_setzero_si256(); T];
                            let mut tot1 = [_mm256_setzero_si256(); T];
                            let mk_lsb = |p: *const u8| {
                                let sc8 = _mm_loadl_epi64(p.add(74) as *const __m128i);
                                let m = _mm_set1_epi8(15);
                                let v = _mm_unpacklo_epi8(_mm_and_si128(sc8, m), _mm_and_si128(_mm_srli_epi16(sc8, 4), m));
                                _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)))
                            };
                            let lsb0 = mk_lsb(p0);
                            let lsb1 = mk_lsb(p1);
                            for ib in 0..8 {
                                let qs0 = std::ptr::read_unaligned(p0.add(2 + 4 * ib) as *const u32) as usize;
                                let qh0 = *p0.add(66 + ib) as usize;
                                let wv0 = _mm256_set_epi64x(
                                    *grid.add((qs0 >> 24) & 255 | (qh0 << 2) & 0x300) as i64,
                                    *grid.add((qs0 >> 16) & 255 | (qh0 << 4) & 0x300) as i64,
                                    *grid.add((qs0 >> 8) & 255 | (qh0 << 6) & 0x300) as i64,
                                    *grid.add(qs0 & 255 | (qh0 << 8) & 0x300) as i64,
                                );
                                let sb0 = std::ptr::read_unaligned(p0.add(34 + 4 * ib) as *const u32) as usize;
                                let sm0 = _mm256_set_epi64x(
                                    *smt.add((sb0 >> 24) & 255) as i64,
                                    *smt.add((sb0 >> 16) & 255) as i64,
                                    *smt.add((sb0 >> 8) & 255) as i64,
                                    *smt.add(sb0 & 255) as i64,
                                );
                                let lsh = _mm256_add_epi8(lsi, _mm256_set1_epi8(2 * ib as i8));
                                let ls0 = _mm256_shuffle_epi8(lsb0, lsh);

                                let qs1 = std::ptr::read_unaligned(p1.add(2 + 4 * ib) as *const u32) as usize;
                                let qh1 = *p1.add(66 + ib) as usize;
                                let wv1 = _mm256_set_epi64x(
                                    *grid.add((qs1 >> 24) & 255 | (qh1 << 2) & 0x300) as i64,
                                    *grid.add((qs1 >> 16) & 255 | (qh1 << 4) & 0x300) as i64,
                                    *grid.add((qs1 >> 8) & 255 | (qh1 << 6) & 0x300) as i64,
                                    *grid.add(qs1 & 255 | (qh1 << 8) & 0x300) as i64,
                                );
                                let sb1 = std::ptr::read_unaligned(p1.add(34 + 4 * ib) as *const u32) as usize;
                                let sm1 = _mm256_set_epi64x(
                                    *smt.add((sb1 >> 24) & 255) as i64,
                                    *smt.add((sb1 >> 16) & 255) as i64,
                                    *smt.add((sb1 >> 8) & 255) as i64,
                                    *smt.add(sb1 & 255) as i64,
                                );
                                let ls1 = _mm256_shuffle_epi8(lsb1, lsh);

                                for j in 0..T {
                                    let xv = ld(tp[j].x.add(256 * blk + 32 * ib));
                                    let x0 = _mm256_sign_epi8(xv, sm0);
                                    let x1 = _mm256_sign_epi8(xv, sm1);
                                    tot0[j] = _mm256_add_epi32(tot0[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv0, x0), ls0));
                                    tot1[j] = _mm256_add_epi32(tot1[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv1, x1), ls1));
                                }
                            }
                            let dw0 = _mm256_set1_ps(f16_ld(p0) * 0.125);
                            let dw1 = _mm256_set1_ps(f16_ld(p1) * 0.125);
                            for j in 0..T {
                                let xd = _mm256_broadcast_ss(&*tp[j].d.add(blk));
                                acc0[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0[j]), _mm256_mul_ps(dw0, xd), acc0[j]);
                                acc1[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1[j]), _mm256_mul_ps(dw1, xd), acc1[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe {
                            *out.add(j * os + r) = hsum(acc0[j]);
                            *out.add(j * os + r + 1) = hsum(acc1[j]);
                        }
                    }
                    r += 2;
                }
                while r < nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for blk in 0..cols / 256 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 82 * blk);
                            let mut tot = [_mm256_setzero_si256(); T];
                            let lsb = {
                                let sc8 = _mm_loadl_epi64(p.add(74) as *const __m128i);
                                let m = _mm_set1_epi8(15);
                                let v = _mm_unpacklo_epi8(_mm_and_si128(sc8, m), _mm_and_si128(_mm_srli_epi16(sc8, 4), m));
                                _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1)))
                            };
                            for ib in 0..8 {
                                let qs = std::ptr::read_unaligned(p.add(2 + 4 * ib) as *const u32) as usize;
                                let qh = *p.add(66 + ib) as usize;
                                let wv = _mm256_set_epi64x(
                                    *grid.add((qs >> 24) & 255 | (qh << 2) & 0x300) as i64,
                                    *grid.add((qs >> 16) & 255 | (qh << 4) & 0x300) as i64,
                                    *grid.add((qs >> 8) & 255 | (qh << 6) & 0x300) as i64,
                                    *grid.add(qs & 255 | (qh << 8) & 0x300) as i64,
                                );
                                let sb = std::ptr::read_unaligned(p.add(34 + 4 * ib) as *const u32) as usize;
                                let sm = _mm256_set_epi64x(
                                    *smt.add((sb >> 24) & 255) as i64,
                                    *smt.add((sb >> 16) & 255) as i64,
                                    *smt.add((sb >> 8) & 255) as i64,
                                    *smt.add(sb & 255) as i64,
                                );
                                let ls = _mm256_shuffle_epi8(lsb, _mm256_add_epi8(lsi, _mm256_set1_epi8(2 * ib as i8)));
                                for j in 0..T {
                                    let x = _mm256_sign_epi8(ld(tp[j].x.add(256 * blk + 32 * ib)), sm);
                                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(wv, x), ls));
                                }
                            }
                            let dw = _mm256_set1_ps(f16_ld(p) * 0.125);
                            for j in 0..T {
                                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_broadcast_ss(&*tp[j].d.add(blk))), acc[j]);
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                    r += 1;
                }
            }

            /// Q8_0: |w| x sign(x, w).
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn rows_q8_0<const T: usize>(w: &[u8], nr: usize, cols: usize, tp: &[Tok; MAX_T], out: *mut f32, os: usize) {
                let rb = cols / 32 * 34;
                for r in 0..nr {
                    let mut acc = [_mm256_setzero_ps(); T];
                    for b in 0..cols / 32 {
                        unsafe {
                            let p = w.as_ptr().add(r * rb + 34 * b);
                            let q = _mm256_loadu_si256(p.add(2) as *const __m256i);
                            let aq = _mm256_sign_epi8(q, q);
                            let dw = _mm256_set1_ps(f16_ld(p));
                            for j in 0..T {
                                let t = &tp[j];
                                let xs = _mm256_sign_epi8(ld(t.x.add(32 * b)), q);
                                let s = dp(_mm256_setzero_si256(), aq, xs);
                                acc[j] = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(s),
                                    _mm256_mul_ps(dw, _mm256_broadcast_ss(&*t.d.add(b / 8))),
                                    acc[j],
                                );
                            }
                        }
                    }
                    for j in 0..T {
                        unsafe { *out.add(j * os + r) = hsum(acc[j]) };
                    }
                }
            }
        }
    };
}

isa_kernels!(vnni, "avx2,avxvnni,fma,f16c,bmi2", true, |s, a, b| _mm256_dpbusd_avx_epi32(s, a, b));
isa_kernels!(vnni512, "avx2,avx512vnni,avx512vl,fma,f16c,bmi2", true, |s, a, b| _mm256_dpbusd_epi32(s, a, b));
isa_kernels!(avx2_bmi2, "avx2,fma,f16c,bmi2", true, |s, a, b| _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))));
isa_kernels!(avx2, "avx2,fma,f16c", false, |s, a, b| _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))));

#[cfg(test)]
pub mod tests {
    use super::*;
    use half::f16;

    pub struct Rng(pub u64);
    impl Rng {
        pub fn u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn f32(&mut self) -> f32 {
            (self.u64() >> 40) as f32 / (1u64 << 24) as f32
        }
        pub fn normal(&mut self) -> f32 {
            let (a, b) = (self.f32().max(1e-7), self.f32());
            (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
        }
    }

    /// Random rows: random codes, fp16 scales in a sane range.
    pub fn rand_rows(ty: GType, nr: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
        let mut v: Vec<u8> = (0..ty.row_bytes(cols) * nr).map(|_| rng.u64() as u8).collect();
        fix_scales(ty, &mut v, rng);
        v
    }

    pub fn fix_scales(ty: GType, v: &mut [u8], rng: &mut Rng) {
        let (_, bs) = ty.block();
        let at = match ty {
            GType::Q2_0 | GType::Q8_0 | GType::Iq2Xxs | GType::Iq2Xs | GType::Iq2S | GType::Iq1S => 0,
            GType::Ptq1_0 => 26,
            GType::Q3K => 108,
            GType::Q2K => 80,
            GType::Iq3Xxs => 0,
            _ => unreachable!(),
        };
        let range = if ty == GType::Q3K { 0.002 } else { 0.05 };
        for blk in v.chunks_exact_mut(bs) {
            let d = f16::from_f32(range * (0.5 + rng.f32()));
            blk[at..at + 2].copy_from_slice(&d.to_le_bytes());
            if ty == GType::Q2K { blk[82..84].copy_from_slice(&f16::from_f32(0.015 * rng.f32()).to_le_bytes()); }
        }
    }

    fn rel(a: &[f32], b: &[f32]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    pub fn f32_ref(ty: GType, rows: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
        let rb = ty.row_bytes(cols);
        let mut w = vec![0f32; cols];
        rows.chunks_exact(rb)
            .map(|row| {
                dequant_row(ty, row, &mut w);
                w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
            })
            .collect()
    }

    /// the SIMD instruction sets this CPU runs
    fn simd_isas() -> Vec<Isa> {
        let v: Vec<Isa> = [Isa::Vnni, Isa::Vnni512, Isa::Avx2].into_iter().filter(|i| i.supported()).collect();
        assert!(!v.is_empty(), "test box lacks AVX2");
        v
    }

    #[test]
    fn kernels_match_scalar() {
        for isa in simd_isas() {
            kernels_match_scalar_on(isa);
        }
    }

    fn kernels_match_scalar_on(isa: Isa) {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for ty in [GType::Q2K, GType::Iq3Xxs, GType::Q2_0, GType::Ptq1_0, GType::Q3K, GType::Q8_0, GType::Iq2Xxs, GType::Iq2Xs, GType::Iq2S, GType::Iq1S] {
            for &cols in &[5120usize, 2304] {
                for t in [1usize, 3, 6, 8, 11] {
                    let nr = 37;
                    let rows = rand_rows(ty, nr, cols, &mut rng);
                    let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                    let act = QAct::new(&x, t, cols, &[ty]);
                    let toks: Vec<usize> = (0..t).collect();
                    let (mut simd, mut sc) = (vec![0f32; t * nr], vec![0f32; t * nr]);
                    dot_rows_isa(isa, ty, &rows, cols, &act, &toks, &mut simd, nr);
                    dot_rows_scalar(ty, &rows, cols, &act, &toks, &mut sc, nr);
                    let e_sc = rel(&simd, &sc);
                    let reff: Vec<f32> = (0..t)
                        .flat_map(|j| f32_ref(ty, &rows, cols, &x[j * cols..(j + 1) * cols]))
                        .collect();
                    let e_f32 = rel(&simd, &reff);
                    if t == 6 {
                        println!("{isa:?} {ty:?} cols {cols} T {t}: vs int8 scalar {e_sc:.2e}, vs f32 {e_f32:.2e}");
                    }
                    assert!(e_sc < 1e-6, "{isa:?} {ty:?} cols {cols} T {t}: {e_sc}");
                    assert!(e_f32 < 2e-2, "{isa:?} {ty:?} cols {cols} T {t}: {e_f32}");
                }
            }
        }
    }

    /// The register-built Q2_K kernel must reproduce the former scalar build bit for bit (same bytes into `dp`,
    /// same lane sums), including saturated scales/codes, zero scales, negative d/dmin and extreme activations.
    #[test]
    fn q2k_v2_bit_identical_to_v1() {
        let mut rng = Rng(0x51ed_270b_9a3c_4e1d);
        for isa in simd_isas() {
            for mode in 0..4 {
                for &cols in &[5120usize, 2304] {
                    for t in 1..=MAX_T {
                        let nr = 29;
                        let mut rows = rand_rows(GType::Q2K, nr, cols, &mut rng);
                        for blk in rows.chunks_exact_mut(84) {
                            match mode {
                                1 => blk[..80].fill(0xff),
                                2 => blk[..16].fill(0),
                                3 => { blk[81] |= 0x80; blk[83] |= 0x80; } // negative d, dmin
                                _ => {}
                            }
                        }
                        let mut x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                        if mode == 1 { for (i, v) in x.iter_mut().enumerate() { *v = if i % 3 == 0 { 1.0 } else if i % 3 == 1 { -1.0 } else { 0.0 }; } }
                        let act = QAct::new(&x, t, cols, &[GType::Q2K]);
                        let mut tp = [Tok { x: std::ptr::null(), o: std::ptr::null(), s: std::ptr::null(), d: std::ptr::null() }; MAX_T];
                        for (j, p) in tp.iter_mut().enumerate().take(t) { *p = act.tok(j, GType::Q2K); }
                        let (mut a, mut b) = (vec![0f32; t * nr], vec![0f32; t * nr]);
                        macro_rules! both {
                            ($m:ident, $n:literal) => { unsafe {
                                $m::rows_q2_k_v1::<$n>(&rows, nr, cols, &tp, a.as_mut_ptr(), nr);
                                $m::rows_q2_k::<$n>(&rows, nr, cols, &tp, b.as_mut_ptr(), nr);
                            } };
                        }
                        macro_rules! by_t {
                            ($m:ident) => { match t { 1 => both!($m, 1), 2 => both!($m, 2), 3 => both!($m, 3), 4 => both!($m, 4),
                                5 => both!($m, 5), 6 => both!($m, 6), 7 => both!($m, 7), _ => both!($m, 8) } };
                        }
                        match isa { Isa::Vnni => by_t!(vnni), Isa::Vnni512 => by_t!(vnni512), _ => by_t!(avx2) }
                        for i in 0..t * nr {
                            assert_eq!(a[i].to_bits(), b[i].to_bits(), "{isa:?} mode {mode} cols {cols} T {t} i {i}: {} vs {}", a[i], b[i]);
                        }
                    }
                }
            }
        }
    }

    /// Rows whose groups run through every (grid row, 7-bit sign field) pair, each pair in some group, with the 16
    /// scales cycling: the whole IQ2_XXS code space of one group quarter.
    fn iq2xxs_exhaustive_rows(cols: usize, nr: usize, rng: &mut Rng) -> Vec<u8> {
        let mut rows = rand_rows(GType::Iq2Xxs, nr, cols, rng);
        let (mut pair, mut group) = (0usize, 0u32);
        for blk in rows.chunks_exact_mut(66) {
            for ib in 0..8 {
                let mut aux = (group % 16) << 28;
                for k in 0..4 {
                    let p = pair % (256 * 128);
                    blk[2 + 8 * ib + k] = (p % 256) as u8;
                    aux |= ((p / 256) as u32) << (7 * k);
                    pair += 1;
                }
                blk[6 + 8 * ib..10 + 8 * ib].copy_from_slice(&aux.to_le_bytes());
                group += 1;
            }
        }
        rows
    }

    /// The IQ2_XXS kernels `rows_iq2_xxs_v2` and `rows_iq2_xxs_asm` must reproduce the default `rows_iq2_xxs` bit for bit (so their
    /// error against the reference is the default kernel's, 0 here): the whole code space (every grid row x every sign field x every scale), random
    /// rows, saturated qs, zero qs, negative d, extreme activations, every T, an odd row count and a row longer than
    /// one prep chunk (37 blocks > 32).
    #[test]
    fn iq2xxs_v2_bit_identical_to_default() {
        let mut rng = Rng(0x1c0f_fee5_0123_4567);
        for isa in simd_isas() {
            for mode in 0..5 {
                for &cols in &[5120usize, 2304, 9472] {
                    for t in 1..=MAX_T {
                        let nr = if cols == 9472 { 3 } else { 53 };
                        let mut rows = if mode == 0 { iq2xxs_exhaustive_rows(cols, nr, &mut rng) } else { rand_rows(GType::Iq2Xxs, nr, cols, &mut rng) };
                        for blk in rows.chunks_exact_mut(66) {
                            match mode {
                                2 => blk[2..].fill(0xff),
                                3 => blk[2..].fill(0),
                                4 => blk[1] |= 0x80, // negative d
                                _ => {}
                            }
                        }
                        let mut x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                        if mode == 2 {
                            for (i, v) in x.iter_mut().enumerate() {
                                *v = if i % 3 == 0 { 1.0 } else if i % 3 == 1 { -1.0 } else { 0.0 };
                            }
                        }
                        let act = QAct::new(&x, t, cols, &[GType::Iq2Xxs]);
                        let mut tp = [Tok { x: std::ptr::null(), o: std::ptr::null(), s: std::ptr::null(), d: std::ptr::null() }; MAX_T];
                        for (j, p) in tp.iter_mut().enumerate().take(t) {
                            *p = act.tok(j, GType::Iq2Xxs);
                        }
                        let (mut a, mut b, mut c) = (vec![0f32; t * nr], vec![0f32; t * nr], vec![0f32; t * nr]);
                        macro_rules! both {
                            ($m:ident, $n:literal) => { unsafe {
                                $m::rows_iq2_xxs::<$n>(&rows, nr, cols, &tp, a.as_mut_ptr(), nr);
                                $m::rows_iq2_xxs_v2::<$n>(&rows, nr, cols, &tp, b.as_mut_ptr(), nr);
                                $m::rows_iq2_xxs_asm::<$n>(&rows, nr, cols, &tp, c.as_mut_ptr(), nr);
                            } };
                        }
                        macro_rules! by_t {
                            ($m:ident) => { match t { 1 => both!($m, 1), 2 => both!($m, 2), 3 => both!($m, 3), 4 => both!($m, 4),
                                5 => both!($m, 5), 6 => both!($m, 6), 7 => both!($m, 7), _ => both!($m, 8) } };
                        }
                        // the AVX2 kernels are built twice (with and without BMI2): `dot_rows` runs the BMI2 one where it is fast
                        for bmi2 in [false, true] {
                            if bmi2 && !(isa == Isa::Avx2 && fast_bmi2()) {
                                continue;
                            }
                            match isa { Isa::Vnni => by_t!(vnni), Isa::Vnni512 => by_t!(vnni512), _ if bmi2 => by_t!(avx2_bmi2), _ => by_t!(avx2) }
                            for i in 0..t * nr {
                                assert_eq!(a[i].to_bits(), b[i].to_bits(), "{isa:?} bmi2 {bmi2} mode {mode} cols {cols} T {t} i {i}: {} vs {}", a[i], b[i]);
                                assert_eq!(a[i].to_bits(), c[i].to_bits(), "asm {isa:?} bmi2 {bmi2} mode {mode} cols {cols} T {t} i {i}: {} vs {}", a[i], c[i]);
                            }
                        }
                        if mode == 0 && t == 3 {
                            // and the exhaustive rows against the exact int8 scalar reference
                            let toks: Vec<usize> = (0..t).collect();
                            let mut sc = vec![0f32; t * nr];
                            dot_rows_scalar(GType::Iq2Xxs, &rows, cols, &act, &toks, &mut sc, nr);
                            assert!(rel(&b, &sc) < 1e-6, "{isa:?} exhaustive rows vs scalar: {}", rel(&b, &sc));
                        }
                    }
                }
            }
        }
    }

    /// Rows that run the whole IQ1_S code space through some sub-block: each of the 2048 codebook rows with each of the 16
    /// (scale, shift sign) pairs, 512 sub-blocks per pair (so 1024 blocks cover everything once).
    fn iq1s_exhaustive_rows(cols: usize, nr: usize, rng: &mut Rng) -> Vec<u8> {
        let mut rows = rand_rows(GType::Iq1S, nr, cols, rng);
        let mut sub = 0usize;
        for blk in rows.chunks_exact_mut(50) {
            for ib in 0..8 {
                let pair = (sub / 512) % 16;
                let mut qh = ((pair % 8) << 12 | (pair / 8) << 15) as u16;
                for l in 0..4 {
                    let idx = (4 * sub + l) % 2048;
                    blk[2 + 4 * ib + l] = (idx & 255) as u8;
                    qh |= ((idx >> 8) as u16) << (3 * l);
                }
                blk[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qh.to_le_bytes());
                sub += 1;
            }
        }
        rows
    }

    /// `iq1s_pick` is a pure function of (mode, ISA, token count): the pinned reference mode, the forced modes, and that
    /// the asm kernel is never auto-picked for more than 4 tokens or off the plain AVX2 ISA.
    #[test]
    fn iq1s_kernel_choice() {
        for t in 1..=MAX_T {
            assert_eq!(iq1s_pick(1, Isa::Avx2, t), Iq1sPick::Reference);
            assert_eq!(iq1s_pick(1, Isa::Vnni, t), Iq1sPick::Reference);
            assert_eq!(iq1s_pick(2, Isa::Avx2, t), Iq1sPick::V2);
            assert_eq!(iq1s_pick(3, Isa::Avx2, t), if t <= 4 { Iq1sPick::Asm } else { Iq1sPick::V2 });
            // `t1` is the one-token kernel and the asm kernel for 2 to 4 tokens; it is never what auto picks
            assert_eq!(iq1s_pick(4, Isa::Avx2, t), match t { 1 => Iq1sPick::T1, 2..=4 => Iq1sPick::Asm, _ => Iq1sPick::V2 });
            assert_ne!(iq1s_pick(0, Isa::Avx2, t), Iq1sPick::T1);
            assert_eq!(iq1s_pick(0, Isa::Vnni, t), Iq1sPick::V2);
            assert_eq!(iq1s_pick(0, Isa::Vnni512, t), Iq1sPick::V2);
            if t > 4 {
                assert_eq!(iq1s_pick(0, Isa::Avx2, t), Iq1sPick::V2);
            }
        }
    }

    /// `iq1s_mode_from_env`: unset or unknown values give auto, the pin wins over the kernel name.
    #[test]
    fn iq1s_env_modes() {
        assert_eq!(iq1s_mode_from_env(None, None), 0);
        assert_eq!(iq1s_mode_from_env(Some("1"), None), 1);
        assert_eq!(iq1s_mode_from_env(Some("0"), None), 0);
        assert_eq!(iq1s_mode_from_env(Some(""), Some("asm")), 3);
        assert_eq!(iq1s_mode_from_env(Some("1"), Some("asm")), 1);
        for (name, mode) in [("auto", 0), ("ref", 1), ("old", 1), ("v2", 2), ("asm", 3), ("t1", 4), ("junk", 0)] {
            assert_eq!(iq1s_mode_from_env(None, Some(name)), mode, "{name}");
        }
    }

    /// `DSX_CPU_IQ1S=t1` end to end: `dot_rows` runs the one-token kernel for one token and the asm / v2 kernels for the other
    /// token counts, all to the reference kernel's bits. Every kernel agrees to the bit, so flipping the global mode while the
    /// other tests run cannot change what they see.
    #[test]
    fn iq1s_t1_mode_dispatch() {
        let mut rng = Rng(0x7131_c0de_0001_0001);
        let (cols, nr) = (2560usize, 9usize);
        let rows = rand_rows(GType::Iq1S, nr, cols, &mut rng);
        for t in 1..=MAX_T {
            let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
            let act = QAct::new(&x, t, cols, &[GType::Iq1S]);
            let (mut a, mut b) = (vec![0f32; t * nr], vec![0f32; t * nr]);
            set_iq1s_mode(Iq1sKernel::Reference);
            dot_rows(GType::Iq1S, &rows, cols, &act, &mut a);
            set_iq1s_mode(Iq1sKernel::T1);
            dot_rows(GType::Iq1S, &rows, cols, &act, &mut b);
            set_iq1s_mode(Iq1sKernel::Auto);
            for i in 0..t * nr {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "T {t} i {i}: {} vs {}", a[i], b[i]);
            }
        }
    }

    /// The IQ1_S kernels `rows_iq1_s_v2`, `rows_iq1_s_asm` and `rows_iq1_s_t1` must reproduce the reference `rows_iq1_s` bit for bit (the
    /// integer sums are the same, the float steps are the same operations in the same order): random rows, saturated and
    /// zero codes, negative d, extreme activations, an all-zero token, every T, odd and even row counts, rows shorter than,
    /// equal to and past one prep chunk (16 blocks), an output stride that is not the row count (the padding must stay
    /// untouched), and in mode 0 the whole code space (the (2560, 104) case runs every codebook row with every scale and
    /// shift sign once).
    #[test]
    fn iq1s_kernels_bit_identical_to_reference() {
        let mut rng = Rng(0x1d15_0a1f_5eed_c0de);
        for isa in simd_isas() {
            for mode in 0..6 {
                for &(cols, nr) in &[(2048usize, 8usize), (2560, 7), (768, 5), (1536, 6), (256, 1), (4096, 3), (4352, 2), (9472, 3), (2560, 104)] {
                    let os = if cols == 1536 { nr + 3 } else { nr };
                    let mut rows = if mode == 0 { iq1s_exhaustive_rows(cols, nr, &mut rng) } else { rand_rows(GType::Iq1S, nr, cols, &mut rng) };
                    for blk in rows.chunks_exact_mut(50) {
                        match mode {
                            2 => blk[2..].fill(0xff),
                            3 => blk[2..].fill(0),
                            4 => blk[1] |= 0x80, // negative d
                            5 => blk[34..].fill(0xff), // scale 7 and the negative shift everywhere
                            _ => {}
                        }
                    }
                    for t in 1..=MAX_T {
                        let mut x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                        match mode {
                            2 => x.iter_mut().enumerate().for_each(|(i, v)| *v = [1.0, -1.0, 0.0][i % 3]),
                            5 => x.iter_mut().enumerate().for_each(|(i, v)| *v = if i % 2 == 0 { 1e3 } else { -1e3 }), // q = +-127 everywhere
                            _ => {}
                        }
                        if t > 1 {
                            x[..cols].fill(0.0); // one all-zero token: d = 0
                        }
                        let act = QAct::new(&x, t, cols, &[GType::Iq1S]);
                        let mut tp = [Tok { x: std::ptr::null(), o: std::ptr::null(), s: std::ptr::null(), d: std::ptr::null() }; MAX_T];
                        for (j, p) in tp.iter_mut().enumerate().take(t) {
                            *p = act.tok(j, GType::Iq1S);
                        }
                        let (mut a, mut b, mut c, mut d) = (vec![0f32; t * os], vec![0f32; t * os], vec![0f32; t * os], vec![0f32; t * os]);
                        macro_rules! all3 {
                            ($m:ident, $n:literal) => { unsafe {
                                $m::rows_iq1_s::<$n>(&rows, nr, cols, &tp, a.as_mut_ptr(), os);
                                $m::rows_iq1_s_v2::<$n>(&rows, nr, cols, &tp, b.as_mut_ptr(), os);
                                $m::rows_iq1_s_asm::<$n>(&rows, nr, cols, &tp, c.as_mut_ptr(), os);
                                $m::rows_iq1_s_t1::<$n>(&rows, nr, cols, &tp, d.as_mut_ptr(), os);
                            } };
                        }
                        macro_rules! by_t {
                            ($m:ident) => { match t { 1 => all3!($m, 1), 2 => all3!($m, 2), 3 => all3!($m, 3), 4 => all3!($m, 4),
                                5 => all3!($m, 5), 6 => all3!($m, 6), 7 => all3!($m, 7), _ => all3!($m, 8) } };
                        }
                        // the AVX2 kernels are built twice (with and without BMI2): `dot_rows` runs the BMI2 one where it is fast
                        for bmi2 in [false, true] {
                            if bmi2 && !(isa == Isa::Avx2 && fast_bmi2()) {
                                continue;
                            }
                            match isa { Isa::Vnni => by_t!(vnni), Isa::Vnni512 => by_t!(vnni512), _ if bmi2 => by_t!(avx2_bmi2), _ => by_t!(avx2) }
                            // the whole buffer: the stride padding is zero in all three unless a kernel wrote where it should not
                            for i in 0..t * os {
                                assert_eq!(a[i].to_bits(), b[i].to_bits(), "v2 {isa:?} bmi2 {bmi2} mode {mode} cols {cols} nr {nr} os {os} T {t} i {i}: {} vs {}", a[i], b[i]);
                                assert_eq!(a[i].to_bits(), c[i].to_bits(), "asm {isa:?} bmi2 {bmi2} mode {mode} cols {cols} nr {nr} os {os} T {t} i {i}: {} vs {}", a[i], c[i]);
                                assert_eq!(a[i].to_bits(), d[i].to_bits(), "t1 {isa:?} bmi2 {bmi2} mode {mode} cols {cols} nr {nr} os {os} T {t} i {i}: {} vs {}", a[i], d[i]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Every (codebook row, scale, shift sign) combination once, 1024 blocks, against the exact int8 scalar reference
    /// (which dequantizes through `formats::dequant_row`, so it also checks the grid, scale and sign conventions of all
    /// three kernels against the format reader).
    #[test]
    fn iq1s_exhaustive_codes_match_scalar() {
        let mut rng = Rng(0x5eed_1a57_0f1e_1d5);
        let (cols, nr) = (2560usize, 104usize);
        let rows = iq1s_exhaustive_rows(cols, nr, &mut rng);
        for t in [1usize, 2, 4, 5, 8] {
            let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
            let act = QAct::new(&x, t, cols, &[GType::Iq1S]);
            let toks: Vec<usize> = (0..t).collect();
            let mut sc = vec![0f32; t * nr];
            dot_rows_scalar(GType::Iq1S, &rows, cols, &act, &toks, &mut sc, nr);
            for isa in simd_isas() {
                for mode in 1..=3u8 {
                    // the dispatcher honours the mode argument only through the global, so build the call by hand
                    let mut tp = [Tok { x: std::ptr::null(), o: std::ptr::null(), s: std::ptr::null(), d: std::ptr::null() }; MAX_T];
                    for (j, p) in tp.iter_mut().enumerate().take(t) {
                        *p = act.tok(j, GType::Iq1S);
                    }
                    let mut o = vec![0f32; t * nr];
                    macro_rules! one {
                        ($m:ident, $f:ident, $n:literal) => { unsafe { $m::$f::<$n>(&rows, nr, cols, &tp, o.as_mut_ptr(), nr) } };
                    }
                    macro_rules! by_t {
                        ($m:ident, $f:ident) => { match t { 1 => one!($m, $f, 1), 2 => one!($m, $f, 2), 4 => one!($m, $f, 4), 5 => one!($m, $f, 5), _ => one!($m, $f, 8) } };
                    }
                    macro_rules! by_isa {
                        ($f:ident) => { match isa { Isa::Vnni => by_t!(vnni, $f), Isa::Vnni512 => by_t!(vnni512, $f), _ => by_t!(avx2, $f) } };
                    }
                    match mode {
                        1 => by_isa!(rows_iq1_s),
                        2 => by_isa!(rows_iq1_s_v2),
                        _ => by_isa!(rows_iq1_s_asm),
                    }
                    let e = rel(&o, &sc);
                    assert!(e < 1e-6, "{isa:?} kernel {mode} T {t}: {e}");
                }
            }
        }
    }

    /// R2 blocks decoded back to f32 the way `formats::dequant_row` computes IQ1_S weights (`d (2 s + 1)`, then `* (g + delta)`).
    fn r2_dequant(r2: &[u8]) -> Vec<f32> {
        let mut out = vec![];
        for b in r2.chunks_exact(IQ1S_R2_BLOCK) {
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            for ib in 0..8 {
                let m = b[2 + ib];
                assert_eq!(m & 0x0f, 0, "meta byte {m:#x}");
                let dl = d * (2 * ((m >> 4) & 7) as usize + 1) as f32;
                let delta = if m & 0x80 != 0 { -0.125 } else { 0.125 };
                for i in 0..32 {
                    let code = (b[10 + 32 * (ib / 4) + i] >> (2 * (ib % 4))) & 3;
                    assert!(code < 3, "code 3 in block of {b:?}");
                    out.push(dl * ((code as i32 - 1) as f32 + delta));
                }
            }
        }
        out
    }

    /// The repack is lossless: every weight of the whole IQ1_S code space (each codebook row with each scale and shift sign),
    /// plus random rows and the saturated ones, decodes from the R2 block to the f32 `dequant_row` gives, to the bit; the
    /// block is 74 bytes and a code 3 is never written.
    #[test]
    fn iq1s_r2_repack_is_lossless() {
        assert_eq!(IQ1S_R2_BLOCK, 74);
        let mut rng = Rng(0x2b17_5a11_cafe_f00d);
        let (cols, nr) = (2560usize, 104usize);
        for mode in 0..4 {
            let mut rows = if mode == 0 { iq1s_exhaustive_rows(cols, nr, &mut rng) } else { rand_rows(GType::Iq1S, nr, cols, &mut rng) };
            for blk in rows.chunks_exact_mut(50) {
                match mode {
                    2 => blk[2..].fill(0xff),
                    3 => blk[2..].fill(0),
                    _ => {}
                }
            }
            let mut r2 = vec![0xa5u8; nr * iq1s_r2_row_bytes(cols)]; // not zeroed: every byte must be written
            repack_iq1s_r2(&rows, &mut r2);
            assert_eq!(r2.len(), rows.len() / 50 * 74);
            let mut w = vec![0f32; cols];
            for (row, row2) in rows.chunks_exact(GType::Iq1S.row_bytes(cols)).zip(r2.chunks_exact(iq1s_r2_row_bytes(cols))) {
                dequant_row(GType::Iq1S, row, &mut w);
                let w2 = r2_dequant(row2);
                for (i, (a, b)) in w.iter().zip(&w2).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "mode {mode} weight {i}: {a} vs {b}");
                }
            }
        }
    }

    /// An R2 `QAct` for `t` tokens of `x`.
    fn r2_act(x: &[f32], t: usize, cols: usize) -> QAct {
        let mut act = QAct::default();
        act.reset_r2(t, cols, &[GType::Iq1S], true);
        act.quantize(x);
        assert!(act.has_r2());
        act
    }

    /// `rows_iq1_s_r2` on every ISA module the CPU runs, T = 1..8, against the reference kernel `rows_iq1_s`: bit for bit.
    fn r2_matches_reference(rows: &[u8], x: &[f32], t: usize, cols: usize, nr: usize, os: usize, what: &str) {
        let act = r2_act(x, t, cols);
        let mut r2 = vec![0u8; nr * iq1s_r2_row_bytes(cols)];
        repack_iq1s_r2(rows, &mut r2);
        let mut tp = [Tok { x: std::ptr::null(), o: std::ptr::null(), s: std::ptr::null(), d: std::ptr::null() }; MAX_T];
        for (j, p) in tp.iter_mut().enumerate().take(t) {
            *p = act.tok(j, GType::Iq1S);
        }
        for isa in simd_isas() {
            let (mut a, mut b) = (vec![0f32; t * os], vec![0f32; t * os]);
            macro_rules! both {
                ($m:ident, $n:literal) => { unsafe {
                    // a sentinel everywhere: the whole buffer must come out as the reference's (stride padding too)
                    let sent = f32::from_bits(0x7fc0_1234);
                    a.iter_mut().for_each(|x| *x = sent);
                    $m::rows_iq1_s::<$n>(rows, nr, cols, &tp, a.as_mut_ptr(), os);
                    // both R2 kernels at every T: the row-pair one (forced by variant 2, Wave 18A T = 5..8 / Wave 19A r2t24
                    // T = 2..4) and the pre-Wave-18A one-row one (variant 1, the default at T = 1)
                    for v in [1u8, 2u8] {
                        set_r2_variant(v);
                        b.iter_mut().for_each(|x| *x = sent);
                        $m::rows_iq1_s_r2::<$n>(&r2, nr, cols, &tp, b.as_mut_ptr(), os);
                        for i in 0..t * os {
                            assert_eq!(a[i].to_bits(), b[i].to_bits(), "r2 variant {v} {isa:?} {what} cols {cols} nr {nr} os {os} T {t} i {i}: {} vs {}", a[i], b[i]);
                        }
                    }
                    set_r2_variant(0);
                } };
            }
            macro_rules! by_t {
                ($m:ident) => { match t { 1 => both!($m, 1), 2 => both!($m, 2), 3 => both!($m, 3), 4 => both!($m, 4),
                    5 => both!($m, 5), 6 => both!($m, 6), 7 => both!($m, 7), _ => both!($m, 8) } };
            }
            // the AVX2 kernels are built twice (with and without BMI2): the r2 kernel runs in both
            for bmi2 in [false, true] {
                if bmi2 && !(isa == Isa::Avx2 && fast_bmi2()) {
                    continue;
                }
                match isa { Isa::Vnni => by_t!(vnni), Isa::Vnni512 => by_t!(vnni512), _ if bmi2 => by_t!(avx2_bmi2), _ => by_t!(avx2) }
            }
        }
    }

    /// Like `iq1s_kernels_bit_identical_to_reference` for the R2 kernel: random rows, the whole code space, saturated and zero
    /// codes, negative d, scale 7 with the negative shift everywhere, extreme activations, an all-zero token, every T, odd and
    /// even row counts, one block to 37, an output stride that is not the row count.
    #[test]
    fn iq1s_r2_kernel_bit_identical_to_reference() {
        let mut rng = Rng(0x7a2d_1b5e_0000_c0de);
        for mode in 0..6 {
            for &(cols, nr) in &[(2048usize, 8usize), (2560, 7), (768, 5), (1536, 6), (256, 1), (4096, 3), (4352, 2), (9472, 3), (2560, 104)] {
                let os = if cols == 1536 { nr + 3 } else { nr };
                let mut rows = if mode == 0 { iq1s_exhaustive_rows(cols, nr, &mut rng) } else { rand_rows(GType::Iq1S, nr, cols, &mut rng) };
                for blk in rows.chunks_exact_mut(50) {
                    match mode {
                        2 => blk[2..].fill(0xff),
                        3 => blk[2..].fill(0),
                        4 => blk[1] |= 0x80, // negative d
                        5 => blk[34..].fill(0xff), // scale 7 and the negative shift everywhere
                        _ => {}
                    }
                }
                for t in 1..=MAX_T {
                    let mut x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
                    match mode {
                        2 => x.iter_mut().enumerate().for_each(|(i, v)| *v = [1.0, -1.0, 0.0][i % 3]),
                        5 => x.iter_mut().enumerate().for_each(|(i, v)| *v = if i % 2 == 0 { 1e3 } else { -1e3 }), // q = +-127 everywhere
                        _ => {}
                    }
                    if t > 1 {
                        x[..cols].fill(0.0); // one all-zero token: d = 0
                    }
                    r2_matches_reference(&rows, &x, t, cols, nr, os, &format!("mode {mode}"));
                }
            }
        }
    }

    /// The i16 headroom of the R2 kernel: the largest weight bytes (scale 7, so 0 and 30) against the largest activations, in
    /// every sign combination, over rows of all +1 / all -1 groups with either shift sign. Four sub-blocks add up to
    /// +-30480 in an i16 lane (of 32767): a wrap or a saturation anywhere shows as a bit difference.
    #[test]
    fn iq1s_r2_extreme_sums_do_not_overflow() {
        let (ones, minus) = (crate::iqgrid::IQ1S_GRID.iter().position(|&g| g == 0x0101_0101_0101_0101).unwrap(), 0usize);
        assert_eq!(crate::iqgrid::IQ1S_GRID[minus], u64::MAX);
        let (cols, nr) = (1024usize, 8usize);
        let mut rng = Rng(0x0ddb_a11_f00d);
        let mut rows = rand_rows(GType::Iq1S, nr, cols, &mut rng);
        for (n, blk) in rows.chunks_exact_mut(50).enumerate() {
            // row r: the group index all `ones` (even r) or all `minus`, the shift sign by r / 2, the same in every sub-block
            let r = n / (cols / 256);
            let (idx, neg) = (if r % 2 == 0 { ones } else { minus }, (r / 2) % 2 == 1);
            for ib in 0..8 {
                let mut qh = (7u16 << 12) | if neg { 0x8000 } else { 0 };
                for l in 0..4 {
                    blk[2 + 4 * ib + l] = (idx & 255) as u8;
                    qh |= ((idx >> 8) as u16) << (3 * l);
                }
                blk[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&qh.to_le_bytes());
            }
        }
        for t in [1usize, 2, 5, 8] {
            for pat in 0..4 {
                let x: Vec<f32> = (0..t * cols)
                    .map(|i| match pat {
                        0 => 1e3,
                        1 => -1e3,
                        2 => if i % 2 == 0 { 1e3 } else { -1e3 },
                        _ => [1e3, -1e3, 1e3, 1e3][(i / 7 + i / cols) % 4],
                    })
                    .collect();
                r2_matches_reference(&rows, &x, t, cols, nr, nr, &format!("extremes pat {pat}"));
            }
        }
    }

    /// `dot_rows_sel_r2` is `dot_rows_sel` on the same rows: every token count to 32 (tiles beyond `MAX_T`), a token subset in
    /// shuffled order, an output stride past the row count.
    #[test]
    fn iq1s_r2_dispatch_matches_iq1s() {
        let mut rng = Rng(0x3c9f_77aa_1357_9bdf);
        let (cols, nr, os) = (2560usize, 9usize, 11usize);
        let rows = rand_rows(GType::Iq1S, nr, cols, &mut rng);
        let mut r2 = vec![0u8; nr * iq1s_r2_row_bytes(cols)];
        repack_iq1s_r2(&rows, &mut r2);
        for t in [1usize, 2, 7, 8, 9, 16, 17, 32] {
            let x: Vec<f32> = (0..t * cols).map(|_| rng.normal()).collect();
            let act = r2_act(&x, t, cols);
            let mut toks: Vec<usize> = (0..t).rev().collect();
            if t > 3 {
                toks.remove(1);
            }
            let (mut a, mut b) = (vec![0f32; toks.len() * os], vec![0f32; toks.len() * os]);
            dot_rows_sel(GType::Iq1S, &rows, cols, &act, &toks, &mut a, os);
            dot_rows_sel_r2(&r2, cols, &act, &toks, &mut b, os);
            for i in 0..a.len() {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "T {t} i {i}: {} vs {}", a[i], b[i]);
            }
        }
    }

    #[test]
    fn quantize_simd_matches_scalar() {
        let mut rng = Rng(3);
        let (t, n) = (3, 2304);
        let tys = [GType::Q2_0, GType::Ptq1_0, GType::Q3K];
        let mut x: Vec<f32> = (0..t * n).map(|_| rng.normal() * 3.0).collect();
        x[300..556].fill(0.0); // an all-zero block
        x[5] = 1e4; // an outlier
        for isa in simd_isas() {
            let mut a = QAct::default();
            a.reset(t, n, &tys);
            let r = a.raw();
            for tok in 0..t {
                for blk in 0..n / QK {
                    let xb: &[f32; QK] = x[tok * n + blk * QK..][..QK].try_into().unwrap();
                    unsafe {
                        match isa {
                            Isa::Vnni => vnni::quantize_block(&r, tok, blk, xb),
                            Isa::Vnni512 => vnni512::quantize_block(&r, tok, blk, xb),
                            _ => avx2::quantize_block(&r, tok, blk, xb),
                        }
                    }
                }
            }
            quantize_matches_scalar(&a, &x, t, n, &tys);
        }
    }

    fn quantize_matches_scalar(a: &QAct, x: &[f32], t: usize, n: usize, tys: &[GType]) {
        let mut b = QAct::default();
        b.reset(t, n, tys);
        let r = b.raw();
        for tok in 0..t {
            for blk in 0..n / QK {
                let xb: &[f32; QK] = x[tok * n + blk * QK..][..QK].try_into().unwrap();
                unsafe { r.quantize_block_scalar(tok, blk, xb) };
            }
        }
        assert_eq!(a.d, b.d);
        assert_eq!(a.q, b.q);
        assert_eq!(a.s16, b.s16);
        assert_eq!(a.q2, b.q2);
        assert_eq!(a.q2n, b.q2n);
        assert_eq!(a.t1, b.t1);
        assert_eq!(a.t1n, b.t1n);
    }

    #[test]
    fn selected_tokens_and_stride() {
        let mut rng = Rng(7);
        let (ty, cols, nr) = (GType::Q2_0, 2304, 5);
        let rows = rand_rows(ty, nr, cols, &mut rng);
        let x: Vec<f32> = (0..4 * cols).map(|_| rng.normal()).collect();
        let act = QAct::new(&x, 4, cols, &[ty, GType::Ptq1_0]);
        let mut all = vec![0f32; 4 * nr];
        dot_rows(ty, &rows, cols, &act, &mut all);
        let mut sel = vec![0f32; 2 * 9];
        dot_rows_sel(ty, &rows, cols, &act, &[3, 1], &mut sel, 9);
        assert_eq!(&sel[..nr], &all[3 * nr..4 * nr]);
        assert_eq!(&sel[9..9 + nr], &all[nr..2 * nr]);
    }

    /// More selected tokens than a kernel takes (`MAX_T`: a batched decode step's expert hit by up to 32 tokens) run in tiles
    /// of `MAX_T`: each token's outputs are the same bits as in a call of its own, for every type and instruction set, with
    /// the tile edges at 8, 9, 16, 17 and 32 tokens and the selection out of order.
    #[test]
    fn tiles_beyond_max_t_are_bit_identical_to_single_calls() {
        use GType::*;
        let mut rng = Rng(23);
        let (cols, nr, nt) = (2304usize, 6usize, 32usize);
        for ty in [Q2_0, Q2K, Q3K, Iq3Xxs, Q8_0, Iq2Xxs, Iq1S, Iq2Xs, Iq2S, Ptq1_0] {
            let rows = rand_rows(ty, nr, cols, &mut rng);
            let x: Vec<f32> = (0..nt * cols).map(|_| rng.normal()).collect();
            let act = QAct::new(&x, nt, cols, &[ty]);
            for isa in simd_isas() {
                for m in [MAX_T, MAX_T + 1, 2 * MAX_T, 2 * MAX_T + 1, nt] {
                    // 5 is coprime to 32: m distinct tokens in a scrambled order
                    let toks: Vec<usize> = (0..m).map(|j| (j * 5 + 3) % nt).collect();
                    let mut got = vec![0f32; m * nr];
                    dot_rows_isa(isa, ty, &rows, cols, &act, &toks, &mut got, nr);
                    for (j, &t) in toks.iter().enumerate() {
                        let mut one = vec![0f32; nr];
                        dot_rows_isa(isa, ty, &rows, cols, &act, &[t], &mut one, nr);
                        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
                        assert_eq!(bits(&got[j * nr..(j + 1) * nr]), bits(&one), "{ty:?} {isa:?}: {m} tokens, token {t} (row {j}) differs from its single call");
                    }
                }
            }
        }
    }

    #[test]
    fn ptq1_tail_block() {
        // last block of a slice is read through the 32-byte tail copy
        let mut rng = Rng(11);
        let (ty, cols) = (GType::Ptq1_0, 2304);
        let rows = rand_rows(ty, 1, cols, &mut rng);
        let x: Vec<f32> = (0..cols).map(|_| rng.normal()).collect();
        let act = QAct::new(&x, 1, cols, &[ty]);
        let (mut a, mut b) = ([0f32], [0f32]);
        dot_rows(ty, &rows, cols, &act, &mut a);
        dot_rows_scalar(ty, &rows, cols, &act, &[0], &mut b, 1);
        assert!((a[0] - b[0]).abs() <= 1e-5 * b[0].abs().max(1.0));
    }
}
