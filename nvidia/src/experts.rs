//! Routed experts resident in a GPU's memory (the main GPU's spare VRAM, or an aux GPU as a pure expert store), computed there
//! for one token: out = sum_e w_e * down(silu(min(gate x, L)) * clamp(up x, -L, L)).
//! By default the weights are repacked at upload (same bytes) for the fast kernels (expert_fast.cuh: int8 tensor-core
//! mma, int8 activations, up to 8 tokens per weight read); DSX_OLD_MOE=1 keeps the GGUF blocks and moe_gu / moe_down.

use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Event, Gpu, Kernel};
use crate::handoff::MAX_BATCH;
use crate::model::Model;
use anyhow::{Result, bail};
use std::collections::HashMap;

struct Slot {
    gate: u64,
    up: u64,
    down: u64,
    gu: GType,
    dn: GType,
}

/// One expert's GGUF matrices: gate/up [inter][dim] in type `gu`, down [dim][inter] in `dn`.
pub struct RawExpert<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub gu: GType,
    pub dn: GType,
}

#[derive(Clone, Copy)]
pub struct ExpCfg {
    pub n_layers: usize,
    pub n_experts: usize,
    pub inter: usize,
    pub dim: usize,
    pub lim: f32,
    /// bit l: layer l's experts are stored in the Hadamard-rotated input basis (quant_act rotates x and h)
    pub rot: u64,
}

/// most tokens (T) of one launch set of the fast kernels (an mma fragment has 8 columns; `run_device_fast` tiles larger T)
/// and picks per token (K)
pub const MAXT: usize = 8;
pub const MAXK: usize = crate::handoff::MAX_PICKS;
/// warps per block of the fast kernels (KS in expert_fast.cuh): they split a 16-row tile's x-blocks
/// 16-row tiles per block of the fast kernels (ROWT in expert_fast.cuh; build with DSX_ROWT=n)
pub const ROWT: u32 = match option_env!("DSX_ROWT") {
    Some(s) => (s.as_bytes()[0] - b'0') as u32,
    None => 1,
};
pub const KS: u32 = match option_env!("DSX_KS") {
    Some(s) => (s.as_bytes()[0] - b'0') as u32,
    None => 2,
};

/// DSX_MOE_BATCH32=0 (read once): run more than `MAXT` tokens as tiles of 8 again (each tile reads its experts), the
/// path before `moe_gu_fast32`. Default: one pass over up to `MAX_BATCH` tokens, an expert read once for all of them.
pub(crate) fn moe_batch32() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_MOE_BATCH32").map_or(true, |v| v != "0"))
}

/// DSX_IQ1S_TILE_V2=0 (read once): run IQ1_S layers through the merged `moe_gu_fast` / `moe_down_fast` as before Wave 12A.
/// Default: `moe_gu_fast_iq1s` / `moe_down_fast_iq1s` (expert_fast.cuh) for a layer whose experts are all IQ1_S, the same bits.
pub(crate) fn iq1s_tile_v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_IQ1S_TILE_V2").map_or(true, |v| v != "0"))
}

/// 16-row tiles per block of the IQ1_S kernels (read once; DSX_IQ1S_RT=1 or 2, default 2): the tiles of a block share one fill of
/// the 8 KB table and the block has `32 * KS * RT` threads (the kernels are bounded to `RT <= 2` at the default KS).
fn iq1s_rt() -> u32 {
    static RT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *RT.get_or_init(|| match std::env::var("DSX_IQ1S_RT").ok().as_deref() {
        Some("1") => 1,
        _ => 2,
    })
}

/// ints of a plan entry of `moe_plan32` / `moe_gu_fast32` (MOE32_PLAN_W in batch32_kernels.cuh): expert, 0, and the pick
/// index of each of the `MAX_BATCH` tokens
const PLAN_W32: usize = 2 + MAX_BATCH;

/// cuMemAlloc takes whole pages: above 1 MiB a multiple of 2 MiB, above 512 KiB 1 MiB (see the memory-budget notes of
/// `KvSlot::estimate_bytes`), so a reserve is summed per buffer
fn alloc_rounded(bytes: usize) -> usize {
    match bytes {
        b if b > 1 << 20 => b.div_ceil(2 << 20) * (2 << 20),
        b if b > 512 << 10 => 1 << 20,
        b => b,
    }
}

/// scratch of the fast path: x and h quantized (quant_act layout), h in f32, the call's plan, and moe_down_fast's
/// per-entry partial sums and row-tile counters
struct Fast {
    /// tokens `xq`..`plan` hold: `MAXT`, or what `reserve_rows` grew them to for the one-pass kernels (`moe_gu_fast32`)
    rows: usize,
    xq: Buf,
    xd: Buf,
    xs: Buf,
    h: Buf,
    hq: Buf,
    hd: Buf,
    hs: Buf,
    plan: Buf,
    part: Buf,
    cnt: Buf,
}

pub struct GpuExperts {
    buf: Buf,
    /// device residency table [layers][E] of ExpSlot (offsets into `buf`, ~0 = not here), for moe_gu / moe_down
    tab: Buf,
    pub sel: Buf,
    pub wts: Buf,
    h: Buf,
    n_experts: usize,
    slots: HashMap<(usize, usize), Slot>,
    /// device buffers for one token: x in, out (sum), and scratch
    pub x: Buf,
    pub out: Buf,
    tmp_g: Buf,
    tmp_u: Buf,
    tmp_h: Buf,
    tmp_o: Buf,
    k: HashMap<&'static str, Kernel>,
    inter: usize,
    dim: usize,
    lim: f32,
    rot: u64,
    pub bytes: usize,
    /// dynamic shared memory of the fast kernels: the largest codebook table among the store's types
    smem: u32,
    /// weights repacked for the fast kernels (expert_fast.cuh); None = raw GGUF blocks (DSX_OLD_MOE=1)
    fast: Option<Fast>,
    /// adaptive residency (enable_swaps): in-flight replacements
    swap: Option<Swapper>,
    /// DSX_IQ1S_TILE_V2 of this store (`set_iq1s_v2` flips it: the speed test runs both kernels side by side)
    iq1s_v2: bool,
    /// per layer: every resident expert's (gate / up, down) type is IQ1_S, so the IQ1_S-only kernels apply (a replacement of another
    /// type clears it); false for a layer with no experts
    iq1s_layer: Vec<(bool, bool)>,
    /// per layer: (gate / up, down) bits x 2 when the layer's experts are T16
    t16: Vec<Option<(usize, usize)>>,
    t16b: Option<T16Bufs>,
    /// k-splits of this store's T16 decode GEMVs (gate/up, down), see `t16_split`
    t16_split: (usize, usize),
}

/// An expert replacing a same-type victim in place: its raw matrices go to a staging buffer and are repacked into the
/// victim's slot on the side stream; it becomes resident (table entry, `slots`) only at commit, between tokens.
struct Pending {
    l: usize,
    e: usize,
    slot: Slot,
    stage: usize,
}

struct Swapper {
    /// one staging buffer (gate | up | down raw) and one event per in-flight replacement
    stage: Vec<(Buf, Event)>,
    /// pinned ring of 32-byte table entries for async writes (at most a few dozen per token; the main stream is
    /// synchronized every token, so a slot is free again long before the ring wraps)
    ring: crate::gpu::HostBuf,
    ring_i: usize,
    free: Vec<usize>,
    pending: Vec<Pending>,
    /// recorded on the main stream before each replacement's copies, which the side stream waits for: a replacement
    /// can start while the main stream still runs the current token (whose kernels may read the victim's slot)
    after_main: Event,
}

fn gemv_name(t: GType) -> Result<&'static str> {
    Ok(match t {
        GType::Q2_0 => "gemv_q2_0",
        GType::Ptq1_0 => "gemv_ptq1_0",
        GType::Q3K => "gemv_q3_k",
        GType::Q8_0 => "gemv_q8_0",
        t => bail!("no GPU expert kernel for {t:?}"),
    })
}

/// Dynamic shared memory the fast kernels need for `t`'s codebook tables (expert_fast.cuh iq_tab), bytes.
pub fn tile_smem(t: GType) -> u32 {
    4 * match t {
        GType::Iq1S => 2048, // iq1s_grid4 (8 KB), copied per block (tile_iq1s)
        GType::Iq2S => 2048 + 256,
        GType::Iq2Xs => 1024 + 256,
        GType::Iq2Xxs => 512 + 256,
        _ => 0,
    }
}

fn is_t16(t: GType) -> bool {
    crate::t16::k2(t).is_some()
}

/// Table / prefill id of a resident type: repacked for the fast kernels (2000 + id; T16: exllamav3's tile order for
/// t16.cuh) unless the store is raw.
fn slot_id(t: GType, fast: bool) -> u32 {
    if fast { 2000 + t as u32 } else { t as u32 }
}

/// T16 decode scratch (t16.cuh t16d_*), for T tokens x K picks
struct T16Bufs {
    xpg: Buf,
    xpu: Buf,
    xpd: Buf,
    xdg: Buf,
    xsg: Buf,
    xdu: Buf,
    xsu: Buf,
    xdd: Buf,
    xsd: Buf,
    pg: Buf,
    pu: Buf,
    pd: Buf,
    h: Buf,
}
/// device pointers of a T16 decode pass's scratch (T16Bufs, or carved from a caller's buffer)
#[derive(Clone, Copy)]
pub struct T16Ptrs {
    xpg: u64,
    xpu: u64,
    xpd: u64,
    xdg: u64,
    xsg: u64,
    xdu: u64,
    xsu: u64,
    xdd: u64,
    xsd: u64,
    pg: u64,
    pu: u64,
    pd: u64,
    h: u64,
}

impl T16Ptrs {
    /// scratch bytes for `picks` (token, expert) picks, each piece 256-byte aligned
    pub fn bytes(picks: usize, dim: usize, inter: usize) -> usize {
        Self::layout(picks, dim, inter).1
    }
    fn layout(p: usize, d: usize, i: usize) -> ([usize; 13], usize) {
        let sizes = [p * d / 2, p * d / 2, p * i / 2, p * d / 256, p * d / 256, p * d / 256, p * d / 256, p * i / 256, p * i / 256, T16_SGU * p * i, T16_SGU * p * i, T16_SD * p * d, p * i];
        let mut offs = [0usize; 13];
        let mut o = 0;
        for (k, n) in sizes.iter().enumerate() {
            offs[k] = o;
            o += (n * 4).div_ceil(256) * 256;
        }
        (offs, o)
    }
    /// carve the scratch for `picks` picks out of [base, base + T16Ptrs::bytes(..))
    pub fn carve(base: u64, picks: usize, dim: usize, inter: usize) -> T16Ptrs {
        let (o, _) = Self::layout(picks, dim, inter);
        let at = |k: usize| base + o[k] as u64;
        T16Ptrs { xpg: at(0), xpu: at(1), xpd: at(2), xdg: at(3), xsg: at(4), xdu: at(5), xsu: at(6), xdd: at(7), xsd: at(8), pg: at(9), pu: at(10), pd: at(11), h: at(12) }
    }
}

impl T16Bufs {
    fn ptrs(&self) -> T16Ptrs {
        T16Ptrs {
            xpg: self.xpg.ptr,
            xpu: self.xpu.ptr,
            xpd: self.xpd.ptr,
            xdg: self.xdg.ptr,
            xsg: self.xsg.ptr,
            xdu: self.xdu.ptr,
            xsu: self.xsu.ptr,
            xdd: self.xdd.ptr,
            xsd: self.xsd.ptr,
            pg: self.pg.ptr,
            pu: self.pu.ptr,
            pd: self.pd.ptr,
            h: self.h.ptr,
        }
    }
}

/// k-splits of the T16 GEMVs: gate / up (dim / 256 = 20 groups), down (inter / 256 = 9 groups); the decode-path
/// harnesses (src/bin/t16-decode-*.rs) link these so their launches cannot drift from the engine's split counts
pub const T16_SGU: usize = 4;
pub const T16_SD: usize = 3;
/// the most k-splits `DSX_T16_SPLIT` may ask for (gate/up, down)
pub const T16_SGU_MAX: usize = 10;
pub const T16_SD_MAX: usize = 9;

/// How a GPU's T16 decode GEMVs split their k groups.
#[derive(Clone, Copy, PartialEq, Debug)]
enum T16Split {
    Fixed(usize, usize),
    /// time the candidates once at startup on this store's residents (`DSX_T16_SPLIT=auto`)
    Auto,
}

/// The decode k-splits for a GPU of compute capability `arch` (major*10+minor), from `DSX_T16_SPLIT`:
/// unset = the GPU's default, `0` = T16_SGU / T16_SD (main's numerics on every GPU), `GU,D` = both for every GPU,
/// `auto` = timed once at startup. The default is 3/1 on sm_86 (RTX 3090: an expert layer 149.7 -> 140.9 us and
/// 132 -> 123 us on two boxes, same choice when timed), T16_SGU / T16_SD elsewhere. A split changes the order the
/// per-split float partial sums are added, not the integer dot products, so outputs can differ in the last bits.
fn t16_split(arch: u32, env: Option<&str>) -> Result<T16Split> {
    Ok(match env.map(str::trim) {
        None | Some("") if arch == 86 => T16Split::Fixed(3, 1),
        None | Some("") => T16Split::Fixed(T16_SGU, T16_SD),
        Some("0") => T16Split::Fixed(T16_SGU, T16_SD),
        Some("auto") => T16Split::Auto,
        Some(v) => {
            let p: Vec<usize> = v.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>().map_err(|_| anyhow::anyhow!("DSX_T16_SPLIT={v}: expected GU,D, 0 or auto"))?;
            anyhow::ensure!(p.len() == 2 && (1..=T16_SGU_MAX).contains(&p[0]) && (1..=T16_SD_MAX).contains(&p[1]), "DSX_T16_SPLIT={v}: expected GU,D with GU in 1..={T16_SGU_MAX}, D in 1..={T16_SD_MAX}");
            T16Split::Fixed(p[0], p[1])
        }
    })
}

/// Type id of `t` repacked for the fast kernels (expert_fast.cuh), the same bytes per weight.
pub fn repacked_id(t: GType) -> Result<i32> {
    if !matches!(t, GType::Iq2Xxs | GType::Iq1S | GType::Iq2Xs | GType::Iq2S | GType::Q2K | GType::Iq3Xxs) && !is_t16(t) {
        gemv_name(t)?; // IQ2_XXS has only the fast (repacked) kernels
    }
    Ok(2000 + t as u32 as i32)
}

/// Enqueue: dst (a matrix of rows x k, same size as src) = src (raw GGUF blocks of type t) repacked.
pub fn repack(g: &Gpu, t: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
    repack_on(g, false, t, src, dst, rows, k)
}

fn repack_on(g: &Gpu, side: bool, t: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
    repacked_id(t)?;
    if let Some(k2) = crate::t16::k2(t) {
        // a matrix of `rows` outputs x `k` inputs: stored layout -> exllamav3's order
        let words = crate::t16::matrix_bytes(t, k, rows) / 4;
        let args = [Arg::I(k2 as i32), Arg::P(src), Arg::P(dst), Arg::I(k as i32), Arg::I(rows as i32)];
        let grid = ((words as u32).div_ceil(256), 1, 1);
        return if side { g.launch_side(g.kernel("repack_t16")?, grid, 256, 0, &args) } else { g.launch(g.kernel("repack_t16")?, grid, 256, 0, &args) };
    }
    repack_expert_on(g, g.kernel("repack_expert")?, side, t, src, dst, rows, k)
}

/// The non-T16 repack with its kernel (`g.kernel("repack_expert")`) in hand. A thread that launches next to others on the
/// same context (a PCIe lane) resolves it once: `cuModuleGetFunction` takes a driver lock that another thread's launch holds
/// while it waits for the GPU.
#[allow(clippy::too_many_arguments)]
pub fn repack_expert_on(g: &Gpu, kern: Kernel, side: bool, t: GType, src: u64, dst: u64, rows: usize, k: usize) -> Result<()> {
    repacked_id(t)?;
    let blocks = rows * k / t.block().0;
    let args = [Arg::I(t as u32 as i32), Arg::P(src), Arg::P(dst), Arg::I(rows as i32), Arg::I(k as i32)];
    let grid = ((blocks as u32).div_ceil(256), 1, 1);
    if side { g.launch_side(kern, grid, 256, 0, &args) } else { g.launch(kern, grid, 256, 0, &args) }
}

impl GpuExperts {
    /// Upload `which` (layer, expert) pairs into one device buffer on `g`, repacked for the fast kernels unless
    /// DSX_OLD_MOE is set.
    pub fn new(g: &Gpu, m: &Model, which: &[(usize, usize)]) -> Result<GpuExperts> {
        let c = &m.cfg;
        let cfg = ExpCfg { n_layers: c.n_layers, n_experts: c.n_experts, inter: c.inter, dim: c.dim, lim: c.swiglu_limit, rot: c.expert_rot.iter().enumerate().fold(0u64, |m, (l, &r)| m | ((r as u64) << l)) };
        let items: Vec<((usize, usize), RawExpert)> = which
            .iter()
            .map(|&(l, e)| {
                let x = &m.layers[l].experts[e];
                ((l, e), RawExpert { gate: x.gate.bytes(), up: x.up.bytes(), down: x.down.bytes(), gu: x.gate.ty, dn: x.down.ty })
            })
            .collect();
        Self::build(g, cfg, &items, std::env::var_os("DSX_OLD_MOE").is_none())
    }

    /// Upload experts given as raw GGUF bytes; `fast` = repacked for the fast kernels (else raw, for moe_gu / moe_down).
    pub fn build(g: &Gpu, c: ExpCfg, items: &[((usize, usize), RawExpert)], fast: bool) -> Result<GpuExperts> {
        if fast && (c.dim % 256 != 0 || c.inter % 256 != 0) {
            bail!("fast expert kernels need dim and inter multiples of 256");
        }
        // matrices 256-byte aligned (the fast kernels load 16-byte vectors)
        let al = |n: usize| n.next_multiple_of(256);
        let total: usize = items.iter().map(|(_, x)| al(x.gate.len()) + al(x.up.len()) + al(x.down.len())).sum();
        let buf = g.alloc(total.max(1))?;
        let stage = if fast { Some(g.alloc(items.iter().map(|(_, x)| x.gate.len().max(x.down.len())).max().unwrap_or(1))?) } else { None };
        let mut slots = HashMap::new();
        let mut off = 0u64;
        for ((l, e), x) in items {
            let mut put = |b: &[u8], t: GType, rows: usize, k: usize| -> Result<u64> {
                let p = buf.ptr + off;
                match &stage {
                    Some(s) => {
                        g.htod_sync(s.ptr, b)?;
                        repack(g, t, s.ptr, p, rows, k)?;
                    }
                    None => g.htod_sync(p, b)?,
                }
                off += al(b.len()) as u64;
                Ok(p)
            };
            for t in [x.gu, x.dn] {
                anyhow::ensure!(fast || !matches!(t, GType::Q2K | GType::Iq3Xxs), "Q2_K / IQ3_XXS experts require the fast store (unset DSX_OLD_MOE)");
                // a kernel exists for the layout; raw IQ stores (DSX_OLD_MOE) only have prefill's dequant_f16 so far
                if is_t16(t) {
                    anyhow::ensure!(fast, "T16 experts need the fast store (unset DSX_OLD_MOE)");
                } else if fast {
                    repacked_id(t)?;
                } else if !matches!(t, GType::Iq1S | GType::Iq2Xs | GType::Iq2S | GType::Iq2Xxs) {
                    gemv_name(t)?;
                }
            }
            let (gp, up, dp) = (put(x.gate, x.gu, c.inter, c.dim)?, put(x.up, x.gu, c.inter, c.dim)?, put(x.down, x.dn, c.dim, c.inter)?);
            slots.insert((*l, *e), Slot { gate: gp, up, down: dp, gu: x.gu, dn: x.dn });
        }
        g.sync()?;
        drop(stage);
        Self::assemble(g, c, buf, total, slots, fast)
    }

    /// A store with no experts of its own, for streaming: `nslots` slots of device memory, and for every streamable layer `l`
    /// (`layers[l]` = the (gate/up, down) types its experts have, None = not streamable) table entries `(l, s)`, `s < nslots`,
    /// that point at slot `s`. A caller DMAs any expert of layer `l` into a raw staging buffer, `repack`s its three matrices
    /// into slot `s` (`slot_ptrs(l, s)`) and runs it with `run_device_fast` on picks that name "expert s". Same kernels, same
    /// repacked layout as a resident store, so the result is the resident expert's. T16 layers cannot stream (their
    /// kernels keep their own scratch).
    pub fn build_stream(g: &Gpu, c: ExpCfg, nslots: usize, layers: &[Option<(GType, GType)>]) -> Result<GpuExperts> {
        anyhow::ensure!(layers.len() == c.n_layers, "build_stream: {} layer types for {} layers", layers.len(), c.n_layers);
        anyhow::ensure!((1..=c.n_experts).contains(&nslots), "build_stream: {nslots} slots for {} experts", c.n_experts);
        anyhow::ensure!(c.dim % 256 == 0 && c.inter % 256 == 0, "fast expert kernels need dim and inter multiples of 256");
        let al = |n: usize| n.next_multiple_of(256);
        let mat = |t: GType, rows: usize, k: usize| rows * k / t.block().0 * t.block().1;
        // gate and up share a type and a size: offsets of up and down inside a slot, per layer
        let shape = |l: usize| -> Result<Option<(GType, GType, usize, usize, usize)>> {
            let Some((gu, dn)) = layers[l] else { return Ok(None) };
            anyhow::ensure!(!is_t16(gu) && !is_t16(dn), "layer {l}: T16 experts cannot stream");
            repacked_id(gu)?;
            repacked_id(dn)?;
            let (gb, db) = (mat(gu, c.inter, c.dim), mat(dn, c.dim, c.inter));
            Ok(Some((gu, dn, al(gb), al(gb) + al(gb), al(gb) + al(gb) + al(db))))
        };
        let mut slot_bytes = 0;
        for l in 0..c.n_layers {
            if let Some((_, _, _, _, end)) = shape(l)? {
                slot_bytes = slot_bytes.max(end);
            }
        }
        anyhow::ensure!(slot_bytes > 0, "build_stream: no streamable layer");
        let buf = g.alloc(nslots * slot_bytes)?;
        let mut slots = HashMap::new();
        for l in 0..c.n_layers {
            let Some((gu, dn, up, down, _)) = shape(l)? else { continue };
            for s in 0..nslots {
                let base = buf.ptr + (s * slot_bytes) as u64;
                slots.insert((l, s), Slot { gate: base, up: base + up as u64, down: base + down as u64, gu, dn });
            }
        }
        Self::assemble(g, c, buf, nslots * slot_bytes, slots, true)
    }

    /// One slot of `build_stream` for the largest streamable layer: its three matrices, each 256-byte aligned (the
    /// repacked layout is as big as the GGUF blocks).
    pub fn stream_slot_bytes(c: &ExpCfg, layers: &[Option<(GType, GType)>]) -> usize {
        let al = |n: usize| n.next_multiple_of(256);
        let mat = |t: GType, rows: usize, k: usize| rows * k / t.block().0 * t.block().1;
        layers.iter().flatten().map(|&(gu, dn)| 2 * al(mat(gu, c.inter, c.dim)) + al(mat(dn, c.dim, c.inter))).max().unwrap_or(0)
    }

    /// Device bytes a `build_stream` store takes once `reserve_rows(rows)` has grown its scratch: the slots, the table, the
    /// fast kernels' scratch and the staging of one call, each buffer through cuMemAlloc's page rounding (`alloc_rounded`).
    /// `slot_bytes` = `stream_slot_bytes`.
    pub fn stream_store_bytes(c: &ExpCfg, nslots: usize, slot_bytes: usize, rows: usize) -> usize {
        let rows = rows.clamp(1, MAX_BATCH);
        let wide = moe_batch32() && rows > MAXT;
        let fr = if wide { rows } else { MAXT };
        let (nx, nh) = (fr * c.dim, fr * MAXK * c.inter);
        let plan = if wide { 1 + fr * MAXK * PLAN_W32 } else { 1 + MAXT * MAXK * 10 };
        let call = rows.max(MAXT);
        [
            nslots * slot_bytes,
            c.n_layers * c.n_experts * 32,
            // Fast: xq, xd, xs, h, hq, hd, hs, plan, part, cnt
            nx,
            nx / 256 * 4,
            nx / 64 * 2,
            nh * 4,
            nh,
            nh / 256 * 4,
            nh / 64 * 2,
            plan * 4,
            MAXT * MAXK * 8 * c.dim * 4,
            c.dim.div_ceil(16) * 4,
            // sel, wts, x, out of one call, h, tmp_g, tmp_u, tmp_h, tmp_o
            4 * call * MAXK,
            4 * call * MAXK,
            4 * call * c.dim,
            4 * call * c.dim,
            64 * c.inter,
            4 * c.inter,
            4 * c.inter,
            4 * c.inter,
            4 * c.dim,
        ]
        .into_iter()
        .map(alloc_rounded)
        .sum()
    }

    /// The part of `build` after the weights are in place: the device table from `slots`, the kernels, the T16 and fast
    /// scratch. `total` = bytes of `buf`.
    fn assemble(g: &Gpu, c: ExpCfg, buf: Buf, total: usize, slots: HashMap<(usize, usize), Slot>, fast: bool) -> Result<GpuExperts> {
        let id = |t: GType| slot_id(t, fast);
        // ExpSlot {u64 gate, up, down; i32 gu, dn} = 32 bytes, offsets relative to the store base
        let mut tab = vec![0u8; c.n_layers * c.n_experts * 32];
        for l in 0..c.n_layers {
            for e in 0..c.n_experts {
                let o = (l * c.n_experts + e) * 32;
                match slots.get(&(l, e)) {
                    Some(sl) => {
                        tab[o..o + 8].copy_from_slice(&(sl.gate - buf.ptr).to_le_bytes());
                        tab[o + 8..o + 16].copy_from_slice(&(sl.up - buf.ptr).to_le_bytes());
                        tab[o + 16..o + 24].copy_from_slice(&(sl.down - buf.ptr).to_le_bytes());
                        tab[o + 24..o + 28].copy_from_slice(&id(sl.gu).to_le_bytes());
                        tab[o + 28..o + 32].copy_from_slice(&id(sl.dn).to_le_bytes());
                    }
                    None => tab[o..o + 8].copy_from_slice(&u64::MAX.to_le_bytes()),
                }
            }
        }
        let tab = g.upload(&tab)?;
        let mut k = HashMap::new();
        for n in ["gemv_q2_0", "gemv_ptq1_0", "gemv_q3_k", "gemv_q8_0", "swiglu_s", "add_inplace", "moe_gu", "moe_down", "quant_act", "moe_gu_fast", "moe_down_fast", "moe_plan32", "moe_gu_fast32", "moe_down_fast32"] {
            k.insert(n, g.kernel(n)?);
        }
        for n in ["moe_gu_fast_iq1s", "moe_down_fast_iq1s"] {
            k.insert(n, g.kernel(n)?);
        }
        let mut t16 = vec![None; c.n_layers];
        for ((l, _), x) in &slots {
            if let (Some(a), Some(b)) = (crate::t16::k2(x.gu), crate::t16::k2(x.dn)) {
                anyhow::ensure!(t16[*l].is_none_or(|v| v == (a, b)), "layer {l}: T16 experts of different K");
                t16[*l] = Some((a, b));
            } else {
                anyhow::ensure!(!is_t16(x.gu) && !is_t16(x.dn), "layer {l}: T16 mixed with other expert types");
            }
        }
        let split = t16_split(g.arch, std::env::var("DSX_T16_SPLIT").ok().as_deref())?;
        // scratch for the split in use (main's sizes with 4/3); `auto` tries up to the maxima
        let (sgu, sd) = match split {
            T16Split::Fixed(a, b) => (a.clamp(1, (c.dim / 256).max(1)), b.clamp(1, (c.inter / 256).max(1))),
            T16Split::Auto => (T16_SGU, T16_SD),
        };
        let (cgu, cd) = if split == T16Split::Auto { (T16_SGU_MAX, T16_SD_MAX) } else { (sgu, sd) };
        let t16b = if t16.iter().any(|v| v.is_some()) {
            for n in ["t16d_prep", "t16d_gemv_3", "t16d_gemv_4", "t16d_gemv_5", "t16d_gemv0_3", "t16d_gemv0_4", "t16d_gemv0_5", "t16d_post_gu", "t16d_post_down"] {
                k.insert(n, g.kernel(n)?);
            }
            let (p, d, i) = (MAXT * MAXK, c.dim, c.inter);
            let f4 = |n: usize| g.alloc_zeroed(n * 4);
            Some(T16Bufs {
                xpg: f4(p * d / 2)?,
                xpu: f4(p * d / 2)?,
                xpd: f4(p * i / 2)?,
                xdg: f4(p * d / 256)?,
                xsg: f4(p * d / 256)?,
                xdu: f4(p * d / 256)?,
                xsu: f4(p * d / 256)?,
                xdd: f4(p * i / 256)?,
                xsd: f4(p * i / 256)?,
                pg: f4(cgu * p * i)?,
                pu: f4(cgu * p * i)?,
                pd: f4(cd * p * d)?,
                h: f4(p * i)?,
            })
        } else {
            None
        };
        let f = |n: usize| g.alloc_zeroed(n * 4);
        let fast = if fast {
            let (nx, nh) = (MAXT * c.dim, MAXT * MAXK * c.inter);
            Some(Fast {
                rows: MAXT,
                xq: g.alloc_zeroed(nx)?,
                xd: f(nx / 256)?,
                xs: g.alloc_zeroed(nx / 64 * 2)?,
                h: f(nh)?,
                hq: g.alloc_zeroed(nh)?,
                hd: f(nh / 256)?,
                hs: g.alloc_zeroed(nh / 64 * 2)?,
                plan: f(1 + MAXT * MAXK * 10)?,
                part: f(MAXT * MAXK * 8 * c.dim)?,
                cnt: f(c.dim.div_ceil(16))?,
            })
        } else {
            None
        };
        let smem = slots.values().flat_map(|s| [tile_smem(s.gu), tile_smem(s.dn)]).max().unwrap_or(0);
        let mut iq1s_layer = vec![(false, false); c.n_layers];
        for (l, flags) in iq1s_layer.iter_mut().enumerate() {
            let mut of_layer = slots.iter().filter(|((sl, _), _)| *sl == l).map(|(_, s)| (s.gu == GType::Iq1S, s.dn == GType::Iq1S));
            if let Some(first) = of_layer.next() {
                *flags = of_layer.fold(first, |a, b| (a.0 && b.0, a.1 && b.1));
            }
        }
        let mut s = GpuExperts {
            buf,
            tab,
            // staging for MAXT tokens, as before: a batch engine grows it (`reserve_rows`) after the experts are placed
            sel: g.alloc_zeroed(4 * MAXT * MAXK)?,
            wts: g.alloc_zeroed(4 * MAXT * MAXK)?,
            h: f(16 * c.inter)?,
            n_experts: c.n_experts,
            slots,
            x: f(MAXT * c.dim)?,
            out: f(MAXT * c.dim)?,
            tmp_g: f(c.inter)?,
            tmp_u: f(c.inter)?,
            tmp_h: f(c.inter)?,
            tmp_o: f(c.dim)?,
            k,
            inter: c.inter,
            dim: c.dim,
            lim: c.lim,
            rot: c.rot,
            bytes: total,
            smem,
            fast,
            swap: None,
            iq1s_v2: iq1s_tile_v2(),
            iq1s_layer,
            t16,
            t16b,
            t16_split: (sgu, sd),
        };
        if s.t16b.is_some() {
            if split == T16Split::Auto {
                s.tune_t16_split(g)?;
            } else if (sgu, sd) != (T16_SGU, T16_SD) {
                eprintln!("GPU{}: T16 decode splits {sgu}/{sd} (DSX_T16_SPLIT=0 for {T16_SGU}/{T16_SD})", g.ordinal);
            }
        }
        Ok(s)
    }

    /// `DSX_T16_SPLIT=auto`: time one decode token's T16 layer on this store's residents (after a 300 ms warm-up,
    /// candidates interleaved over three rounds) and keep another split than T16_SGU / T16_SD only when it is at least
    /// 3 % faster. Timing near that threshold can choose differently on another start, so the default is a fixed split
    /// per GPU (`t16_split`); this is for finding one on a new GPU.
    fn tune_t16_split(&mut self, g: &Gpu) -> Result<()> {
        let (ggu, gd) = (self.dim / 256, self.inter / 256);
        let clamp = |(a, b): (usize, usize)| (a.clamp(1, T16_SGU_MAX.min(ggu)), b.clamp(1, T16_SD_MAX.min(gd)));
        // the T16 layer with the most residents here, up to six of its experts as one token's picks
        let mut per: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(l, e) in self.slots.keys() {
            if self.is_t16_layer(l) {
                per.entry(l).or_default().push(e);
            }
        }
        let Some((l, mut es)) = per.into_iter().max_by_key(|(l, v)| (v.len(), usize::MAX - l)) else { return Ok(()) };
        es.sort_unstable();
        es.truncate(6.min(MAXK));
        let k = es.len();
        let (kg, kd) = self.t16[l].unwrap();
        let sel: Vec<i32> = es.iter().map(|&e| e as i32).collect();
        g.htod_sync(self.sel.ptr, &sel)?;
        g.htod_sync(self.wts.ptr, &vec![1.0f32 / k as f32; k])?;
        let mut s = 0x9e3779b9u32;
        let x: Vec<f32> = (0..self.dim)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 - 0.5) * 2.0
            })
            .collect();
        g.htod_sync(self.x.ptr, &x)?;
        let b = self.t16b.as_ref().unwrap().ptrs();
        let run = |sp: (usize, usize)| self.run_t16_on(g, l, self.sel.ptr, self.wts.ptr, k, 1, self.x.ptr, self.out.ptr, kg, kd, &b, sp);
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_millis() < 300 {
            for _ in 0..20 {
                run((T16_SGU, T16_SD))?;
            }
            g.sync()?;
        }
        let (e0, e1) = (g.timed_event()?, g.timed_event()?);
        let time = |sp: (usize, usize)| -> Result<f32> {
            g.record(e0, false)?;
            for _ in 0..40 {
                run(sp)?;
            }
            g.record(e1, false)?;
            g.event_sync(e1)?;
            Ok(g.elapsed_ms(e0, e1)? / 40.0)
        };
        let best = |cands: Vec<(usize, usize)>| -> Result<Vec<((usize, usize), f32)>> {
            let mut c: Vec<((usize, usize), f32)> = cands.into_iter().map(clamp).map(|p| (p, f32::INFINITY)).collect();
            c.dedup_by_key(|x| x.0);
            for _ in 0..3 {
                for x in c.iter_mut() {
                    x.1 = x.1.min(time(x.0)?);
                }
            }
            Ok(c)
        };
        let gu = best([2, 3, 4, 5, 7, 10].iter().map(|&a| (a, T16_SD)).collect())?;
        let bgu = gu.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0.0;
        let mut all = best([1, 2, 3, 5, 9].iter().map(|&d| (bgu, d)).chain([(T16_SGU, T16_SD)]).collect())?;
        all.extend(gu);
        let def = all.iter().filter(|x| x.0 == (T16_SGU, T16_SD)).map(|x| x.1).fold(f32::INFINITY, f32::min);
        let (bp, bt) = all.iter().copied().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        if bt * 1.03 <= def {
            self.t16_split = bp;
        }
        eprintln!(
            "GPU{} (sm_{}): T16 expert layer {:.1} us with splits {}/{}, {:.1} us with {}/{}: {}/{} (set DSX_T16_SPLIT={},{} to keep it)",
            g.ordinal, g.arch, def * 1e3, T16_SGU, T16_SD, bt * 1e3, bp.0, bp.1, self.t16_split.0, self.t16_split.1, self.t16_split.0, self.t16_split.1
        );
        Ok(())
    }

    /// Allow up to `n` in-flight replacements (fast layout only), each staging at most `max_raw` bytes.
    pub fn enable_swaps(&mut self, g: &Gpu, n: usize, max_raw: usize) -> Result<()> {
        if self.fast.is_none() || n == 0 {
            return Ok(());
        }
        let stage = (0..n).map(|_| Ok((g.alloc(max_raw)?, g.event()?))).collect::<Result<Vec<_>>>()?;
        self.swap = Some(Swapper { stage, ring: crate::gpu::HostBuf::new(32 * 1024)?, ring_i: 0, free: (0..n).rev().collect(), pending: vec![], after_main: g.event()? });
        Ok(())
    }

    /// (gate/up type, down type) of a resident expert
    pub fn types(&self, l: usize, e: usize) -> Option<(GType, GType)> {
        self.slots.get(&(l, e)).map(|s| (s.gu, s.dn))
    }

    pub fn residents(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.slots.keys().copied()
    }

    /// `residents` with each one's (gate/up type, down type): `adapt_step` walks every resident of the store each token, and `types` is a hash
    /// lookup per expert
    pub fn residents_typed(&self) -> impl Iterator<Item = ((usize, usize), (GType, GType))> + '_ {
        self.slots.iter().map(|(&k, s)| (k, (s.gu, s.dn)))
    }

    /// replacements started and not committed yet
    pub fn pending(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.swap.iter().flat_map(|s| s.pending.iter().map(|p| (p.l, p.e)))
    }

    /// free staging buffers (how many replacements can start now)
    pub fn swap_room(&self) -> usize {
        self.swap.as_ref().map_or(0, |s| s.free.len())
    }

    /// ExpSlot entry of `sl` (None = not resident) written to the device table, ordered on the main stream
    fn write_entry(&mut self, g: &Gpu, l: usize, e: usize, sl: Option<&Slot>) -> Result<()> {
        let mut b = [0u8; 32];
        match sl {
            Some(sl) => {
                let fast = self.fast.is_some();
                let id = |t: GType| slot_id(t, fast);
                b[0..8].copy_from_slice(&(sl.gate - self.buf.ptr).to_le_bytes());
                b[8..16].copy_from_slice(&(sl.up - self.buf.ptr).to_le_bytes());
                b[16..24].copy_from_slice(&(sl.down - self.buf.ptr).to_le_bytes());
                b[24..28].copy_from_slice(&id(sl.gu).to_le_bytes());
                b[28..32].copy_from_slice(&id(sl.dn).to_le_bytes());
            }
            None => b[0..8].copy_from_slice(&u64::MAX.to_le_bytes()),
        }
        let dst = self.tab.ptr + ((l * self.n_experts + e) * 32) as u64;
        match self.swap.as_mut() {
            Some(sw) => {
                let i = sw.ring_i % 1024;
                sw.ring_i += 1;
                let r = &mut sw.ring.as_mut_slice::<u8>()[i * 32..i * 32 + 32];
                r.copy_from_slice(&b);
                g.htod(dst, r)
            }
            None => g.htod_sync(dst, &b),
        }
    }

    /// Drop `victim` and start loading `new` (raw GGUF matrices `raw`, same types as the victim) into its slot; `new` is
    /// resident after commit_ready. May run while the main stream still has the current token queued: the table write
    /// follows that work on the main stream, and the copies into the slot wait for it on the side stream.
    pub fn begin_swap(&mut self, g: &Gpu, victim: (usize, usize), new: (usize, usize), raw: [&[u8]; 3]) -> Result<bool> {
        let (Some(sw), Some(vs)) = (self.swap.as_mut(), self.slots.get(&victim)) else { return Ok(false) };
        let Some(si) = sw.free.pop() else { return Ok(false) };
        let (stage, ev, after_main) = (sw.stage[si].0.ptr, sw.stage[si].1, sw.after_main);
        let (gu, dn, inter, dim) = (vs.gu, vs.dn, self.inter, self.dim);
        let slot = Slot { gate: vs.gate, up: vs.up, down: vs.down, gu, dn };
        let _ = sw;
        self.slots.remove(&victim);
        self.write_entry(g, victim.0, victim.1, None)?;
        let (og, ou) = (raw[0].len() as u64, (raw[0].len() + raw[1].len()) as u64);
        g.record(after_main, false)?;
        g.wait(after_main, true)?;
        g.htod_side(stage, raw[0])?;
        g.htod_side(stage + og, raw[1])?;
        g.htod_side(stage + ou, raw[2])?;
        repack_on(g, true, gu, stage, slot.gate, inter, dim)?;
        repack_on(g, true, gu, stage + og, slot.up, inter, dim)?;
        repack_on(g, true, dn, stage + ou, slot.down, dim, inter)?;
        g.record(ev, true)?;
        self.swap.as_mut().unwrap().pending.push(Pending { l: new.0, e: new.1, slot, stage: si });
        Ok(true)
    }

    /// Drop the in-flight replacement that brings `new` in (an exchange whose other half failed): it waits for the copy,
    /// leaves `new` out of the table and frees the stage. The victim's slot was overwritten and stays unused until the
    /// next start. False when no replacement for `new` is in flight.
    pub fn cancel_swap(&mut self, g: &Gpu, new: (usize, usize)) -> Result<bool> {
        let Some(sw) = self.swap.as_mut() else { return Ok(false) };
        let Some(i) = sw.pending.iter().position(|p| (p.l, p.e) == new) else { return Ok(false) };
        g.side_sync()?;
        let p = sw.pending.swap_remove(i);
        sw.free.push(p.stage);
        Ok(true)
    }

    /// whether a replacement bringing (l, e) in is in flight
    pub fn is_pending(&self, l: usize, e: usize) -> bool {
        self.swap.as_ref().is_some_and(|sw| sw.pending.iter().any(|p| (p.l, p.e) == (l, e)))
    }

    /// Make finished replacements resident (`all`: wait for every one). Returns the experts committed.
    pub fn commit_ready(&mut self, g: &Gpu, all: bool) -> Result<Vec<(usize, usize)>> {
        let Some(sw) = self.swap.as_mut() else { return Ok(vec![]) };
        if all && !sw.pending.is_empty() {
            g.side_sync()?;
        }
        let mut done = vec![];
        let mut i = 0;
        while i < sw.pending.len() {
            if g.done(sw.stage[sw.pending[i].stage].1)? {
                done.push(sw.pending.swap_remove(i));
            } else {
                i += 1;
            }
        }
        let mut out = vec![];
        for p in done {
            self.write_entry(g, p.l, p.e, Some(&p.slot))?;
            let f = &mut self.iq1s_layer[p.l];
            *f = (f.0 && p.slot.gu == GType::Iq1S, f.1 && p.slot.dn == GType::Iq1S);
            self.slots.insert((p.l, p.e), p.slot);
            self.swap.as_mut().unwrap().free.push(p.stage);
            out.push((p.l, p.e));
        }
        Ok(out)
    }

    /// device pointers (gate, up, down) of a resident expert and the type ids of gate/up and down as dequant_f16
    /// takes them (ggml id, or 2000 + id when repacked)
    pub fn slot_ptrs(&self, l: usize, e: usize) -> Option<(u64, u64, u64, i32, i32)> {
        let fast = self.fast.is_some();
        self.slots.get(&(l, e)).map(|s| (s.gate, s.up, s.down, slot_id(s.gu, fast) as i32, slot_id(s.dn, fast) as i32))
    }

    pub fn has(&self, l: usize, e: usize) -> bool {
        self.slots.contains_key(&(l, e))
    }

    /// true when the weights are in the fast-kernel layout
    pub fn is_fast(&self) -> bool {
        self.fast.is_some()
    }

    /// Use the IQ1_S-only kernels (true, the DSX_IQ1S_TILE_V2 default) or the merged ones for IQ1_S layers; same bits either way.
    pub fn set_iq1s_v2(&mut self, on: bool) {
        self.iq1s_v2 = on;
    }

    /// whether the IQ1_S-only kernels are in use for IQ1_S layers (see `set_iq1s_v2`)
    pub fn iq1s_v2(&self) -> bool {
        self.iq1s_v2
    }

    /// whether layer `l`'s gate / up launch and its down launch run the IQ1_S-only kernels now
    pub fn iq1s_kernels_in_use(&self, l: usize) -> (bool, bool) {
        let [(gu, _, _), (dn, _, _)] = self.moe_fast_kernels(l);
        (gu == "moe_gu_fast_iq1s", dn == "moe_down_fast_iq1s")
    }

    /// Kernel, 16-row tiles per block (the grid divisor) and block threads (x `32 * KS`) of layer `l`'s gate / up and down launches.
    fn moe_fast_kernels(&self, l: usize) -> [(&'static str, u32, u32); 2] {
        let rt = iq1s_rt();
        let (gu, dn) = self.iq1s_layer[l];
        let on = self.iq1s_v2 && KS <= 5; // the partial sums of KS warps fit the 8 KB table up to KS = 5
        let (gu, dn) = (gu && on, dn && on);
        let gu = if gu { ("moe_gu_fast_iq1s", rt, rt) } else { ("moe_gu_fast", ROWT, 1) };
        let dn = if dn { ("moe_down_fast_iq1s", rt, rt) } else { ("moe_down_fast", ROWT, 1) };
        [gu, dn]
    }

    fn gemv(&self, g: &Gpu, ty: GType, w: u64, x: u64, y: u64, rows: usize, cols: usize) -> Result<()> {
        g.launch(
            self.k[gemv_name(ty)?],
            ((rows as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[Arg::P(w), Arg::P(x), Arg::P(y), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(1), Arg::I(cols as i32), Arg::I(rows as i32)],
        )
    }

    /// Enqueue on g's stream: out (if `accumulate` is false it is zeroed first) += experts of layer `l`, input `x`
    /// (a device pointer on g).
    pub fn run(&self, g: &Gpu, l: usize, list: &[(usize, f32)], x: u64, out: u64) -> Result<()> {
        if self.fast.is_some() || std::env::var_os("DSX_MOE_DEVICE").is_some() {
            let sel: Vec<i32> = list.iter().map(|&(e, _)| e as i32).collect();
            let w: Vec<f32> = list.iter().map(|&(_, w)| w).collect();
            g.htod_sync(self.sel.ptr, &sel)?;
            g.htod_sync(self.wts.ptr, &w)?;
            return self.run_device(g, l, self.sel.ptr, self.wts.ptr, list.len(), x, out);
        }
        g.memset(out, self.dim * 4)?;
        for &(e, w) in list {
            let s = &self.slots[&(l, e)];
            self.gemv(g, s.gu, s.gate, x, self.tmp_g.ptr, self.inter, self.dim)?;
            self.gemv(g, s.gu, s.up, x, self.tmp_u.ptr, self.inter, self.dim)?;
            g.launch(
                self.k["swiglu_s"],
                ((self.inter as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(self.tmp_g.ptr), Arg::P(self.tmp_u.ptr), Arg::P(self.tmp_h.ptr), Arg::I(self.inter as i32), Arg::F(self.lim), Arg::F(w)],
            )?;
            self.gemv(g, s.dn, s.down, self.tmp_h.ptr, self.tmp_o.ptr, self.dim, self.inter)?;
            g.launch(self.k["add_inplace"], ((self.dim as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(out), Arg::P(self.tmp_o.ptr), Arg::I(self.dim as i32)])?;
        }
        Ok(())
    }
}

impl GpuExperts {
    /// Enqueue the resident picks of layer `l` (sel/wts device pointers, K picks) for one token: out = their
    /// weighted sum. Fast kernels when the store is repacked, else moe_gu / moe_down.
    pub fn run_device(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, x: u64, out: u64) -> Result<()> {
        anyhow::ensure!(self.fast.is_some() || (self.rot >> l) & 1 == 0, "rotated experts need the repacked store (unset DSX_OLD_MOE)");
        if self.fast.is_some() {
            return self.run_device_fast(g, l, sel, wts, k, 1, x, out);
        }
        g.launch(
            self.k["moe_gu"],
            ((self.inter as u32).div_ceil(4), k as u32, 1),
            128,
            0,
            &[Arg::P(self.tab.ptr), Arg::I(l as i32), Arg::I(self.n_experts as i32), Arg::P(sel), Arg::P(wts), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(x), Arg::P(self.h.ptr), Arg::I(self.inter as i32), Arg::I(self.dim as i32), Arg::F(self.lim)],
        )?;
        g.launch(
            self.k["moe_down"],
            ((self.dim as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[Arg::P(self.tab.ptr), Arg::I(l as i32), Arg::I(self.n_experts as i32), Arg::P(sel), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(self.h.ptr), Arg::P(out), Arg::I(self.inter as i32), Arg::I(self.dim as i32)],
        )
    }

    /// Enqueue T tokens' resident picks of layer `l` on the repacked store: sel/wts [T][K] and x [T][dim] device
    /// pointers, out [T][dim] = per token the weighted sum of its resident picks (0 if none). An expert picked by
    /// several tokens of a tile is read once. Four launches per tile: quantize x (+ plan), gate/up, quantize h, down.
    ///
    /// T up to `MAX_BATCH` (a batched decode step): the mma kernels take `MAXT` tokens (the 8 columns of an mma fragment),
    /// so more than that run in one pass of `moe_gu_fast32` / `moe_down_fast32`: they walk the plan's four groups of 8
    /// tokens inside one block per (expert, row tile). An expert picked by several groups is decoded once per group on
    /// the same 16-row slab of weights, back to back, where tiles are separate launches that each read it from DRAM; the
    /// repeat reads come from L1/L2 only as far as the slab stays resident (not measured: `ncu` dram__bytes_read of
    /// the two paths decides it). The call is 5 launches instead of 4 per tile. Each group is the 8-token kernel's tile
    /// (same `tile_dot`, same per-token accumulation order), so every token's row is bit-identical to a call of 8 or fewer.
    /// `DSX_MOE_BATCH32=0` (and T16 layers, which have their own kernels) run tiles of `MAXT` tokens one after another on
    /// the stream instead: an expert picked in several tiles is read once per tile (`DSX_BATCH_PROF` shows the CPU side's
    /// reads; the GPU side is bounded by `tiles * 8 * K` picks).
    #[allow(clippy::too_many_arguments)]
    pub fn run_device_fast(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64) -> Result<()> {
        self.run_device_fast_mode(g, l, sel, wts, k, t, x, out, moe_batch32())
    }

    /// `run_device_fast` with the pass chosen by the caller (the tests and A/B runs; the env switch is read once per
    /// process): `one_pass` runs more than `MAXT` tokens through the 32-token kernels when this store can, else in tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn run_device_fast_mode(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, one_pass: bool) -> Result<()> {
        self.run_device_fast_opts(g, l, sel, wts, k, t, x, out, one_pass, false)
    }

    /// `run_device_fast` for a store the caller hands mapped host memory (`x`, `out`, `sel`, `wts` may be device-mapped host addresses,
    /// Wave 15A aux exchange): the down kernel fences its host stores (`sys = 1`) before the stream writes the aux flag, and the
    /// one-pass path above `MAXT` tokens is not taken (the caller keeps copies there). Same kernels and bits as `run_device_fast`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_device_fast_host(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64) -> Result<()> {
        anyhow::ensure!(t <= MAXT, "run_device_fast_host: T = {t} (max {MAXT})");
        self.run_device_fast_opts(g, l, sel, wts, k, t, x, out, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_device_fast_opts(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, one_pass: bool, host_out: bool) -> Result<()> {
        if t == 0 || t > MAX_BATCH || k == 0 || k > MAXK {
            bail!("run_device_fast: T = {t}, K = {k} (max {MAX_BATCH}, {MAXK})");
        }
        if one_pass && self.one_pass_ready(l, t) {
            debug_assert!(!host_out, "run_device_fast_host is for at most MAXT tokens");
            return self.run_device_fast32(g, l, sel, wts, k, t, x, out);
        }
        for (t0, n) in crate::handoff::token_tiles(t) {
            let (pk, row) = ((t0 * k * 4) as u64, (t0 * self.dim * 4) as u64);
            self.run_device_fast_tile(g, l, sel + pk, wts + pk, k, n, x + row, out + row, host_out)?;
        }
        Ok(())
    }

    /// whether this store is repacked for the fast kernels (`fast.is_some()`)
    pub fn fast_store(&self) -> bool {
        self.fast.is_some()
    }

    /// Grow the per-call staging (`sel`, `wts`, `x`, `out`) from the `MAXT` rows `new` allocates to `rows <= MAX_BATCH`, the
    /// most a batched step puts through this store. Not done in `new`, so an engine that never batches places its experts
    /// exactly as before (the buffers are about 0.5 MB each at dim 5120); the batch engine reserves the VRAM for it
    /// (`BatchScratch::reserve_bytes`). Call it with no work in flight.
    pub fn reserve_rows(&mut self, g: &Gpu, rows: usize) -> Result<()> {
        anyhow::ensure!((1..=MAX_BATCH).contains(&rows), "reserve_rows: {rows} rows (max {MAX_BATCH})");
        let (picks, row) = (4 * rows * MAXK, 4 * rows * self.dim);
        if self.sel.bytes < picks {
            (self.sel, self.wts) = (g.alloc_zeroed(picks)?, g.alloc_zeroed(picks)?);
        }
        if self.x.bytes < row {
            (self.x, self.out) = (g.alloc_zeroed(row)?, g.alloc_zeroed(row)?);
        }
        // The one-pass kernels' scratch (`moe_batch32`; with DSX_MOE_BATCH32=0 nothing is allocated, so the placement is the
        // old one). All or nothing: when the VRAM budget is too tight for it (an aux GPU packed to the brim) the 8-token
        // buffers stay, `one_pass_ready` says no, and calls above `MAXT` tokens run in tiles.
        let (dim, inter) = (self.dim, self.inter);
        if let Some(f) = self.fast.as_mut().filter(|f| moe_batch32() && f.rows < rows) {
            let (nx, nh) = (rows * dim, rows * MAXK * inter);
            let fz = |n: usize| g.alloc_zeroed(n * 4);
            // part [MAXT * MAXK * 8][dim] already holds the rows * MAXK partials of moe_down_fast32, cnt is per row tile
            let grow = || -> Result<_> {
                Ok((g.alloc_zeroed(nx)?, fz(nx / 256)?, g.alloc_zeroed(nx / 64 * 2)?, fz(nh)?, g.alloc_zeroed(nh)?, fz(nh / 256)?, g.alloc_zeroed(nh / 64 * 2)?, fz(1 + rows * MAXK * PLAN_W32)?))
            };
            match grow() {
                Ok((xq, xd, xs, h, hq, hd, hs, plan)) => {
                    (f.xq, f.xd, f.xs, f.h, f.hq, f.hd, f.hs, f.plan, f.rows) = (xq, xd, xs, h, hq, hd, hs, plan, rows);
                }
                Err(e) => eprintln!("GPU{}: the one-pass expert kernels' scratch for {rows} rows was not allocated ({e:#}); batches above {MAXT} rows run their experts in tiles of {MAXT}", g.ordinal),
            }
        }
        Ok(())
    }

    /// Whether `run_device_fast_mode(.., one_pass = true)` over `t` tokens of layer `l` takes the one-pass kernels: more than
    /// `MAXT` tokens, a repacked non-T16 layer, and scratch grown by `reserve_rows` (not with DSX_MOE_BATCH32=0).
    pub fn one_pass_ready(&self, l: usize, t: usize) -> bool {
        t > MAXT && self.t16[l].is_none() && self.fast.as_ref().is_some_and(|f| f.rows >= t)
    }

    /// GPU bytes `reserve_rows(rows)` allocates for the fast scratch of one store (`rows` > MAXT: `x`/`out` staging excluded),
    /// summed per buffer with cuMemAlloc's page rounding, net of the `MAXT`-row buffers it frees; 0 for `rows` <= MAXT and
    /// with DSX_MOE_BATCH32=0 (nothing is allocated then).
    pub fn fast_rows_bytes(dim: usize, inter: usize, rows: usize) -> usize {
        if rows <= MAXT || !moe_batch32() {
            return 0;
        }
        let bufs = |r: usize, plan: usize| {
            let (nx, nh) = (r * dim, r * MAXK * inter);
            [nx, nx / 256 * 4, nx / 64 * 2, nh * 4, nh, nh / 256 * 4, nh / 64 * 2, plan * 4].into_iter().map(alloc_rounded).sum::<usize>()
        };
        bufs(rows, 1 + rows * MAXK * PLAN_W32).saturating_sub(bufs(MAXT, 1 + MAXT * MAXK * 10))
    }

    /// `run_device_fast` for `MAXT` < t <= `MAX_BATCH` tokens: quantize x, build the plan over all tokens, gate/up and down
    /// in one pass each (5 launches). `reserve_rows` has grown the scratch to at least `t` rows.
    #[allow(clippy::too_many_arguments)]
    fn run_device_fast32(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (DSX_OLD_MOE)") };
        debug_assert!(t > MAXT && t <= f.rows && t * k <= 256);
        let (dim, inter) = (self.dim, self.inter);
        let (tab, e) = (Arg::P(self.tab.ptr), Arg::I(self.n_experts as i32));
        let rot = ((self.rot >> l) & 1) as i32;
        // x quantized for all t tokens; the plan comes from moe_plan32 (quant_act's own is for 8 tokens: sel = 0 skips it)
        g.launch(
            self.k["quant_act"],
            ((dim / 256) as u32, t as u32, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(dim as i32), Arg::P(f.xq.ptr), Arg::P(f.xd.ptr), Arg::P(f.xs.ptr), Arg::P(0), tab, Arg::I(l as i32), e, Arg::I(k as i32), Arg::I(t as i32), Arg::P(f.plan.ptr), Arg::I(rot)],
        )?;
        g.launch(self.k["moe_plan32"], (1, 1, 1), 256, 0, &[Arg::P(sel), tab, Arg::I(l as i32), e, Arg::I(k as i32), Arg::I(t as i32), Arg::P(f.plan.ptr)])?;
        g.launch(
            self.k["moe_gu_fast32"],
            ((inter as u32).div_ceil(16 * ROWT), (t * k) as u32, 1),
            32 * KS,
            self.smem,
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::P(wts), Arg::I(k as i32), Arg::I(t as i32), Arg::P(self.buf.ptr), Arg::P(f.xq.ptr), Arg::P(f.xd.ptr), Arg::P(f.xs.ptr), Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::I(dim as i32), Arg::F(self.lim)],
        )?;
        g.launch(
            self.k["quant_act"],
            ((inter / 256) as u32, (t * k) as u32, 1),
            256,
            0,
            &[Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(0), tab, Arg::I(0), e, Arg::I(0), Arg::I(0), Arg::P(0), Arg::I(rot)],
        )?;
        g.launch(
            self.k["moe_down_fast32"],
            ((dim as u32).div_ceil(16 * ROWT), (t * k) as u32, 1),
            32 * KS,
            self.smem,
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::I(k as i32), Arg::I(t as i32), Arg::P(self.buf.ptr), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(out), Arg::I(inter as i32), Arg::I(dim as i32), Arg::P(f.part.ptr), Arg::P(f.cnt.ptr)],
        )
    }

    /// One tile of `run_device_fast`: 1..=MAXT tokens.
    #[allow(clippy::too_many_arguments)]
    fn run_device_fast_tile(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, host_out: bool) -> Result<()> {
        let Some(f) = self.fast.as_ref() else { bail!("expert store is not repacked (DSX_OLD_MOE)") };
        debug_assert!((1..=MAXT).contains(&t));
        debug_assert!(!(host_out && self.t16[l].is_some()), "run_device_fast_host is not for T16 layers");
        if let Some((kg, kd)) = self.t16[l] {
            return self.run_t16(g, l, sel, wts, k, t, x, out, kg, kd);
        }
        let (dim, inter) = (self.dim, self.inter);
        let (tab, e) = (Arg::P(self.tab.ptr), Arg::I(self.n_experts as i32));
        let rot = ((self.rot >> l) & 1) as i32;
        g.launch(
            self.k["quant_act"],
            ((dim / 256) as u32, t as u32, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(dim as i32), Arg::P(f.xq.ptr), Arg::P(f.xd.ptr), Arg::P(f.xs.ptr), Arg::P(sel), tab, Arg::I(l as i32), e, Arg::I(k as i32), Arg::I(t as i32), Arg::P(f.plan.ptr), Arg::I(rot)],
        )?;
        let [(gu_k, gu_div, gu_thr), (dn_k, dn_div, dn_thr)] = self.moe_fast_kernels(l);
        g.launch(
            self.k[gu_k],
            ((inter as u32).div_ceil(16 * gu_div), (t * k) as u32, 1),
            32 * KS * gu_thr,
            self.smem,
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::P(wts), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(f.xq.ptr), Arg::P(f.xd.ptr), Arg::P(f.xs.ptr), Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::I(dim as i32), Arg::F(self.lim)],
        )?;
        g.launch(
            self.k["quant_act"],
            ((inter / 256) as u32, (t * k) as u32, 1),
            256,
            0,
            &[Arg::P(f.h.ptr), Arg::I(inter as i32), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(0), tab, Arg::I(0), e, Arg::I(0), Arg::I(0), Arg::P(0), Arg::I(rot)],
        )?;
        g.launch(
            self.k[dn_k],
            ((dim as u32).div_ceil(16 * dn_div), (t * k) as u32, 1),
            32 * KS * dn_thr,
            self.smem,
            &[tab, Arg::I(l as i32), e, Arg::P(f.plan.ptr), Arg::I(k as i32), Arg::P(self.buf.ptr), Arg::P(f.hq.ptr), Arg::P(f.hd.ptr), Arg::P(f.hs.ptr), Arg::P(out), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(t as i32), Arg::P(f.part.ptr), Arg::P(f.cnt.ptr), Arg::I(host_out as i32)],
        )
    }
}

impl GpuExperts {
    /// T16 layer (t16.cuh t16d_*): per pick, prepare x for gate and up, two GEMVs, swiglu, prepare h, the down
    /// GEMV, then each token's sum. Eight launches, no host round trip.
    #[allow(clippy::too_many_arguments)]
    fn run_t16(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, kg: usize, kd: usize) -> Result<()> {
        let b = self.t16b.as_ref().unwrap().ptrs();
        self.run_t16_on(g, l, sel, wts, k, t, x, out, kg, kd, &b, self.t16_split)
    }

    /// whether layer `l`'s experts here are T16 (run_t16_ext applies)
    pub fn is_t16_layer(&self, l: usize) -> bool {
        self.t16.get(l).is_some_and(|v| v.is_some())
    }

    /// The T16 decode kernels over `t` tokens x `k` picks with any t, on scratch carved from `scratch`
    /// (T16Ptrs::bytes(t * k, ..) bytes): every pick whose expert is resident here, out [t][dim] = each token's sum
    /// (written, not added; 0 for tokens without one). Prefill uses it for resident experts with few tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn run_t16_ext(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, scratch: u64) -> Result<()> {
        let Some((kg, kd)) = self.t16[l] else { bail!("run_t16_ext: layer {l} is not T16") };
        let b = T16Ptrs::carve(scratch, t * k, self.dim, self.inter);
        self.run_t16_on(g, l, sel, wts, k, t, x, out, kg, kd, &b, (T16_SGU, T16_SD))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_t16_on(&self, g: &Gpu, l: usize, sel: u64, wts: u64, k: usize, t: usize, x: u64, out: u64, kg: usize, kd: usize, b: &T16Ptrs, (sgu, sd): (usize, usize)) -> Result<()> {
        let (dim, inter, picks) = (self.dim, self.inter, t * k);
        let (tab, base, e) = (Arg::P(self.tab.ptr), Arg::P(self.buf.ptr), Arg::I(self.n_experts as i32));
        let (li, ki, ti) = (Arg::I(l as i32), Arg::I(k as i32), Arg::I(t as i32));
        let blocks = |warps: usize| ((warps as u32).div_ceil(4), 1, 1);
        // DSX_T16_GEMV=0: the plain unstaged GEMV (same launch and output bits; for A/Bs). SM75 uses the
        // register-staged t16d_gemv_k75 twin; SM70 falls back to t16d_gemv0_*.
        let old = !g.has_turing_mma() || std::env::var("DSX_T16_GEMV").is_ok_and(|v| v == "0");
        let gemv = |k2: usize| self.k[if old { ["t16d_gemv0_3", "t16d_gemv0_4", "t16d_gemv0_5"] } else { ["t16d_gemv_3", "t16d_gemv_4", "t16d_gemv_5"] }[k2 - 3]];
        for (role, xp, xd, xs) in [(0, b.xpg, b.xdg, b.xsg), (1, b.xpu, b.xdu, b.xsu)] {
            g.launch(self.k["t16d_prep"], blocks(picks * dim / 256), 128, 0, &[Arg::P(x), Arg::I(0), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(role), Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::P(xp), Arg::P(xd), Arg::P(xs)])?;
        }
        for (role, xp, xd, xs, part) in [(0, b.xpg, b.xdg, b.xsg, b.pg), (1, b.xpu, b.xdu, b.xsu, b.pu)] {
            g.launch(gemv(kg), blocks(picks * inter / 32 * sgu), 128, 0, &[Arg::P(xp), Arg::P(xd), Arg::P(xs), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(role), Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(sgu as i32), Arg::P(part)])?;
        }
        g.launch(self.k["t16d_post_gu"], blocks(picks * inter / 128), 128, 0, &[Arg::P(b.pg), Arg::P(b.pu), Arg::I(sgu as i32), Arg::P(sel), Arg::P(wts), tab, base, li, e, ki, ti, Arg::I(dim as i32), Arg::I(inter as i32), Arg::I(kg as i32), Arg::F(self.lim), Arg::P(b.h)])?;
        g.launch(self.k["t16d_prep"], blocks(picks * inter / 256), 128, 0, &[Arg::P(b.h), Arg::I(1), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(2), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(kd as i32), Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd)])?;
        g.launch(gemv(kd), blocks(picks * dim / 32 * sd), 128, 0, &[Arg::P(b.xpd), Arg::P(b.xdd), Arg::P(b.xsd), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(2), Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(sd as i32), Arg::P(b.pd)])?;
        g.launch(self.k["t16d_post_down"], blocks(t * dim / 128), 128, 0, &[Arg::P(b.pd), Arg::I(sd as i32), Arg::P(sel), tab, base, li, e, ki, ti, Arg::I(inter as i32), Arg::I(dim as i32), Arg::I(kd as i32), Arg::P(out)])
    }
}

/// Spread experts over the stores (`caps[i]` bytes each), hottest first (a ranking from routing statistics when
/// given, else layer-major round robin from expert 0). Stores with a lower `group` fill first (static stores before
/// adaptive ones, which reshuffle at run time anyway); within a group each expert goes to the least-filled store
/// that has room, so the hot experts, and the decode work, spread evenly over GPUs that run in parallel.
/// `strategy` (`DSX_WAVE15B`, chosen by the engine: the balance split only for batched decode engines, `Off` for
/// single-token ones, see `gpumodel::Placement::batch_decode` and `place_split`) overrides that split: `interleave`
/// shares the ranking by room across all stores (the main GPU, which also runs the dense half and `sh_down`, gets its
/// proportional share), `gpu0first` gives the main GPU the hottest experts first. Either way the same experts stay
/// resident in the same total room: only their GPU changes, and the adaptive stores still swap their coldest residents
/// for the hottest CPU experts as before.
pub fn place(m: &Model, rank: Option<&[(usize, usize)]>, caps: &[usize], group: &[u8], strategy: crate::gpumodel::PlaceBalance) -> Vec<Vec<(usize, usize)>> {
    let c = &m.cfg;
    let order: Vec<(usize, usize)> = match rank {
        Some(r) => r.to_vec(),
        None => (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect(),
    };
    let size = |l: usize, e: usize| {
        let x = &m.layers[l].experts[e];
        x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()
    };
    let mut out = vec![vec![]; caps.len()];
    let hot = std::env::var("DSX_GPU1_HOT").is_ok_and(|v| v == "1");
    if hot && caps.len() > 1 {
        eprintln!("place: DSX_GPU1_HOT=1, the aux GPUs take the hottest experts before the main GPU");
    }
    let (group, weight) = place_split(strategy, caps, group, hot);
    if caps.len() > 1 && strategy != crate::gpumodel::PlaceBalance::Off {
        eprintln!("place: DSX_WAVE15B placement {strategy:?}, hottest share {weight:?}");
    }
    for ((l, e), st) in order.iter().zip(assign_weighted(order.iter().map(|&(l, e)| size(l, e)), caps, &group, &weight)) {
        if let Some(i) = st {
            out[i].push((*l, *e));
        }
    }
    out
}

/// The `group` and per-store `weight` `place` fills with under the `DSX_WAVE15B` strategy: `Off` keeps the 2baefc2
/// `hot_aux_groups` and equal weights; `Gpu0First` puts store 0 (the main GPU) in a group of its own ahead of the aux
/// stores; `Interleave` puts every store in one group so the hot ranking splits in proportion to each store's room times
/// its weight (store 0's `w0`, the aux stores' 1). One store (or a zero store 0 cap): no choice to change.
fn place_split(strategy: crate::gpumodel::PlaceBalance, caps: &[usize], group: &[u8], hot: bool) -> (Vec<u8>, Vec<f64>) {
    use crate::gpumodel::PlaceBalance;
    let one = vec![1.0f64; caps.len()];
    if caps.len() < 2 {
        return (hot_aux_groups(group, hot), one);
    }
    match strategy {
        PlaceBalance::Off => (hot_aux_groups(group, hot), one),
        PlaceBalance::Gpu0First => {
            // store 0's group 0; the aux stores keep their relative group order behind it (static before adaptive)
            let g = (0..caps.len()).map(|i| if i == 0 { 0 } else { 1u8.saturating_add(group[i]) }).collect();
            (g, one)
        }
        PlaceBalance::Interleave { w0 } => {
            let mut w = one;
            w[0] = w0;
            (vec![0u8; caps.len()], w)
        }
    }
}

/// `DSX_GPU1_HOT=1`: the aux GPUs (stores 1..) fill with the hottest experts before the main GPU (store 0) takes any, whatever
/// the stores' groups. Without it the adaptive stores (the main GPU and fast-linked aux GPUs) share a group and split the
/// ranking in proportion to their room, so the main GPU, whose stream also runs attention, the dense layers and the shared
/// expert, holds about its share of the hottest ones; a static aux store is in the first group already. A start-up order
/// only: adaptive stores swap their coldest residents for the hottest CPU experts as the server runs (`adapt_step`).
fn hot_aux_groups(group: &[u8], hot: bool) -> Vec<u8> {
    if hot { (0..group.len()).map(|i| (i == 0) as u8).collect() } else { group.to_vec() }
}

/// place's fill rule on sizes: the store each item goes to (None = no room anywhere)
fn assign(sizes: impl Iterator<Item = usize>, caps: &[usize], group: &[u8]) -> Vec<Option<usize>> {
    assign_weighted(sizes, caps, group, &vec![1.0; caps.len()])
}

/// `assign` with a per-store multiplier on the fill ratio (`weight[i]`: store `i`'s share of the hot ranking is scaled by
/// it; all 1.0 is the plain capacity-proportional split). Lower `group` first, then the least-filled `used / (cap * w)`.
fn assign_weighted(sizes: impl Iterator<Item = usize>, caps: &[usize], group: &[u8], weight: &[f64]) -> Vec<Option<usize>> {
    let mut used = vec![0usize; caps.len()];
    sizes
        .map(|s| {
            let fill = |i: usize| used[i] as f64 / (caps[i] as f64 * weight[i]);
            let pick = (0..caps.len()).filter(|&i| used[i] + s <= caps[i]).min_by(|&i, &j| group[i].cmp(&group[j]).then(fill(i).total_cmp(&fill(j))));
            if let Some(i) = pick {
                used[i] += s;
            }
            pick
        })
        .collect()
}

#[cfg(test)]
mod place_tests {
    #[test]
    fn static_first_then_balanced() {
        // two static aux stores of 2 and one adaptive main store of 3; 8 unit experts, the last one has no room
        let o = super::assign([1usize; 8].into_iter(), &[2, 2, 3], &[0, 0, 1]);
        assert_eq!(o, vec![Some(0), Some(1), Some(0), Some(1), Some(2), Some(2), Some(2), None]);
    }

    #[test]
    fn gpu1_hot_fills_the_aux_stores_before_the_main_one() {
        // a main store of 3 and two aux stores of 2, all adaptive (one group): the ranking is split by fill, main first
        let (caps, group) = ([3usize, 2, 2], [1u8, 1, 1]);
        let split = |hot| super::assign([1usize; 8].into_iter(), &caps, &super::hot_aux_groups(&group, hot));
        assert_eq!(split(false), vec![Some(0), Some(1), Some(2), Some(0), Some(1), Some(2), Some(0), None]);
        // GPU1_HOT: the four hottest fill the aux stores (balanced between them), the main store takes the next three
        assert_eq!(split(true), vec![Some(1), Some(2), Some(1), Some(2), Some(0), Some(0), Some(0), None]);
        // a static aux store was in the first group already: the knob changes nothing there
        let stat = |hot| super::assign([1usize; 8].into_iter(), &caps, &super::hot_aux_groups(&[1, 0, 0], hot));
        assert_eq!(stat(false), stat(true));
        // one store: nothing to reorder
        assert_eq!(super::hot_aux_groups(&[1], true), vec![1]);
    }

    #[test]
    fn two_store_order_unchanged() {
        // the old two-store rule: GPU1 (static) first, GPU0 takes what does not fit, smaller ones still go to GPU1
        let o = super::assign([3usize, 3, 1].into_iter(), &[4, 10], &[0, 1]);
        assert_eq!(o, vec![Some(0), Some(1), Some(0)]);
    }

    #[test]
    fn wave15b_place_split_balances_the_hot_ranking() {
        use crate::gpumodel::PlaceBalance;
        // the rig's two stores: main GPU (store 0, adaptive, group 1) of 4 and static aux (group 0) of 10
        let (caps, group) = ([4usize, 10], [1u8, 0]);
        // Off (2baefc2): the static aux store takes the hottest experts first
        let (g, w) = super::place_split(PlaceBalance::Off, &caps, &group, false);
        assert_eq!(g, vec![1, 0]);
        assert_eq!(w, vec![1.0, 1.0]);
        assert_eq!(super::assign_weighted([1usize; 8].into_iter(), &caps, &g, &w), vec![Some(1); 8]);
        // gpu0first: the main store (0) takes the hottest four, the aux store the rest
        let (g, w) = super::place_split(PlaceBalance::Gpu0First, &caps, &group, false);
        assert_eq!(g, vec![0, 1]);
        assert_eq!(
            super::assign_weighted([1usize; 8].into_iter(), &caps, &g, &w),
            vec![Some(0), Some(0), Some(0), Some(0), Some(1), Some(1), Some(1), Some(1)]
        );
        // interleave: one group, the ranking split in proportion to room (4 : 10 -> 3 and 5 of the first eight)
        let (g, w) = super::place_split(PlaceBalance::Interleave { w0: 1.0 }, &caps, &group, false);
        assert_eq!(g, vec![0, 0]);
        assert_eq!(w, vec![1.0, 1.0]);
        let il = super::assign_weighted([1usize; 8].into_iter(), &caps, &g, &w);
        assert_eq!((il.iter().filter(|&&s| s == Some(0)).count(), il.iter().filter(|&&s| s == Some(1)).count()), (3, 5));
        // a smaller GPU0 weight gives the main store fewer of the hottest experts
        let first5 = |w0: f64| {
            let (g, w) = super::place_split(PlaceBalance::Interleave { w0 }, &caps, &group, false);
            super::assign_weighted([1usize; 30].into_iter(), &caps, &g, &w)[..5].iter().filter(|&&s| s == Some(0)).count()
        };
        assert!(first5(0.25) < first5(1.0), "w0 0.25 takes fewer of the hottest than w0 1.0");
        // one store: nothing to reorder
        let (g, w) = super::place_split(PlaceBalance::Interleave { w0: 0.5 }, &[4], &[1], false);
        assert_eq!((g, w), (vec![1], vec![1.0]));
        // an aux-only first group with Gpu0First: the aux static store is still behind the main one (group 1 vs 0)
        let (g, _) = super::place_split(PlaceBalance::Gpu0First, &[2, 2, 2], &[1, 0, 1], false);
        assert_eq!(g, vec![0, 1, 2]);
    }
}

/// Experts copied out of the mmapped file into one hugepage-backed, CUDA-registered host buffer: the CPU reads them
/// at RAM speed and prefill DMAs them to GPU0 at full PCIe speed (24.7 GB/s on .102 vs 13 from 4 KB pages).
pub struct Arena {
    pub buf: crate::gpu::HostBuf,
    /// (layer, expert) -> (gate, up, down) byte ranges in buf; `replace` changes it while the server is idle
    slots: std::sync::RwLock<HashMap<(usize, usize), [(usize, usize); 3]>>,
    pub bytes: usize,
}

const DIO_ALIGN: usize = 4096;

/// A page-aligned heap buffer (O_DIRECT needs aligned destinations).
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> AlignedBuf {
        let len = len.div_ceil(DIO_ALIGN) * DIO_ALIGN;
        let ptr = unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(len, DIO_ALIGN).unwrap()) };
        assert!(!ptr.is_null(), "alloc of {len} bytes failed");
        AlignedBuf { ptr, len }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.len, DIO_ALIGN).unwrap()) };
    }
}

/// Reads byte ranges of a mapped GGUF with O_DIRECT, bypassing the page cache: the range (a slice of one of the
/// file's mmaps) is widened to 4 KiB boundaries, read into a bounce buffer and copied out.
struct DirectReader {
    files: Vec<(usize, usize, std::fs::File)>, // (map start, map len, file opened with O_DIRECT)
}

impl DirectReader {
    fn open(g: &crate::gguf::Gguf) -> Result<DirectReader> {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: i32 = 0o40000; // x86_64 Linux
        let mut files = vec![];
        for (p, map) in g.paths.iter().zip(&g.maps) {
            let f = std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p)?;
            files.push((map.as_ptr() as usize, map.len(), f));
        }
        Ok(DirectReader { files })
    }

    fn read(&self, src: &[u8], dst: &mut [u8], bounce: &mut AlignedBuf) -> std::io::Result<()> {
        use std::os::unix::fs::FileExt;
        let p = src.as_ptr() as usize;
        let Some((start, len, f)) = self.files.iter().find(|(s, n, _)| p >= *s && p + src.len() <= s + n) else {
            return Err(std::io::Error::other("range not in the model's files"));
        };
        let off = p - start;
        let a0 = off / DIO_ALIGN * DIO_ALIGN;
        let a1 = ((off + src.len()).div_ceil(DIO_ALIGN) * DIO_ALIGN).min(len.div_ceil(DIO_ALIGN) * DIO_ALIGN);
        assert!(a1 - a0 <= bounce.len);
        let b = unsafe { std::slice::from_raw_parts_mut(bounce.ptr, a1 - a0) };
        let mut done = 0;
        while done < off + src.len() - a0 {
            let n = f.read_at(&mut b[done..], (a0 + done) as u64)?;
            if n == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
            }
            done += n;
        }
        dst.copy_from_slice(&b[off - a0..off - a0 + src.len()]);
        Ok(())
    }
}

impl Arena {
    /// Copy `which` experts (in that order) until `cap` bytes; returns the arena and the experts that did not fit.
    pub fn new(m: &Model, which: &[(usize, usize)], cap: usize) -> Result<(Arena, Vec<(usize, usize)>)> {
        let size = |l: usize, e: usize| {
            let x = &m.layers[l].experts[e];
            x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()
        };
        let mut take = vec![];
        let mut rest = vec![];
        let mut tot = 0usize;
        let piece = crate::gpu::HostBuf::PIECE;
        for &(l, e) in which {
            let s = size(l, e);
            // no expert crosses a registration piece of the buffer (copies of it would fail)
            let off = if tot / piece != (tot + s - 1) / piece { (tot / piece + 1) * piece } else { tot };
            if off + s <= cap {
                take.push((l, e, off));
                tot = off + s;
            } else {
                rest.push((l, e));
            }
        }
        let t0 = std::time::Instant::now();
        let buf = crate::gpu::HostBuf::new(tot.max(1))?;
        eprintln!("arena: {:.1} GB allocated and pinned in {:.1} s", tot as f64 / 1e9, t0.elapsed().as_secs_f64());
        let base = buf.host_ptr() as usize;
        let mut slots = HashMap::new();
        for &(l, e, off) in &take {
            let x = &m.layers[l].experts[e];
            let (a, b, c) = (x.gate.bytes().len(), x.up.bytes().len(), x.down.bytes().len());
            slots.insert((l, e), [(off, a), (off + a, b), (off + a + b, c)]);
        }
        // O_DIRECT reads from the GGUF files: 5.9 GB/s on .102's NVMe for expert-sized pieces vs 3.9-4.6 through the
        // mmap, and no page cache to reclaim while the arena fills most of the server's memory cgroup (the mmap copy
        // ran at ~1 GB/s there: 107 GB in 76-121 s). Falls back to the mmap copy (e.g. a file system without O_DIRECT).
        let direct = match &m.src {
            crate::model::Source::Gguf(g) => DirectReader::open(g).ok(),
            _ => None,
        };
        use rayon::prelude::*;
        let max_mat = take.iter().map(|&(l, e, _)| size(l, e)).max().unwrap_or(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        take.par_iter().for_each_init(
            || AlignedBuf::new(max_mat + 2 * DIO_ALIGN),
            |bounce, &(l, e, off)| {
                let x = &m.layers[l].experts[e];
                let mut o = off;
                for mm in [&x.gate, &x.up, &x.down] {
                    let src = mm.bytes();
                    let dst = unsafe { std::slice::from_raw_parts_mut((base + o) as *mut u8, src.len()) };
                    if !direct.as_ref().is_some_and(|d| d.read(src, dst, bounce).is_ok()) {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        dst.copy_from_slice(src);
                    }
                    o += src.len();
                }
            },
        );
        if direct.is_none() || failed.into_inner() {
            eprintln!("arena: O_DIRECT reads unavailable for some experts, copied them through the mmap");
        }
        if std::env::var_os("DSX_ARENA_VERIFY").is_some() {
            // compare every arena byte with the mmap (slow: reads the experts again through the page cache)
            let bad = take.par_iter().filter(|&&(l, e, off)| {
                let x = &m.layers[l].experts[e];
                let mut o = off;
                [&x.gate, &x.up, &x.down].iter().any(|mm| {
                    let src = mm.bytes();
                    let d = unsafe { std::slice::from_raw_parts((base + o) as *const u8, src.len()) };
                    o += src.len();
                    d != src
                })
            }).count();
            eprintln!("arena verify: {bad} of {} experts differ from the file", take.len());
        }
        Ok((Arena { buf, slots: std::sync::RwLock::new(slots), bytes: tot }, rest))
    }

    pub fn get(&self, l: usize, e: usize) -> Option<[&[u8]; 3]> {
        let s = *self.slots.read().unwrap().get(&(l, e))?;
        let b = self.buf.as_slice::<u8>();
        Some([&b[s[0].0..s[0].0 + s[0].1], &b[s[1].0..s[1].0 + s[1].1], &b[s[2].0..s[2].0 + s[2].1]])
    }

    /// Hand expert (l, e)'s bytes to `f` while `replace` is kept out (a reader on another thread than the engine's, e.g.
    /// automatic tiering copying an expert ahead of a move, sees either the old or the new expert, never a mix).
    /// False when the arena does not hold it.
    pub fn read_locked(&self, l: usize, e: usize, f: &mut dyn FnMut([&[u8]; 3])) -> bool {
        let slots = self.slots.read().unwrap();
        let Some(s) = slots.get(&(l, e)) else { return false };
        let b = self.buf.as_slice::<u8>();
        f([&b[s[0].0..s[0].0 + s[0].1], &b[s[1].0..s[1].0 + s[1].1], &b[s[2].0..s[2].0 + s[2].1]]);
        true
    }

    /// experts held
    pub fn len(&self) -> usize {
        self.slots.read().unwrap().len()
    }

    /// Put `new`'s bytes (gate, up, down) into the place of `victim`, whose three ranges must have the same lengths;
    /// false (and nothing changed) otherwise. `get` hands out slices without a lock, so the caller must be the only
    /// user of the arena while this runs: the engine thread, with no pass running, no copy from the arena in flight
    /// and the CPU worker idle (automatic tiering does it in pauses, tier.rs).
    pub fn replace(&self, victim: (usize, usize), new: (usize, usize), parts: [&[u8]; 3]) -> bool {
        let mut slots = self.slots.write().unwrap();
        let Some(&r) = slots.get(&victim) else { return false };
        if slots.contains_key(&new) || (0..3).any(|k| r[k].1 != parts[k].len()) {
            return false;
        }
        for k in 0..3 {
            // the buffer is ours to write: no reader per the contract above
            unsafe { std::ptr::copy_nonoverlapping(parts[k].as_ptr(), self.buf.host_ptr().add(r[k].0), r[k].1) };
        }
        slots.remove(&victim);
        slots.insert(new, r);
        true
    }
}

#[cfg(test)]
mod t16_split_tests {
    use super::{T16_SD, T16_SGU, T16Split, t16_split};

    #[test]
    fn defaults_and_overrides() {
        assert_eq!(t16_split(86, None).unwrap(), T16Split::Fixed(3, 1));
        assert_eq!(t16_split(80, None).unwrap(), T16Split::Fixed(T16_SGU, T16_SD));
        assert_eq!(t16_split(120, None).unwrap(), T16Split::Fixed(T16_SGU, T16_SD));
        // 0 restores main's split on every GPU
        assert_eq!(t16_split(86, Some("0")).unwrap(), T16Split::Fixed(T16_SGU, T16_SD));
        assert_eq!(t16_split(86, Some(" 5, 2 ")).unwrap(), T16Split::Fixed(5, 2));
        assert_eq!(t16_split(80, Some("auto")).unwrap(), T16Split::Auto);
        for bad in ["4", "0,3", "11,3", "4,10", "a,b", "4,3,2"] {
            assert!(t16_split(86, Some(bad)).is_err(), "{bad}");
        }
    }
}

#[cfg(test)]
mod batch32_tests {
    use super::{GpuExperts, MAXK, MAXT, PLAN_W32, alloc_rounded, moe_batch32};
    use crate::handoff::MAX_BATCH;

    /// the one-pass kernels' token count and plan width are the constants of batch32_kernels.cuh
    #[test]
    fn cuda_moe32_defines_match() {
        let cu = include_str!("kernels/batch32_kernels.cuh");
        let define = |name: &str| -> String { cu.lines().find_map(|l| l.strip_prefix(&format!("#define {name} "))).map(|v| v.split("//").next().unwrap().trim().to_string()).unwrap_or_else(|| panic!("no #define {name}")) };
        assert_eq!(define("MOE32_T").parse::<usize>().unwrap(), MAX_BATCH);
        assert_eq!(define("MOE32_PLAN_W"), "(2 + MOE32_T)");
        assert_eq!(PLAN_W32, 2 + MAX_BATCH);
        // moe_plan32 gives one thread to each of the T * K picks
        assert!(MAX_BATCH * MAXK <= 256);
    }

    #[test]
    fn allocation_rounding_follows_cumemalloc_pages() {
        assert_eq!(alloc_rounded(100 << 10), 100 << 10);
        assert_eq!(alloc_rounded(600 << 10), 1 << 20);
        assert_eq!(alloc_rounded((1 << 20) + 1), 2 << 20);
        assert_eq!(alloc_rounded(5 << 20), 6 << 20);
    }

    #[test]
    fn fast_scratch_growth_is_zero_up_to_maxt_and_grows_with_rows() {
        let (dim, inter) = (5120, 2048);
        assert_eq!(GpuExperts::fast_rows_bytes(dim, inter, 1), 0);
        assert_eq!(GpuExperts::fast_rows_bytes(dim, inter, MAXT), 0);
        if !moe_batch32() {
            // DSX_MOE_BATCH32=0 allocates nothing
            assert_eq!(GpuExperts::fast_rows_bytes(dim, inter, 32), 0);
            return;
        }
        let (b16, b32) = (GpuExperts::fast_rows_bytes(dim, inter, 16), GpuExperts::fast_rows_bytes(dim, inter, 32));
        assert!(0 < b16 && b16 < b32, "{b16} {b32}");
        // 32 rows of h (f32) + its int8 copy dominate: a few MB, never a slot's worth
        assert!(b32 < 16 << 20, "{b32}");
    }
}
