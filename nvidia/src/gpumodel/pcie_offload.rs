//! Dual-GPU PCIe streaming of CPU-bound routed experts, in parallel with the CPU (`DSX_PCIE_OFFLOAD=0|gpu1|both`).
//!
//! Why. A batched decode step reads every RAM-resident expert its rows picked from the pinned arena through the Broadwell
//! pool, DRAM-bound at about 26 GB/s and 94% busy, while GPU0 is 71% and GPU1 83% idle. Each GPU has its own PCIe link
//! (11 GB/s measured) that reads the same arena without slowing the pool (25.9 GB/s alone; 25.4 + 11.0 + 11.0 with both
//! links streaming). So a share of each layer's CPU experts is DMA'd to a GPU, computed there, and added to the CPU's sum.
//!
//! Where it plugs in: the CPU worker (`handoff.rs`). It already owns every handoff's picks, the CPU experts of the layer
//! (`ExpertSet`) and the CPU's result `y`, which the main GPU adds in `combine_experts`. After `split_picks` the worker
//! calls `PcieOffload::begin`, which moves a share of the experts out of its sets and posts them to the GPU lanes; it
//! computes the rest on the pool; `Pending::finish` waits for the lanes' flags and adds their sums into `y`. Nothing else
//! changes: GPU0's stream, `combine_experts`, the exchange flags and DSX_DEFER's deferred slots see the same `y` they
//! always did, only computed by more hardware. Every failure path falls back to the CPU computing the experts itself.
//!
//! A lane (one per streaming GPU, `Streamer`) owns a second `Gpu` handle on the device (same primary context, own streams,
//! so it never touches the model's streams) and a thread that waits for the worker's job. Per layer it runs, for each
//! streamed expert j (heaviest first), on two streams:
//!
//! ```text
//!   copy stream  : [wait repacked(j-2)] DMA expert j (pinned arena -> raw[j%2]) [record copied(j%2)]
//!   compute stream: [wait copied(j%2)] repack raw[j%2] -> slot[j%2] (3 launches) [record repacked(j%2)]
//!                   picks row j -> device; moe kernels on slot j%2; acc (+)= out
//! ```
//!
//! so the copy engine never idles (repacking an expert is ~1/9 of its DMA) and the VRAM is two raw buffers, two repacked
//! slots and the one-call scratch of the fast kernels. The kernels are the resident store's (`GpuExperts` built by
//! `build_stream`: table entries `(layer, s)` point at slot `s`, and the picks name "expert s"), so a streamed expert is
//! the same bytes through the same code as a resident one. Experts stream in two halves under DSX_DEFER (picks added now,
//! picks added a layer late), each with its own accumulator, result slot and flag. After a half's last expert the lane
//! copies its sum (`acc`) to the pinned mailbox and writes the handoff's sequence number to the half's flag with
//! `cuStreamWriteValue32`; the worker spins on that host word.

use super::pcie_plan::{self as plan, Config, Layout, RAW_SLOTS, STORE_SLOTS};
use super::vram::dev_alloc;
use crate::cpu::pool::{pin_to, topology};
use crate::experts::{Arena, ExpCfg, GpuExperts, MAXK};
use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Event, Gpu, HostBuf, Kernel};
use crate::handoff::{ExpertSet, MAX_BATCH};
use crate::model::Model;
use anyhow::{Result, anyhow, ensure};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// the flag value a lane stores when it gave up on a handoff (sequence numbers stay far below it)
pub const FAIL: u32 = u32::MAX;
/// a lane that has not answered after this long is hung (an asynchronous GPU fault): the worker cannot tell whether the
/// lane still reads its input rows, so it aborts the process like the pool's workers do for the same reason
const HANG: Duration = Duration::from_secs(20);
/// a lane spins this long after its last job (decode layers come every few ms), then polls every 50 us until `DOZE`, then
/// every ms (the first layer after a long pause waits up to that)
const SPIN: Duration = Duration::from_millis(20);
const DOZE: Duration = Duration::from_millis(500);

/// One lane's host mailbox, pinned and mapped into its GPU (`Layout` has the offsets).
pub struct Mailbox {
    buf: HostBuf,
    lay: Layout,
}

impl Mailbox {
    pub fn new(lay: Layout) -> Result<Mailbox> {
        Ok(Mailbox { buf: HostBuf::new(lay.total())?, lay })
    }
    pub fn layout(&self) -> &Layout {
        &self.lay
    }
    /// the completion flag of half `kind` (0 = now, 1 = late)
    pub fn flag(&self, kind: usize) -> &AtomicU32 {
        // SAFETY: inside the buffer (`Layout::flag`), 4-aligned, shared only as an atomic
        unsafe { &*(self.buf.host_ptr().add(self.lay.flag(kind)) as *const AtomicU32) }
    }
    /// `n` f32 at byte offset `off`, for the lane to fill (memcpy or DMA target).
    ///
    /// # Safety
    /// Only the lane's thread calls this, only while a job runs (the worker reads a result slot only after the flag that
    /// follows the lane's last write to it), and no other reference to the range is live.
    #[allow(clippy::mut_from_ref)]
    unsafe fn f32s(&self, off: usize, n: usize) -> &mut [f32] {
        assert!(off % 4 == 0 && off + 4 * n <= self.buf.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.buf.host_ptr().add(off) as *mut f32, n) }
    }
    /// # Safety
    /// As `f32s`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn i32s(&self, off: usize, n: usize) -> &mut [i32] {
        assert!(off % 4 == 0 && off + 4 * n <= self.buf.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.buf.host_ptr().add(off) as *mut i32, n) }
    }
    /// Half `kind`'s result, [nt][dim] f32, once its flag has reached the handoff's sequence number `seq`: the flag is raised
    /// from the stream after the DMA of the slot, so the bytes are final. None before that, and after the lane failed.
    pub fn result(&self, kind: usize, seq: u32, n: usize) -> Option<&[f32]> {
        let v = self.flag(kind).load(Ordering::Acquire);
        if v == FAIL || v < seq {
            return None;
        }
        let off = self.lay.result(kind);
        assert!(off + 4 * n <= self.buf.bytes);
        // SAFETY: see above; the lane writes this slot again only for a later job, which is posted after this one is read
        Some(unsafe { std::slice::from_raw_parts(self.buf.host_ptr().add(off) as *const f32, n) })
    }
}

/// A pointer to the worker's input rows that a lane reads: valid and unchanged until the lane has raised (or failed) the
/// job's flags, which the worker waits for before it touches its rows again (`Pending::finish`).
pub struct XPtr(*const f32, usize);
unsafe impl Send for XPtr {}

impl XPtr {
    /// # Safety
    /// `x` must stay allocated and unchanged until every flag the job owes is raised (or `FAIL`).
    pub unsafe fn new(x: &[f32]) -> XPtr {
        XPtr(x.as_ptr(), x.len())
    }
}

/// One handoff's streamed experts for one lane.
pub struct Job {
    /// the handoff's sequence number (what the flags are raised to)
    pub seq: u32,
    pub layer: usize,
    pub nt: usize,
    pub top_k: usize,
    pub defer_rank: Option<usize>,
    /// [nt][dim]
    pub x: XPtr,
    /// the handoff's picks and weights [nt][top_k]
    pub sel: Vec<i32>,
    pub wts: Vec<f32>,
    /// experts to stream per half (0 = picks added now, 1 = picks added a layer late), in DMA order
    pub lists: [Vec<usize>; 2],
}

/// The GPU side of a lane: its own `Gpu` handle, the streaming store, the DMA ring and the accumulator.
pub struct Streamer {
    g: Gpu,
    store: GpuExperts,
    raw: Vec<Buf>,
    acc: Buf,
    copied: Vec<Event>,
    repacked: Vec<Event>,
    add: Kernel,
    /// `repack_expert`, resolved once: the lane's thread must not call `cuModuleGetFunction` per launch (see `repack_expert_on`)
    repack: Kernel,
    /// the mailbox in this GPU's address space (the flags are written from the stream)
    flag_dev: u64,
    dim: usize,
    inter: usize,
}

/// `Streamer` and what it holds move to the lane's thread once and are used only there afterwards (a CUDA context handle,
/// events and buffers have no thread affinity of their own; every call binds the context first).
struct SendBox<T>(T);
unsafe impl<T> Send for SendBox<T> {}
impl<T> SendBox<T> {
    fn into_inner(self) -> T {
        self.0
    }
}

fn mat_bytes(t: GType, rows: usize, k: usize) -> usize {
    rows * k / t.block().0 * t.block().1
}

/// bytes of one expert's three raw matrices (gate and up share a type)
fn raw_bytes(c: &ExpCfg, gu: GType, dn: GType) -> usize {
    2 * mat_bytes(gu, c.inter, c.dim) + mat_bytes(dn, c.dim, c.inter)
}

/// Device bytes one lane takes (estimate, each buffer through cuMemAlloc's page rounding): the store, the raw ring, the
/// accumulator.
pub fn lane_bytes(c: &ExpCfg, layers: &[Option<(GType, GType)>]) -> usize {
    let slot = GpuExperts::stream_slot_bytes(c, layers);
    let raw = layers.iter().flatten().map(|&(gu, dn)| raw_bytes(c, gu, dn)).max().unwrap_or(0);
    GpuExperts::stream_store_bytes(c, STORE_SLOTS, slot, MAX_BATCH) + RAW_SLOTS * dev_alloc(raw) + dev_alloc(MAX_BATCH * c.dim * 4)
}

pub fn exp_cfg(m: &Model) -> ExpCfg {
    let c = &m.cfg;
    ExpCfg { n_layers: c.n_layers, n_experts: c.n_experts, inter: c.inter, dim: c.dim, lim: c.swiglu_limit, rot: c.expert_rot.iter().enumerate().fold(0u64, |a, (l, &r)| a | ((r as u64) << l)) }
}

/// Per layer, the (gate/up, down) types its experts stream as (those of expert 0), or None when the layer cannot stream:
/// a type without a repacked kernel, T16, or gate and up of different types.
pub fn layer_types(m: &Model) -> Vec<Option<(GType, GType)>> {
    let c = &m.cfg;
    if c.dim % 256 != 0 || c.inter % 256 != 0 {
        return vec![None; c.n_layers];
    }
    (0..c.n_layers)
        .map(|l| {
            let x = m.layers[l].experts.first()?;
            let (gu, dn) = (x.gate.ty, x.down.ty);
            let ok = x.up.ty == gu && crate::experts::repacked_id(gu).is_ok() && crate::experts::repacked_id(dn).is_ok() && crate::t16::k2(gu).is_none() && crate::t16::k2(dn).is_none();
            ok.then_some((gu, dn))
        })
        .collect()
}

/// Device bytes the streaming lane of the main GPU takes (`DSX_PCIE_OFFLOAD=both`; 0 otherwise), for the placement's reserve
/// (`BatchScratch::reserve_bytes`). The aux GPU's lane comes out of its headroom, which is far larger than a lane.
pub fn reserve_bytes(m: &Model) -> usize {
    match Config::from_env() {
        Ok(cfg) if cfg.mode == plan::Mode::Both => lane_bytes(&exp_cfg(m), &layer_types(m)),
        _ => 0,
    }
}

/// Device bytes the first aux GPU's streaming lane takes (any mode but off, when the pinned arena it streams from exists),
/// which the placement leaves free on that GPU: the lane is built after the experts are placed.
pub fn aux_reserve_bytes(m: &Model, arena: bool) -> usize {
    match Config::from_env() {
        Ok(cfg) if cfg.active() && arena => lane_bytes(&exp_cfg(m), &layer_types(m)),
        _ => 0,
    }
}

/// DMA expert bytes (gate | up | down) to `dst` on the copy stream: one transfer when the arena stores them back to back,
/// which `Arena::new` does.
fn copy_expert(g: &Gpu, dst: u64, raw: &[&[u8]; 3]) -> Result<()> {
    let adjacent = raw[0].as_ptr().wrapping_add(raw[0].len()) == raw[1].as_ptr() && raw[1].as_ptr().wrapping_add(raw[1].len()) == raw[2].as_ptr();
    if adjacent {
        // SAFETY: three consecutive slices of one allocation
        let all = unsafe { std::slice::from_raw_parts(raw[0].as_ptr(), raw[0].len() + raw[1].len() + raw[2].len()) };
        return g.htod_side(dst, all);
    }
    let mut off = 0u64;
    for m in raw {
        g.htod_side(dst + off, m)?;
        off += m.len() as u64;
    }
    Ok(())
}

impl Streamer {
    /// A lane on `g` (a handle of its own: the streams are this lane's). `layers`: `layer_types`. Allocates the store,
    /// the raw ring and the accumulator.
    pub fn new(g: Gpu, c: ExpCfg, layers: &[Option<(GType, GType)>], mb: &Mailbox) -> Result<Streamer> {
        let mut store = GpuExperts::build_stream(&g, c, STORE_SLOTS, layers)?;
        store.reserve_rows(&g, MAX_BATCH)?;
        let raw_max = layers.iter().flatten().map(|&(gu, dn)| raw_bytes(&c, gu, dn)).max().unwrap_or(0);
        let raw = (0..RAW_SLOTS).map(|_| g.alloc(raw_max)).collect::<Result<Vec<_>>>()?;
        let acc = g.alloc_zeroed(MAX_BATCH * c.dim * 4)?;
        let copied = (0..RAW_SLOTS).map(|_| g.event()).collect::<Result<Vec<_>>>()?;
        let repacked = (0..RAW_SLOTS).map(|_| g.event()).collect::<Result<Vec<_>>>()?;
        let add = g.kernel("add_inplace")?;
        let repack = g.kernel("repack_expert")?;
        let flag_dev = mb.buf.dev_ptr(&g)?;
        g.sync()?;
        let mut st = Streamer { g, store, raw, acc, copied, repacked, add, repack, flag_dev, dim: c.dim, inter: c.inter };
        st.load_kernels(mb, layers)?;
        Ok(st)
    }

    /// Run a throw-away job for every streamed type pair, on the tile path (1 token) and the one-pass path (`MAX_BATCH`
    /// tokens), so that everything a lane does for the first time is done now. A first use inside the driver (a kernel's
    /// load on its first launch, the staging of a copy from pageable memory) does not finish while another stream of the
    /// GPU's primary context sits in a GPU-side wait (`cuStreamWaitValue32` for the CPU worker, as the engine's streams
    /// do). Without this the lane's first job never ran on the engine: the worker waited for the lane and the engine's
    /// stream for the worker (`CUDA_MODULE_LOADING=EAGER` made that hang go away). Zero weights and `seq` 0: the flags
    /// are written with the 0 they hold, and two experts per job, so that the accumulating add is launched too.
    fn load_kernels(&mut self, mb: &Mailbox, layers: &[Option<(GType, GType)>]) -> Result<()> {
        let (d, n, k) = (self.dim, self.inter, 2);
        let mut seen: Vec<(GType, GType)> = vec![];
        for (l, t) in layers.iter().enumerate() {
            let Some((gu, dn)) = *t else { continue };
            if seen.contains(&(gu, dn)) {
                continue;
            }
            seen.push((gu, dn));
            let (a, b) = (mat_bytes(gu, n, d), mat_bytes(dn, d, n));
            let zeros = vec![0u8; 2 * a + b];
            let raw = |ll: usize, _e: usize| (ll == l).then(|| [&zeros[..a], &zeros[a..2 * a], &zeros[2 * a..]]);
            for nt in [1, MAX_BATCH] {
                let x = vec![0f32; nt * d];
                let sel: Vec<i32> = (0..nt * k).map(|i| (i % k) as i32).collect();
                // SAFETY: `x` outlives the job, the streams are drained right after it
                let job = Job { seq: 0, layer: l, nt, top_k: k, defer_rank: None, x: unsafe { XPtr::new(&x) }, sel, wts: vec![0.0; nt * k], lists: [vec![0, 1], vec![]] };
                self.run(mb, &raw, &job)?;
                self.g.sync()?;
                self.g.side_sync()?;
            }
        }
        Ok(())
    }

    pub fn gpu(&self) -> &Gpu {
        &self.g
    }

    /// Enqueue `job` (everything asynchronous; the flags are raised from the stream when each half's sum is in the
    /// mailbox). `raw(layer, expert)`: the expert's gate, up and down bytes, pinned (the arena) for the DMA to overlap.
    /// On an error some work may already be queued: the caller drains the streams (`drain`) before it reuses anything.
    pub fn run<'a>(&mut self, mb: &Mailbox, raw: &dyn Fn(usize, usize) -> Option<[&'a [u8]; 3]>, job: &Job) -> Result<()> {
        let (nt, k, l, d) = (job.nt, job.top_k, job.layer, self.dim);
        let todo: Vec<(usize, usize)> = (0..2).flat_map(|kd| job.lists[kd].iter().map(move |&e| (kd, e))).collect();
        ensure!(!todo.is_empty() && todo.len() <= mb.lay.max_experts, "pcie lane: {} experts for a mailbox of {}", todo.len(), mb.lay.max_experts);
        ensure!((1..=MAX_BATCH).contains(&nt) && k >= 1 && k <= MAXK && job.sel.len() >= nt * k && job.wts.len() >= nt * k && job.x.1 == nt * d, "pcie lane: bad job shape (nt {nt}, k {k})");
        let g = &self.g;
        g.bind();
        let mut left = [job.lists[0].len(), job.lists[1].len()];
        let mut first = [true; 2];
        for (j, &(kd, e)) in todo.iter().enumerate() {
            let bytes = raw(l, e).ok_or_else(|| anyhow!("pcie lane: expert ({l}, {e}) is not in the arena"))?;
            let (r, s) = plan::ring_slots(j);
            let total = bytes[0].len() + bytes[1].len() + bytes[2].len();
            ensure!(total <= self.raw[r].bytes, "pcie lane: expert ({l}, {e}) has {total} bytes, the raw slot {}", self.raw[r].bytes);
            // copy stream: the slot's previous expert must be repacked before this one lands in it
            if plan::copy_waits_for_repack(j) {
                g.wait(self.repacked[r], true)?;
            }
            copy_expert(g, self.raw[r].ptr, &bytes)?;
            g.record(self.copied[r], true)?;
            if j == 0 {
                // the inputs go up behind the first expert's DMA request, not before it
                // SAFETY: this lane's thread is the mailbox's only writer, and no job of it is in flight but this one
                let (xs, ws) = unsafe { (mb.f32s(mb.lay.x(), nt * d), mb.f32s(mb.lay.wts(), nt * k)) };
                // SAFETY: `XPtr::new`'s contract: the worker keeps its rows until the flags are raised
                xs.copy_from_slice(unsafe { std::slice::from_raw_parts(job.x.0, job.x.1) });
                ws.copy_from_slice(&job.wts[..nt * k]);
                ensure!(self.store.x.bytes >= nt * d * 4, "pcie lane: store scratch holds {} bytes of input, a step needs {}", self.store.x.bytes, nt * d * 4);
                g.htod(self.store.x.ptr, xs)?;
                g.htod(self.store.wts.ptr, ws)?;
            }
            // compute stream
            g.wait(self.copied[r], false)?;
            let (gu, dn) = self.store.types(l, s).ok_or_else(|| anyhow!("pcie lane: layer {l} has no streaming slots"))?;
            let (gp, up, dp, _, _) = self.store.slot_ptrs(l, s).ok_or_else(|| anyhow!("pcie lane: layer {l} has no streaming slots"))?;
            let (og, ou) = (bytes[0].len() as u64, (bytes[0].len() + bytes[1].len()) as u64);
            let src = self.raw[r].ptr;
            crate::experts::repack_expert_on(g, self.repack, false, gu, src, gp, self.inter, d)?;
            crate::experts::repack_expert_on(g, self.repack, false, gu, src + og, up, self.inter, d)?;
            crate::experts::repack_expert_on(g, self.repack, false, dn, src + ou, dp, d, self.inter)?;
            g.record(self.repacked[r], false)?;
            // SAFETY: as above; every streamed expert of a job has its own picks row
            let row = unsafe { mb.i32s(mb.lay.sel(j), nt * k) };
            plan::pick_slots(&job.sel, nt, k, e, s as i32, job.defer_rank, kd == 1, row);
            g.htod(self.store.sel.ptr, row)?;
            // the half's first expert writes the accumulator, the others add through the store's output
            let out = if first[kd] { self.acc.ptr } else { self.store.out.ptr };
            self.store.run_device_fast(g, l, self.store.sel.ptr, self.store.wts.ptr, k, nt, self.store.x.ptr, out)?;
            if !first[kd] {
                g.launch(self.add, (((nt * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.acc.ptr), Arg::P(self.store.out.ptr), Arg::I((nt * d) as i32)])?;
            }
            first[kd] = false;
            left[kd] -= 1;
            if left[kd] == 0 {
                // SAFETY: as above; the worker reads this slot only once the flag below is raised
                g.dtoh(unsafe { mb.f32s(mb.lay.result(kd), nt * d) }, self.acc.ptr)?;
                g.bind();
                g.write_value(self.flag_dev + mb.lay.flag(kd) as u64, job.seq)?;
            }
        }
        Ok(())
    }

    /// Wait for everything queued on both streams (after an error, so no DMA or kernel still touches the mailbox).
    pub fn drain(&self) {
        let _ = self.g.sync();
        let _ = self.g.side_sync();
    }
}

/// How a wait on a lane's flag ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Wait {
    Done,
    Failed,
    Hung,
}

/// Spin until `flag` reaches `seq` (the lane's result is in the mailbox), `FAIL`, or `HANG` passes.
pub fn wait_flag(flag: &AtomicU32, seq: u32) -> Wait {
    let t = Instant::now();
    let mut n = 0u32;
    loop {
        let v = flag.load(Ordering::Acquire);
        if v == FAIL {
            return Wait::Failed;
        }
        if v >= seq {
            return Wait::Done;
        }
        n += 1;
        if n % 4096 == 0 && t.elapsed() > HANG {
            return Wait::Hung;
        }
        std::hint::spin_loop();
    }
}

struct LaneShared {
    mb: Mailbox,
    job: Mutex<Option<Job>>,
    /// sequence number of the last posted job
    posted: AtomicU32,
    stop: AtomicBool,
    failed: AtomicBool,
}

struct Lane {
    shared: Arc<LaneShared>,
    handle: Option<JoinHandle<()>>,
    ordinal: i32,
}

#[derive(Default)]
struct Counters {
    layers: AtomicU64,
    experts: AtomicU64,
    picks: AtomicU64,
    fallbacks: AtomicU64,
    wait_ns: AtomicU64,
}

/// What the lanes did since the process started; `since` of two snapshots is one step's worth (`DSX_BATCH_PROF=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PcieStats {
    /// handoffs (layers) that streamed at least one expert
    pub layers: u64,
    /// experts streamed (a handoff's two halves count separately)
    pub experts: u64,
    /// (token, expert) picks they carried
    pub picks: u64,
    /// lane results the CPU recomputed after a lane failed
    pub fallbacks: u64,
    /// ns the CPU worker waited for the lanes after its own experts were done
    pub wait_ns: u64,
}

impl PcieStats {
    pub fn since(&self, before: &PcieStats) -> PcieStats {
        PcieStats {
            layers: self.layers.saturating_sub(before.layers),
            experts: self.experts.saturating_sub(before.experts),
            picks: self.picks.saturating_sub(before.picks),
            fallbacks: self.fallbacks.saturating_sub(before.fallbacks),
            wait_ns: self.wait_ns.saturating_sub(before.wait_ns),
        }
    }
}

pub struct PcieOffload {
    cfg: Config,
    lanes: Vec<Lane>,
    types: Vec<Option<(GType, GType)>>,
    counters: Arc<Counters>,
}

/// Experts a handoff streamed, as the CPU would have computed them, kept until their lane answers (a failed lane's share
/// is recomputed from these).
struct Owed {
    lane: usize,
    kind: usize,
    set: ExpertSet,
}

/// One handoff's streamed experts: `finish` each half before using the CPU's `y` for it.
pub struct Pending {
    seq: u32,
    owed: Vec<Owed>,
}

fn lane_main(sh: Arc<LaneShared>, st: SendBox<Streamer>, arena: &'static Arena, cpu: Option<usize>) {
    let mut st = st.into_inner();
    if let Some(c) = cpu {
        pin_to(c);
    }
    st.g.bind();
    let (mut last, mut idle) = (0u32, Instant::now());
    let lookup = move |l: usize, e: usize| arena.get(l, e);
    loop {
        loop {
            if sh.stop.load(Ordering::Relaxed) {
                return;
            }
            let p = sh.posted.load(Ordering::Acquire);
            if p != last {
                last = p;
                break;
            }
            // spin while decode layers are coming, poll gently between steps, and barely at all when the engine is idle
            let quiet = idle.elapsed();
            if quiet < SPIN {
                std::hint::spin_loop();
            } else if quiet < DOZE {
                std::thread::sleep(Duration::from_micros(50));
            } else {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let Some(job) = sh.job.lock().unwrap().take() else { continue };
        // a panic here would leave the CPU worker waiting for a flag that never comes: it is a failed job like an error
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| st.run(&sh.mb, &lookup, &job))).unwrap_or_else(|_| Err(anyhow!("the lane thread panicked")));
        if let Err(e) = ran {
            eprintln!("pcie offload: GPU{} lane failed at layer {} ({e:#}); streaming is off from here, the CPU computes those experts", st.g.ordinal, job.layer);
            st.drain();
            sh.failed.store(true, Ordering::Release);
            // after the drain, so no queued flag write lands over it
            for kd in 0..2 {
                if !job.lists[kd].is_empty() {
                    sh.mb.flag(kd).store(FAIL, Ordering::Release);
                }
            }
        }
        idle = Instant::now();
    }
}

impl PcieOffload {
    /// Start the lanes `cfg.mode` asks for: `ordinals[i]` is lane i's GPU (the first aux GPU, then the main GPU). `None`
    /// when the mode is off, before anything is allocated. Call with the main GPU's context current afterwards.
    pub fn new(m: &'static Model, arena: &'static Arena, cfg: Config, ordinals: &[i32]) -> Result<Option<PcieOffload>> {
        if !cfg.active() {
            return Ok(None);
        }
        let n = cfg.mode.lanes();
        ensure!(ordinals.len() >= n, "DSX_PCIE_OFFLOAD needs {n} streaming GPU(s), the engine has {}", ordinals.len());
        ensure!(m.cfg.top_k <= MAXK, "pcie offload: top-{} routing, the lanes' picks arrays hold {MAXK}", m.cfg.top_k);
        let types = layer_types(m);
        ensure!(types.iter().any(|t| t.is_some()), "pcie offload: no layer has experts of a streamable type");
        let c = exp_cfg(m);
        // lanes join `po` as they start, so an error on a later one drops it and `Drop` stops the earlier ones
        let mut po = PcieOffload { cfg, lanes: Vec::with_capacity(n), types: types.clone(), counters: Arc::new(Counters::default()) };
        for (i, &ordinal) in ordinals.iter().take(n).enumerate() {
            let g = Gpu::new(ordinal)?;
            let free0 = g.mem_info().map(|x| x.0).ok();
            // each half of a handoff (now, late) can hand a lane `max_per_gpu` experts
            let lay = Layout { dim: c.dim, rows: MAX_BATCH, top_k: MAXK, max_experts: 2 * cfg.max_per_gpu };
            let mb = Mailbox::new(lay)?;
            let st = Streamer::new(g, c, &types, &mb)?;
            let measured = free0.and_then(|f| st.g.mem_info().ok().map(|(f1, _)| f.saturating_sub(f1)));
            eprintln!(
                "pcie offload: lane {i} on GPU{ordinal}: {:.1} MB of device memory (estimate {:.1} MB), {:.1} MB pinned mailbox",
                measured.unwrap_or(0) as f64 / 1e6,
                lane_bytes(&c, &types) as f64 / 1e6,
                lay.total() as f64 / 1e6
            );
            let shared = Arc::new(LaneShared { mb, job: Mutex::new(None), posted: AtomicU32::new(0), stop: AtomicBool::new(false), failed: AtomicBool::new(false) });
            let (sh, boxed) = (shared.clone(), SendBox(st));
            let cpu = topology().aux.get(i).copied();
            let handle = std::thread::Builder::new().name(format!("pcie-lane{i}")).spawn(move || lane_main(sh, boxed, arena, cpu))?;
            po.lanes.push(Lane { shared, handle: Some(handle), ordinal });
        }
        let names: Vec<String> = po.lanes.iter().map(|l| format!("GPU{}", l.ordinal)).collect();
        eprintln!(
            "pcie offload: mode={:?} lanes=[{}] frac={} min_experts={} min_tokens={} max_per_gpu={} staging={:.1} MB per lane (DSX_PCIE_OFFLOAD=0 turns it off)",
            cfg.mode,
            names.join(", "),
            cfg.frac,
            cfg.min_experts,
            cfg.min_tokens,
            cfg.max_per_gpu,
            lane_bytes(&c, &types) as f64 / 1e6
        );
        Ok(Some(po))
    }

    /// whether every lane is still healthy
    pub fn armed(&self) -> bool {
        self.lanes.iter().all(|l| !l.shared.failed.load(Ordering::Acquire))
    }

    pub fn stats(&self) -> PcieStats {
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let c = &self.counters;
        PcieStats { layers: ld(&c.layers), experts: ld(&c.experts), picks: ld(&c.picks), fallbacks: ld(&c.fallbacks), wait_ns: ld(&c.wait_ns) }
    }

    /// whether expert `e` of `layer` can stream: it is in the pinned arena and has the types its layer's slots hold
    fn streamable(&self, m: &Model, arena: &Arena, layer: usize, e: usize) -> bool {
        let Some((gu, dn)) = self.types[layer] else { return false };
        let x = &m.layers[layer].experts[e];
        x.gate.ty == gu && x.up.ty == gu && x.down.ty == dn && arena.get(layer, e).is_some()
    }

    /// Take a share of a handoff's CPU experts out of `sets` (`[now, late]`, as `split_picks` returns them) and post it to
    /// the lanes. What stays in `sets` is the CPU's. `x` [nt][dim], `sel` / `wts` [nt][top_k] are the handoff's; they must
    /// stay unchanged until `finish` has been called for every half (the worker's own copies do). Nothing is taken for
    /// fewer than `min_tokens` rows, a small set, a failed lane, or experts outside the arena.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(&self, m: &Model, arena: &Arena, seq: u32, layer: usize, nt: usize, top_k: usize, defer_rank: Option<usize>, x: &[f32], sel: &[i32], wts: &[f32], sets: [&mut ExpertSet; 2]) -> Pending {
        let mut pending = Pending { seq, owed: vec![] };
        if nt < self.cfg.min_tokens || nt > MAX_BATCH || !self.armed() {
            return pending;
        }
        let mut lists: Vec<[Vec<usize>; 2]> = (0..self.lanes.len()).map(|_| Default::default()).collect();
        for (kd, set) in sets.into_iter().enumerate() {
            let ok: Vec<bool> = set.ids.iter().map(|&e| self.streamable(m, arena, layer, e)).collect();
            let sp = plan::split_set(&self.cfg, nt, &set.w, &ok);
            if sp.gpu.iter().all(|g| g.is_empty()) {
                continue;
            }
            for (g, rows) in sp.gpu.iter().enumerate().take(self.lanes.len()) {
                if rows.is_empty() {
                    continue;
                }
                let (ids, w) = plan::take_rows(&set.ids, &set.w, nt, rows);
                lists[g][kd] = ids.clone();
                pending.owed.push(Owed { lane: g, kind: kd, set: ExpertSet { ids, w, rank: Vec::new() } });
            }
            let (ids, w) = plan::take_rows(&set.ids, &set.w, nt, &sp.keep);
            (set.ids, set.w) = (ids, w);
            set.rank.clear(); // the subset's ranks no longer match; the caller falls back to the set order
        }
        for (g, l) in lists.into_iter().enumerate() {
            if l[0].is_empty() && l[1].is_empty() {
                continue;
            }
            let lane = &self.lanes[g].shared;
            // SAFETY: `x` is the worker's row buffer, which it leaves alone until `finish` has seen this job's flags
            let job = Job { seq, layer, nt, top_k, defer_rank, x: unsafe { XPtr::new(x) }, sel: sel.to_vec(), wts: wts.to_vec(), lists: l };
            *lane.job.lock().unwrap() = Some(job);
            lane.posted.store(seq, Ordering::Release);
        }
        if !pending.owed.is_empty() {
            let c = &self.counters;
            c.layers.fetch_add(1, Ordering::Relaxed);
            for o in &pending.owed {
                c.experts.fetch_add(o.set.ids.len() as u64, Ordering::Relaxed);
                c.picks.fetch_add(o.set.w.iter().filter(|&&v| v != 0.0).count() as u64, Ordering::Relaxed);
            }
        }
        pending
    }
}

impl Pending {
    /// whether anything was streamed for half `kind`
    pub fn owes(&self, kind: usize) -> bool {
        self.owed.iter().any(|o| o.kind == kind)
    }

    /// Wait for the lanes' sums of half `kind` and add them into `y` ([nt][dim], the CPU's sum of that half). Returns the
    /// experts the CPU has to compute itself after all, when a lane failed (the caller runs them like its own and adds
    /// them to `y`); a hung lane aborts the process.
    pub fn finish(&mut self, po: &PcieOffload, kind: usize, y: &mut [f32]) -> Option<ExpertSet> {
        let t = Instant::now();
        let (mine, rest): (Vec<Owed>, Vec<Owed>) = std::mem::take(&mut self.owed).into_iter().partition(|o| o.kind == kind);
        self.owed = rest;
        let mut redo: Option<ExpertSet> = None;
        for o in mine {
            let lane = &po.lanes[o.lane];
            let done = match wait_flag(lane.shared.mb.flag(kind), self.seq) {
                // the flag can still turn to FAIL after it was raised (the lane's next half failed): `result` says no then
                Wait::Done => match lane.shared.mb.result(kind, self.seq, y.len()) {
                    Some(r) => {
                        for (a, b) in y.iter_mut().zip(r) {
                            *a += *b;
                        }
                        true
                    }
                    None => false,
                },
                Wait::Failed => false,
                Wait::Hung => {
                    eprintln!("fatal: the PCIe streaming lane on GPU{} did not answer for {HANG:?} (layer visit {}); it may still read the CPU worker's rows", lane.ordinal, self.seq);
                    std::process::abort()
                }
            };
            if !done {
                po.counters.fallbacks.fetch_add(1, Ordering::Relaxed);
                let r = redo.get_or_insert_with(ExpertSet::default);
                r.ids.extend_from_slice(&o.set.ids);
                r.w.extend_from_slice(&o.set.w);
            }
        }
        po.counters.wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        redo
    }
}

impl Drop for PcieOffload {
    fn drop(&mut self) {
        for l in &self.lanes {
            l.shared.stop.store(true, Ordering::Release);
        }
        for l in &mut self.lanes {
            if let Some(h) = l.handle.take() {
                let _ = h.join();
            }
        }
    }
}
