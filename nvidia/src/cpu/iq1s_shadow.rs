//! The 2-bit shadow of the CPU's IQ1_S experts: `qdot::repack_iq1s_r2` copies of the matrices the CPU computes, in one
//! 2 MiB-aligned transparent-huge-page buffer, which `CpuMoe` runs `rows_iq1_s_r2` on (74 bytes per 256 weights instead of
//! IQ1_S's 50, but no codebook lookup: about 2.4x fewer cycles per block). The originals stay where they are: the pinned arena
//! is what the GPUs stream and swap from, and what an expert falls back to when it has no shadow.
//!
//! An expert is found by the addresses and lengths of its three source slices, which are `'static` (the arena is leaked, so an
//! address is never reused). The arena is written after start-up in exactly one place, `Arena::replace` (automatic tiering puts
//! another expert's bytes into a victim's slot, same addresses and lengths), and the one caller of that, `GpuModel::tier_step`,
//! calls `forget` for the victim: its entry stops matching, and whoever is in the slot now runs the IQ1_S kernels. So do an
//! expert the GPU held at start-up and later hands back to the CPU, an SSD-tier or file-backed expert, and one that did not fit:
//! no entry, the IQ1_S kernels, the same bits.
//!
//! DSX_IQ1S_REPACK=0|1|auto (default auto: on for the Haswell/Broadwell-class cores the kernel was written for; 1 forces it on
//! any AVX2 core; 0 allocates nothing), DSX_IQ1S_REPACK_MAX_GB caps the shadow, and `tier::ram_headroom` (MemAvailable and the
//! memory cgroup, less their reserves: 16 GiB and 4 GiB) caps it as well. A pinned IQ1_S kernel (DSX_IQ1S_REF, DSX_CPU_IQ1S)
//! turns the shadow off, so that parity and A/B runs read what they pinned.

use super::qdot::{IQ1S_R2_BLOCK, iq1s_r2_auto, iq1s_r2_supported, repack_iq1s_r2_uninit};
use crate::gguf::GType;
use rayon::prelude::*;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering::*};

const IQ1S_BLOCK: usize = 50;
const HUGE: usize = 2 << 20;
const NONE: usize = usize::MAX;

/// One expert's source matrices (gate, up, down) as the CPU reads them.
pub struct Src {
    pub gu: GType,
    pub dn: GType,
    pub w: [&'static [u8]; 3],
}

impl Src {
    /// Bytes of the shadow of matrix `i` (0 where it is not IQ1_S), 64-byte aligned.
    fn shadow_bytes(&self, i: usize) -> usize {
        let ty = if i < 2 { self.gu } else { self.dn };
        let n = self.w[i].len();
        if ty == GType::Iq1S && n > 0 && n % IQ1S_BLOCK == 0 { (n / IQ1S_BLOCK * IQ1S_R2_BLOCK).next_multiple_of(64) } else { 0 }
    }
}

struct Entry {
    /// source addresses and lengths of gate, up, down: the identity of the expert
    src: [usize; 3],
    len: [usize; 3],
    /// byte offset of each matrix's shadow in the buffer (`NONE`: the matrix has none)
    off: [usize; 3],
    /// false once the source bytes have been replaced (`forget`): the shadow is of another expert's weights
    live: AtomicBool,
}

struct Buf {
    ptr: *mut u8,
    size: usize,
}

impl Buf {
    /// `bytes` rounded up to 2 MiB, 2 MiB-aligned, asked to be backed by huge pages before the first touch. Not initialised:
    /// every byte a slice is made of is written by the repack first.
    fn new(bytes: usize) -> Option<Buf> {
        let size = bytes.next_multiple_of(HUGE);
        let ptr = unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(size, HUGE).ok()?) };
        if ptr.is_null() {
            return None;
        }
        madvise_huge(ptr, size);
        Some(Buf { ptr, size })
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.size, HUGE).unwrap()) };
    }
}

pub struct Iq1sShadow {
    buf: Buf,
    map: HashMap<usize, Entry>,
    /// experts with a shadow, and shadow bytes written
    pub experts: usize,
    pub bytes: usize,
}

unsafe impl Send for Iq1sShadow {}
unsafe impl Sync for Iq1sShadow {}

impl Iq1sShadow {
    /// Shadow the experts `srcs` in order, as many as fit in `cap` bytes (the first one that does not ends it: callers pass
    /// the hottest first). Experts without an IQ1_S matrix are skipped. None when nothing fits or the buffer cannot be had.
    pub fn build(srcs: &[Src], cap: usize) -> Option<Iq1sShadow> {
        let mut used = 0usize;
        let mut chosen: Vec<(&Src, [usize; 3])> = vec![];
        for s in srcs {
            let sz: [usize; 3] = std::array::from_fn(|i| s.shadow_bytes(i));
            let total: usize = sz.iter().sum();
            if total == 0 {
                continue;
            }
            if used + total > cap {
                break;
            }
            let mut off = [NONE; 3];
            let mut at = used;
            for i in 0..3 {
                if sz[i] > 0 {
                    off[i] = at;
                    at += sz[i];
                }
            }
            chosen.push((s, off));
            used += total;
        }
        if chosen.is_empty() {
            return None;
        }
        let buf = Buf::new(used)?;
        // matrix jobs in buffer order, ~1 GiB at a time so that memory pressure can be waited out between groups: faulting
        // a hundred GB of huge pages on all cores once drove the system's OOM daemon to kill the process
        let base = buf.ptr as usize;
        let jobs: Vec<(usize, &'static [u8])> = chosen.iter().flat_map(|(s, off)| (0..3).filter(|&i| off[i] != NONE).map(move |i| (off[i], s.w[i]))).collect();
        let (mut i, mut waited) = (0, 0f64);
        while i < jobs.len() {
            let mut j = i;
            let mut bytes = 0;
            while j < jobs.len() && bytes < 1 << 30 {
                bytes += jobs[j].1.len() / IQ1S_BLOCK * IQ1S_R2_BLOCK;
                j += 1;
            }
            jobs[i..j].par_iter().for_each(|&(off, src)| {
                // the jobs' ranges are disjoint (offsets laid out above), so no two threads write the same byte
                let dst = unsafe { std::slice::from_raw_parts_mut((base + off) as *mut MaybeUninit<u8>, src.len() / IQ1S_BLOCK * IQ1S_R2_BLOCK) };
                repack_iq1s_r2_uninit(src, dst);
            });
            i = j;
            while waited < 60.0 && mem_pressure() > 20.0 {
                std::thread::sleep(std::time::Duration::from_millis(500));
                waited += 0.5;
            }
        }
        let map = chosen
            .iter()
            .map(|(s, off)| {
                let src = std::array::from_fn(|i| s.w[i].as_ptr() as usize);
                (src[0], Entry { src, len: std::array::from_fn(|i| s.w[i].len()), off: *off, live: AtomicBool::new(true) })
            })
            .collect();
        Some(Iq1sShadow { experts: chosen.len(), bytes: used, buf, map })
    }

    /// The shadows of the matrices of the expert whose source slices are `gate`, `up`, `down` (None for a matrix with none), or
    /// None when this is not an expert the shadow was built from, or its source bytes have been replaced since (`forget`).
    pub fn get(&'static self, gate: &[u8], up: &[u8], down: &[u8]) -> Option<[Option<&'static [u8]>; 3]> {
        let e = self.map.get(&(gate.as_ptr() as usize))?;
        let (w, p) = ([gate, up, down], [gate.as_ptr() as usize, up.as_ptr() as usize, down.as_ptr() as usize]);
        if !e.live.load(Acquire) || e.src != p || e.len != std::array::from_fn(|i| w[i].len()) {
            return None;
        }
        Some(std::array::from_fn(|i| {
            (e.off[i] != NONE).then(|| unsafe { std::slice::from_raw_parts(self.buf.ptr.add(e.off[i]), e.len[i] / IQ1S_BLOCK * IQ1S_R2_BLOCK) })
        }))
    }

    /// The expert whose gate slice starts at `gate_addr` no longer holds the bytes it was shadowed from: `get` stops finding it.
    pub fn forget(&self, gate_addr: usize) {
        if let Some(e) = self.map.get(&gate_addr) {
            e.live.store(false, Release);
        }
    }

    /// Start of the buffer (2 MiB aligned).
    pub fn base(&self) -> usize {
        self.buf.ptr as usize
    }
}

/// The installed shadow (None until `setup`), and a switch to run without it (`cpubench ab iq1s-r2`'s A/B).
static SHADOW: RwLock<Option<&'static Iq1sShadow>> = RwLock::new(None);
static ENABLED: AtomicBool = AtomicBool::new(true);

/// The shadow `CpuMoe` should use: the installed one unless `set_enabled(false)`.
pub fn active() -> Option<&'static Iq1sShadow> {
    if ENABLED.load(Relaxed) { *SHADOW.read().unwrap() } else { None }
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Relaxed);
}

/// Make `sh` the shadow of the process (the previous one, if any, stays allocated: callers may still hold its slices).
pub fn install(sh: Iq1sShadow) -> &'static Iq1sShadow {
    let sh: &'static Iq1sShadow = Box::leak(Box::new(sh));
    *SHADOW.write().unwrap() = Some(sh);
    sh
}

/// `gate` (an arena expert's gate slice) is about to hold, or now holds, other bytes than the shadow was made from: forget it.
/// For `Arena::replace`'s caller, in the pause where no CPU work is running.
pub fn forget(gate: &[u8]) {
    if let Some(sh) = *SHADOW.read().unwrap() {
        sh.forget(gate.as_ptr() as usize);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    On,
    Auto,
}

/// DSX_IQ1S_REPACK: "0" / "off" / "false" / "no", "1" / "on" / "true" / "yes", and "auto" (also unset and empty); anything else
/// is Auto, with the text that said so.
fn mode_from_env(v: Option<&str>) -> (Mode, Option<String>) {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("auto") => (Mode::Auto, None),
        Some("0" | "off" | "false" | "no") => (Mode::Off, None),
        Some("1" | "on" | "true" | "yes") => (Mode::On, None),
        Some(other) => (Mode::Auto, Some(format!("DSX_IQ1S_REPACK={other:?} is not 0, 1 or auto: taken as auto"))),
    }
}

/// DSX_IQ1S_REPACK_MAX_GB: a finite number of GB, 0 or more; anything else is ignored, with the text that said so.
fn max_gb_from_env(v: Option<&str>) -> (Option<f64>, Option<String>) {
    match v.map(str::trim) {
        None | Some("") => (None, None),
        Some(s) => match s.parse::<f64>() {
            Ok(g) if g.is_finite() && g >= 0.0 => (Some(g), None),
            _ => (None, Some(format!("DSX_IQ1S_REPACK_MAX_GB={s:?} is not a number of GB: no cap from it"))),
        },
    }
}

/// Bytes the shadow may take: the memory headroom (`tier::ram_headroom`), and at most `max_gb` GB when that is set.
fn cap_bytes(headroom: usize, max_gb: Option<f64>) -> usize {
    max_gb.map_or(headroom, |g| headroom.min((g * 1e9) as usize))
}

/// Build and install the shadow of the CPU's experts (hottest first) under DSX_IQ1S_REPACK, and say what it did in one line.
pub fn setup(experts: impl Iterator<Item = Src>) {
    let (mode, warn) = mode_from_env(std::env::var("DSX_IQ1S_REPACK").ok().as_deref());
    let (max_gb, warn_gb) = max_gb_from_env(std::env::var("DSX_IQ1S_REPACK_MAX_GB").ok().as_deref());
    for w in warn.into_iter().chain(warn_gb) {
        eprintln!("iq1s repack: {w}");
    }
    if mode == Mode::Off {
        eprintln!("iq1s repack: off (DSX_IQ1S_REPACK=0)");
        return;
    }
    if !iq1s_r2_supported() {
        eprintln!("iq1s repack: off (needs the AVX2 CPU kernels)");
        return;
    }
    if !super::qdot::iq1s_kernel_is_auto() {
        eprintln!("iq1s repack: off (DSX_IQ1S_REF / DSX_CPU_IQ1S pins an IQ1_S kernel)");
        return;
    }
    if mode == Mode::Auto && !iq1s_r2_auto() {
        eprintln!("iq1s repack: off (auto is for Haswell/Broadwell-class cores; DSX_IQ1S_REPACK=1 forces it on)");
        return;
    }
    let srcs: Vec<Src> = experts.filter(|s| (0..3).any(|i| s.shadow_bytes(i) > 0)).collect();
    if srcs.is_empty() {
        return; // no IQ1_S experts on the CPU: nothing to say
    }
    let headroom = crate::tier::ram_headroom() as usize;
    let cap = cap_bytes(headroom, max_gb);
    let t = std::time::Instant::now();
    match Iq1sShadow::build(&srcs, cap) {
        Some(sh) => {
            let sh = install(sh);
            let huge = huge_pct(sh.base(), sh.buf.size).map_or("n/a".to_string(), |p| format!("{p:.0}%"));
            eprintln!(
                "iq1s repack: {}/{} CPU experts -> {:.1} GB in {:.1}s, 2 MiB pages {huge} (memory headroom {:.0} GB, cap {:.0} GB)",
                sh.experts,
                srcs.len(),
                sh.bytes as f64 / 1e9,
                t.elapsed().as_secs_f64(),
                headroom as f64 / 1e9,
                cap as f64 / 1e9
            );
        }
        None => eprintln!("iq1s repack: off (no expert fits: memory headroom {:.1} GB, cap {:.1} GB)", headroom as f64 / 1e9, cap as f64 / 1e9),
    }
}

/// /proc/pressure/memory's "some avg10" (percent of the last 10 s with a task stalled on memory)
fn mem_pressure() -> f64 {
    std::fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|s| s.lines().next().and_then(|l| l.split_whitespace().find_map(|w| w.strip_prefix("avg10=")).and_then(|v| v.parse().ok())))
        .unwrap_or(0.0)
}

#[cfg(target_os = "linux")]
fn madvise_huge(p: *mut u8, len: usize) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    unsafe { madvise(p as *mut _, len, MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
fn madvise_huge(_: *mut u8, _: usize) {}

/// Percent of the resident part of [addr, addr + len) that is in 2 MiB pages (smaps' AnonHugePages over Rss).
fn huge_pct(addr: usize, len: usize) -> Option<f64> {
    let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
    let (mut inside, mut rss, mut huge) = (false, 0usize, 0usize);
    for l in smaps.lines() {
        if let Some((range, _)) = l.split_once(' ').filter(|(r, _)| r.contains('-') && r.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')) {
            let (lo, hi) = range.split_once('-')?;
            let (lo, hi) = (usize::from_str_radix(lo, 16).ok()?, usize::from_str_radix(hi, 16).ok()?);
            inside = lo < addr + len && addr < hi;
        } else if inside {
            let kb = |k: &str| l.strip_prefix(k).and_then(|r| r.split_whitespace().next()?.parse::<usize>().ok());
            rss += kb("Rss:").unwrap_or(0);
            huge += kb("AnonHugePages:").unwrap_or(0);
        }
    }
    (rss > 0).then(|| 100.0 * huge as f64 / rss as f64)
}

#[cfg(test)]
mod tests {
    use super::super::qdot::repack_iq1s_r2;
    use super::super::qdot::tests::{Rng, rand_rows};
    use super::*;

    fn leak(v: Vec<u8>) -> &'static [u8] {
        Box::leak(v.into_boxed_slice())
    }

    /// Four small experts: (IQ1_S, Q2_K) with only gate and up shadowed, (IQ2_XXS, IQ1_S) with only down, (IQ2_S, Q2_K)
    /// with none, and (IQ1_S, IQ1_S) with all three; 512 weights per row, 4 rows per matrix.
    fn experts(rng: &mut Rng) -> Vec<Src> {
        let (cols, nr) = (512usize, 4usize);
        let mut m = |ty| leak(rand_rows(ty, nr, cols, rng));
        vec![
            Src { gu: GType::Iq1S, dn: GType::Q2K, w: [m(GType::Iq1S), m(GType::Iq1S), m(GType::Q2K)] },
            Src { gu: GType::Iq2Xxs, dn: GType::Iq1S, w: [m(GType::Iq2Xxs), m(GType::Iq2Xxs), m(GType::Iq1S)] },
            Src { gu: GType::Iq2S, dn: GType::Q2K, w: [m(GType::Iq2S), m(GType::Iq2S), m(GType::Q2K)] },
            Src { gu: GType::Iq1S, dn: GType::Iq1S, w: [m(GType::Iq1S), m(GType::Iq1S), m(GType::Iq1S)] },
        ]
    }

    fn shadow_of(src: &[u8]) -> Vec<u8> {
        let mut d = vec![0u8; src.len() / 50 * IQ1S_R2_BLOCK];
        repack_iq1s_r2(src, &mut d);
        d
    }

    #[test]
    fn policy_helpers() {
        let m = |v| mode_from_env(v);
        assert_eq!(m(None), (Mode::Auto, None));
        assert_eq!(m(Some("")), (Mode::Auto, None));
        assert_eq!(m(Some("auto")), (Mode::Auto, None));
        for v in ["0", "off", "OFF", " false ", "no"] {
            assert_eq!(m(Some(v)), (Mode::Off, None), "{v:?}");
        }
        for v in ["1", "on", "True", "yes"] {
            assert_eq!(m(Some(v)), (Mode::On, None), "{v:?}");
        }
        let (mode, why) = m(Some("junk"));
        assert!(mode == Mode::Auto && why.is_some_and(|w| w.contains("junk")));
        assert_eq!(max_gb_from_env(None), (None, None));
        assert_eq!(max_gb_from_env(Some("")), (None, None));
        assert_eq!(max_gb_from_env(Some(" 12.5 ")), (Some(12.5), None));
        assert_eq!(max_gb_from_env(Some("0")), (Some(0.0), None));
        for bad in ["-3", "nan", "inf", "x", "1e999"] {
            let (g, why) = max_gb_from_env(Some(bad));
            assert!(g.is_none() && why.is_some(), "{bad:?}");
        }
        assert_eq!(cap_bytes(84 << 30, None), 84 << 30);
        assert_eq!(cap_bytes(0, None), 0);
        assert_eq!(cap_bytes(100 << 30, Some(1.0)), 1_000_000_000);
        assert_eq!(cap_bytes(100 << 30, Some(1e6)), 100 << 30);
        assert_eq!(cap_bytes(100 << 30, Some(0.0)), 0);
    }

    /// The buffer is 2 MiB aligned and every shadow matrix 64-byte aligned, holds exactly the repack of its source, and the
    /// lookup finds an expert only by its own source slices.
    #[test]
    fn build_and_lookup() {
        let mut rng = Rng(0x51ad_0117_f00d_0001);
        let srcs = experts(&mut rng);
        let sh: &'static Iq1sShadow = Box::leak(Box::new(Iq1sShadow::build(&srcs, usize::MAX).unwrap()));
        assert_eq!(sh.base() % HUGE, 0);
        assert_eq!(sh.experts, 3); // the expert without an IQ1_S matrix is skipped
        let want = [[true, true, false], [false, false, true], [true, true, true]];
        for (s, want) in [&srcs[0], &srcs[1], &srcs[3]].into_iter().zip(want) {
            let got = sh.get(s.w[0], s.w[1], s.w[2]).expect("expert has a shadow");
            for i in 0..3 {
                assert_eq!(got[i].is_some(), want[i], "matrix {i}");
                if let Some(g) = got[i] {
                    assert_eq!(g.as_ptr() as usize % 64, 0);
                    assert_eq!(g, &shadow_of(s.w[i])[..], "matrix {i}");
                }
            }
        }
        assert!(sh.get(srcs[2].w[0], srcs[2].w[1], srcs[2].w[2]).is_none(), "no IQ1_S matrix: no entry");
        // another expert's bytes, a slice that starts elsewhere or is shorter, a mix of two experts
        let s = &srcs[0];
        assert!(sh.get(&s.w[0][1..], s.w[1], s.w[2]).is_none());
        assert!(sh.get(s.w[0], &s.w[1][..s.w[1].len() - 50], s.w[2]).is_none());
        assert!(sh.get(s.w[0], s.w[1], srcs[3].w[2]).is_none());
        assert!(sh.get(s.w[0], srcs[3].w[1], s.w[2]).is_none());
        let copy = s.w[0].to_vec(); // same bytes, other address: not the arena's
        assert!(sh.get(&copy, s.w[1], s.w[2]).is_none());
    }

    /// An expert whose slot was overwritten (`Arena::replace`) must not be found any more: the same addresses and lengths now
    /// hold other weights, so the shadow would be of the wrong expert. The other experts are not affected.
    #[test]
    fn forgotten_expert_is_not_found() {
        let mut rng = Rng(0x51ad_0117_f00d_0004);
        let srcs = experts(&mut rng);
        let sh: &'static Iq1sShadow = Box::leak(Box::new(Iq1sShadow::build(&srcs, usize::MAX).unwrap()));
        let find = |i: usize| sh.get(srcs[i].w[0], srcs[i].w[1], srcs[i].w[2]).is_some();
        assert!(find(0) && find(1) && find(3));
        sh.forget(srcs[0].w[0].as_ptr() as usize);
        assert!(!find(0), "the forgotten expert is still served");
        assert!(find(1) && find(3), "forgetting one expert dropped another");
        sh.forget(srcs[2].w[0].as_ptr() as usize); // an address with no entry: nothing happens
        sh.forget(7);
        assert!(find(1) && find(3));
    }

    /// A cap that fits the first experts only shadows those, in order; a cap that fits none gives no shadow.
    #[test]
    fn cap_takes_a_prefix() {
        let mut rng = Rng(0x51ad_0117_f00d_0002);
        let srcs = experts(&mut rng);
        let one: usize = (0..3).map(|i| srcs[0].shadow_bytes(i)).sum();
        assert_eq!(one, 2 * (4 * 2 * 74usize).next_multiple_of(64));
        let sh: &'static Iq1sShadow = Box::leak(Box::new(Iq1sShadow::build(&srcs, one + 10).unwrap()));
        assert_eq!((sh.experts, sh.bytes), (1, one));
        assert!(sh.get(srcs[0].w[0], srcs[0].w[1], srcs[0].w[2]).is_some());
        assert!(sh.get(srcs[3].w[0], srcs[3].w[1], srcs[3].w[2]).is_none());
        assert!(Iq1sShadow::build(&srcs, one - 1).is_none());
        assert!(Iq1sShadow::build(&srcs[2..3], usize::MAX).is_none(), "nothing to shadow");
    }

    // (`install` / `active` / `set_enabled` / the global `forget` are process-wide: `moe::tests::iq1s_shadow_is_bit_identical_to_the_raw_experts`
    // is the one test that installs, so that two tests cannot swap each other's shadow out)

    #[test]
    fn huge_pct_reads_smaps() {
        // a mapping of this process always has resident bytes: the stack of this test
        let x = 0u8;
        let p = huge_pct(&x as *const u8 as usize, 1);
        assert!(p.is_none_or(|p| (0.0..=100.0).contains(&p)), "{p:?}");
    }
}
