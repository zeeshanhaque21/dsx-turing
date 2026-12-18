//! What the device really holds: the CUDA allocator's rounding, one KV slot's bytes on the main GPU, and the free VRAM the
//! batched engines keep after they have placed their experts. Pure arithmetic and env parsing (no CUDA calls), so the
//! tests below run anywhere.
//!
//! The headroom, in short. `--main-gb` / `--aux-gb` (negative: free memory minus that many GB) is what stays free after
//! the experts took the rest, so it has to cover everything allocated after the placement and not reserved by it: CUDA's
//! lazily loaded kernel images, the swap and staging buffers, whatever `cuMemAlloc` rounds up. Two traps made it look
//! like 1.2 to 1.5 GB were spare on a 2 x 2080 Ti box (Wave 4 stage 2, 32 slots, ctx 16384, defaults -1.5 / -1.0):
//!  - `nvidia-smi` counts 22528 MiB per card, `cuMemGetInfo` 23.1 GB (22031 MiB): the driver keeps about 497 MiB that no
//!    allocation can ever take, so "22528 minus used" overstates the free memory by that much on every GPU (peaks of 21298
//!    and 20968 MiB used were 733 and 1063 MiB free, not 1230 and 1560);
//!  - `KvSlot::estimate_bytes` was 24.5% low (1913.7 against 2382.4 MB for 32 slots), so the main GPU's real headroom was
//!    the default minus 469 MB, which the experts had been sized to leave. With the estimate exact that part of the
//!    headroom is reserved explicitly, and the constant only has to cover the rest.

use anyhow::{Context, Result, bail};

/// What `cuMemAlloc` takes from the device for one buffer of `n` bytes. Measured on the 2080 Ti (CUDA 13.5, 100 buffers per size
/// through cuMemGetInfo): up to 512 KiB they share pages (about n each), (512 KiB, 1 MiB] costs 1 MiB (a 0.8 MiB buffer measured
/// exactly 1 MiB, a 0.6 MiB one 0.68), above 1 MiB it is a whole number of 2 MiB pages (1 MiB + 1 B costs 2 MiB, 2 MiB + 1 B costs 4,
/// 3 MiB + 5 B costs 4, 20 MiB + 123 B costs 22). The mirror is ~25 buffers per layer, so the rounding is ~0.26 GB on the
/// AtomicChat IQ2_XS model: it has to be in the reserve.
pub(super) fn dev_alloc(n: usize) -> usize {
    if n > (1 << 20) {
        n.next_multiple_of(2 << 20)
    } else if n > (512 << 10) {
        1 << 20
    } else {
        n
    }
}

/// The numbers a KV slot is allocated from (`KvSlot::new`: keep the two in step), so its device bytes need no model.
pub(super) struct SlotShape<'a> {
    pub window: usize,
    pub head_dim: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub cand_block: usize,
    /// per layer, the compression ratio (0 counts as 1, as in `KvSlot::new`)
    pub ratios: &'a [usize],
    /// layers that own a compressed KV cache and an indexer cache
    pub sources: &'a [usize],
}

impl SlotShape<'_> {
    /// Device bytes of one slot at `max_ctx`: every buffer `KvSlot::new` allocates, each through `dev_alloc`. Summing the packed
    /// sizes was 24.5% short at 32 slots (the compressed caches of the ratio-4 layers are just over a page multiple).
    pub(super) fn device_bytes(&self, max_ctx: usize) -> usize {
        let mut bytes = 0usize;
        for (li, &r) in self.ratios.iter().enumerate() {
            let ratio = r.max(1);
            bytes += dev_alloc(self.window * self.head_dim * 2);
            if self.sources.contains(&li) {
                let rows = max_ctx / ratio + 1;
                bytes += dev_alloc(rows * self.head_dim * 2) + dev_alloc(rows * self.idx_dim * 2);
                if ratio > 1 {
                    bytes += 2 * dev_alloc(ratio * self.head_dim * 4);
                }
            }
        }
        bytes + dev_alloc(self.idx_topk * 4) + dev_alloc(max_ctx / self.cand_block + 1)
    }
}

/// `DSX_VRAM_HEADROOM_MB`: MiB of VRAM the batched engines (`bench-batch`, `dsx-server`) keep free, as `<main>` (both) or
/// `<main>,<aux>`. It replaces `--main-gb` / `--aux-gb`, so a run can be tuned or rolled back (`1431,954` is the old
/// -1.5 / -1.0 GB) without a flag. Unset or empty: the flags stand. A malformed value is an error, not a silent default.
pub const HEADROOM_ENV: &str = "DSX_VRAM_HEADROOM_MB";

/// `Placement`'s `gpu0_gb` / `aux_gb` for the batched engines: the flags, or `DSX_VRAM_HEADROOM_MB` as negative GB.
pub fn batch_headroom(main_gb: f64, aux_gb: f64) -> Result<(f64, f64)> {
    match std::env::var(HEADROOM_ENV) {
        Ok(v) if !v.trim().is_empty() => {
            let (main, aux) = headroom_from_mb(&v)?;
            eprintln!("{HEADROOM_ENV}={v}: {:.0} MiB kept free on the main GPU, {:.0} MiB on each aux GPU (instead of --main-gb {main_gb} / --aux-gb {aux_gb})", -main * 1e9 / (1u64 << 20) as f64, -aux * 1e9 / (1u64 << 20) as f64);
            Ok((main, aux))
        }
        _ => Ok((main_gb, aux_gb)),
    }
}

/// How far the KV pool's device bytes may stray from `KvSlot::estimate_bytes` before the engines warn (fraction): the pooled
/// small buffers make runs differ by about 0.7% (2376.1 and 2382.4 MB for the same 32 slots), so 1% would fire on noise.
pub const KV_GAP_WARN: f64 = 0.02;

fn headroom_from_mb(v: &str) -> Result<(f64, f64)> {
    let mib = |s: &str| -> Result<f64> {
        let x: f64 = s.trim().parse().with_context(|| format!("{HEADROOM_ENV}={v:?}: {s:?} is not a number of MiB"))?;
        if !(x >= 0.0 && x.is_finite()) {
            bail!("{HEADROOM_ENV}={v:?}: {x} MiB is not a headroom (0 or more)");
        }
        Ok(-x * (1u64 << 20) as f64 / 1e9)
    };
    let mut parts = v.split(',');
    let main = mib(parts.next().unwrap_or(""))?;
    let aux = match parts.next() {
        Some(a) => mib(a)?,
        None => main,
    };
    if parts.next().is_some() {
        bail!("{HEADROOM_ENV}={v:?}: expected <main> or <main>,<aux> in MiB");
    }
    Ok((main, aux))
}

/// Free VRAM below which a GPU is reported as short once the engine is set up (MiB): the lazily loaded kernels, swap stages
/// and CUDA's own bookkeeping come out of it, and a launch that finds none left fails mid-run, not at start.
pub const LOW_FREE_MIB: usize = 256;

/// One log line for a GPU after the engine is set up: its free and total VRAM as CUDA counts them, and a warning below
/// `LOW_FREE_MIB`. `free` / `total` are `cuMemGetInfo`'s, which is less than `nvidia-smi`'s total by the driver's reservation.
pub fn free_line(ordinal: i32, free: usize, total: usize) -> (String, bool) {
    let mib = |b: usize| b as f64 / (1u64 << 20) as f64;
    let low = free < LOW_FREE_MIB << 20;
    let line = format!(
        "GPU{ordinal}: {:.0} MiB free of {:.0} MiB (CUDA's view; nvidia-smi's total is larger by the driver's reservation){}",
        mib(free),
        mib(total),
        if low { format!(", BELOW {LOW_FREE_MIB} MiB: raise --main-gb / --aux-gb or {HEADROOM_ENV}") } else { String::new() }
    );
    (line, low)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_alloc_rounds_big_buffers_to_2mib_pages() {
        assert_eq!(dev_alloc(4), 4);
        assert_eq!(dev_alloc(512 << 10), 512 << 10);
        assert_eq!(dev_alloc(700 << 10), 1 << 20);
        assert_eq!(dev_alloc(1 << 20), 1 << 20);
        assert_eq!(dev_alloc((1 << 20) + 1), 2 << 20);
        assert_eq!(dev_alloc(2 << 20), 2 << 20);
        assert_eq!(dev_alloc((2 << 20) + 1), 4 << 20);
        assert_eq!(dev_alloc((3 << 20) + 5), 4 << 20);
        assert_eq!(dev_alloc((20 << 20) + 123), 22 << 20);
    }

    /// V4 Flash's shape (43 layers, 128-token window, 512-wide heads, 128-wide indexer, ratios 0 0 then 4 and 128 alternating,
    /// 4 on the last): the exact source set of the Maya models is in their GGUF, which is not on this machine, so the 2382 MB
    /// hardware figure is pinned by the run's own `kv_pool_on_device_mb` log line, not here.
    fn shape<'a>(ratios: &'a [usize], sources: &'a [usize]) -> SlotShape<'a> {
        SlotShape { window: 128, head_dim: 512, idx_dim: 128, idx_topk: 512, cand_block: 64, ratios, sources }
    }

    fn v4_ratios() -> Vec<usize> {
        let mut r = vec![0, 0];
        for _ in 0..20 {
            r.extend([4, 128]);
        }
        r.push(4);
        r
    }

    /// The estimate is the sum of `dev_alloc` over the buffers `KvSlot::new` makes, which for one ratio-4 source at ctx 16384 is
    /// worked out here by hand: window 128 KiB, compressed cache 4097 rows x 1 KiB = 4.0009 MiB -> 6 MiB, indexer cache 4097 x
    /// 256 B = 1.0005 MiB -> 2 MiB, two 8 KiB ratio-4 states, plus the slot's 2 KiB top-k indices and 257-byte keep mask.
    #[test]
    fn one_source_slot_matches_the_hand_count() {
        let s = shape(&[4], &[0]);
        let want = 128 * 1024 + (6 << 20) + (2 << 20) + 2 * 8192 + 2048 + 257;
        assert_eq!(s.device_bytes(16384), want);
    }

    /// Packed bytes were 24.5% low on the hardware at 32 slots; per-buffer rounding must put the estimate above the packed sum
    /// and within the allocator's own slack of an upper bound (every buffer over 1 MiB one page too big).
    #[test]
    fn rounding_lifts_the_estimate_over_the_packed_sum() {
        let r = v4_ratios();
        let sources: Vec<usize> = (2..r.len()).step_by(3).collect();
        let s = shape(&r, &sources);
        let ctx = 16384;
        let mut packed = 0usize;
        let mut pages = 0usize; // buffers over 1 MiB: each costs less than 2 MiB more than its packed size
        for (li, &ratio) in r.iter().enumerate() {
            packed += 128 * 512 * 2;
            if sources.contains(&li) {
                let ratio = ratio.max(1);
                let rows = ctx / ratio + 1;
                for n in [rows * 512 * 2, rows * 128 * 2] {
                    packed += n;
                    pages += (n > 1 << 20) as usize;
                }
                if ratio > 1 {
                    packed += 2 * ratio * 512 * 4;
                }
            }
        }
        packed += 512 * 4 + ctx / 64 + 1;
        let est = s.device_bytes(ctx);
        assert!(est > packed, "{est} <= {packed}");
        assert!(est < packed + pages * (2 << 20) + (4 << 20), "{est} vs packed {packed} + {pages} pages");
        // 32 slots at this shape: the reserve is 32 x est, not 32 x packed (the gap is the 469 MB the run found)
        assert!(32 * (est - packed) > 100 << 20);
    }

    #[test]
    fn headroom_env_parses_one_or_two_values() {
        let gb = |mib: f64| -mib * 1048576.0 / 1e9;
        assert_eq!(headroom_from_mb("512").unwrap(), (gb(512.0), gb(512.0)));
        assert_eq!(headroom_from_mb("1536, 954").unwrap(), (gb(1536.0), gb(954.0)));
        assert_eq!(headroom_from_mb("0").unwrap(), (0.0, 0.0));
        for bad in ["", "x", "-5", "1,2,3", "1,", "nan", "inf"] {
            assert!(headroom_from_mb(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn free_line_flags_the_low_case() {
        let (ok, low) = free_line(0, 512 << 20, 22031 << 20);
        assert!(!low && !ok.contains("BELOW"), "{ok}");
        let (short, low) = free_line(1, 100 << 20, 22031 << 20);
        assert!(low && short.contains("GPU1") && short.contains("BELOW 256 MiB"), "{short}");
    }
}
