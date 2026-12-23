//! The indexer's selection on the GPU (kernels/topk.cuh): candidate blocks, masking and top-k, the same as
//! model.rs indexer(). Launches only, no syncs. Top-512 over n scores: 1 launch for n <= 16K, 2 up to 512K, 3 beyond;
//! top-2048 candidate blocks of 8: 1 launch for n <= 32K, 2 up to 128K, 3 up to 1M.
use crate::gpu::{Arg, Gpu, Kernel};
use anyhow::{Result, ensure};

/// Elements one block takes per level (TK_CHUNK).
pub const CHUNK: usize = 16384;

/// Score rows: row r is `scores + r * lds` floats (-inf allowed, no NaN); its length is `ns[r]` (device i32 per row)
/// or `n_max` when `ns` is 0. Grids are sized for `n_max`.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub scores: u64,
    pub lds: usize,
    pub rows: usize,
    pub ns: u64,
    pub n_max: usize,
}

pub struct TopK {
    level: Kernel,
    bmax: Kernel,
    /// `topk_level_batch` (kernels/wave18b_kernels.cuh): single-level topk / blocks of up to `BATCH_PACK` rows in one launch
    batch: Kernel,
}

/// Candidate blocks per row above which their keys are computed grid-wide first (topk_blockmax).
const BMAX_SPLIT: usize = 4096;

/// Rows one `topk_level_batch` launch holds (MAX_BATCH); mirrors `TK_BATCH_PACK` in wave18b_kernels.cuh.
pub const BATCH_PACK: usize = 32;

/// One row of a `topk_level_batch` launch: the per-stream arguments of a single-row `topk_level` call, 64 bytes. Mirrors
/// `TkDesc` in wave18b_kernels.cuh (the kernel adds no row offset: pointers are the row's own).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct BatchRow {
    pub scores: u64,
    /// per-row mask bytes (0 = none), row stride `ldm` (used by `in_mode` 0)
    pub mask: u64,
    /// top-k output positions (`out_mode` 1)
    pub pos: u64,
    /// candidate-block keep mask (`out_mode` 2)
    pub keep: u64,
    pub lds: i32,
    pub ldm: i32,
    pub ldin: i32,
    /// elements of the row (`n`): scores (`in_mode` 0) or the count `in_mode` 1 takes its blocks from
    pub n: i32,
    pub ldk: i32,
    pub pad0: i32,
    pub pad1: i32,
    pub pad2: i32,
}
const _: () = assert!(std::mem::size_of::<BatchRow>() == 64);

/// Whether `rows` can all run in one `topk_level_batch` launch of a single level: `in_mode` 0 (scores) or 1 (candidate
/// blocks), each row's element count (n, or ceil(n / bs) blocks) within one `CHUNK` block, and for blocks within the
/// grid-wide block-max threshold `BMAX_SPLIT`; 1..=BATCH_PACK rows, valid `kcap` and `bs`, and `ldk` at least the row's
/// block count in `blocks` mode. False -> the caller runs the per-row launches (`TopK::topk` / `TopK::blocks`).
pub fn batch_ok(rows: &[BatchRow], kcap: usize, bs: usize, in_mode: i32) -> bool {
    if rows.is_empty() || rows.len() > BATCH_PACK || !matches!(in_mode, 0 | 1) || kcap == 0 || kcap > CHUNK / 2 || bs == 0 {
        return false;
    }
    rows.iter().all(|r| {
        let n = r.n;
        if n <= 0 || n == i32::MAX {
            return false;
        }
        let n = n as usize;
        let nb = n.div_ceil(bs);
        if in_mode == 0 {
            n <= CHUNK && r.lds > 0
        } else {
            nb <= CHUNK && nb <= BMAX_SPLIT && r.lds > 0 && r.ldk >= nb as i32
        }
    })
}

/// Pairs per row of one ping-pong level buffer for selecting `kcap` of `m0` elements.
fn level_pairs(m0: usize, kcap: usize) -> usize {
    if m0 <= CHUNK { 0 } else { m0.div_ceil(CHUNK) * kcap }
}

impl TopK {
    pub fn new(g: &Gpu) -> Result<TopK> {
        Ok(TopK { level: g.kernel("topk_level")?, bmax: g.kernel("topk_blockmax")?, batch: g.kernel("topk_level_batch")? })
    }

    /// Wave 18B `topkb`: one `topk_level_batch` launch for `rows` single-level rows (`batch_ok` must hold; the caller
    /// checks it first). `in_mode` 0 with `out_mode` 1 writes each row's top-k positions at `BatchRow::pos` (stride
    /// `kcap`, padded with -1); `in_mode` 1 with `out_mode` 2 writes each row's keep bytes at `BatchRow::keep`.
    /// Bit-identical to one `topk_level` launch a row: the same `topk_body` per block.
    pub fn batch(&self, g: &Gpu, rows: &[BatchRow], kcap: usize, bs: usize, in_mode: i32) -> Result<()> {
        ensure!(batch_ok(rows, kcap, bs, in_mode), "topk_level_batch: rows outside the single-level pack");
        ensure!(rows.len() <= BATCH_PACK, "topk_level_batch: {} rows > {BATCH_PACK}", rows.len());
        let out_mode = if in_mode == 0 { 1 } else { 2 };
        let mut pack = [BatchRow::default(); BATCH_PACK];
        pack[..rows.len()].copy_from_slice(rows);
        let i = |v: usize| Arg::I(v as i32);
        g.launch(
            self.batch,
            (1, rows.len() as u32, 1),
            1024,
            0,
            &[Arg::Raw(pack.as_ptr() as usize), i(rows.len()), i(bs), i(kcap), Arg::I(in_mode), Arg::I(out_mode)],
        )
    }

    /// Scratch bytes for `topk` over `rows` rows of up to `n_max` scores.
    pub fn topk_scratch(n_max: usize, k: usize, rows: usize) -> usize {
        2 * rows * level_pairs(n_max, k) * 8
    }

    /// Scratch bytes for `blocks` over `rows` rows of up to `n_max` scores.
    pub fn blocks_scratch(n_max: usize, bs: usize, nblocks: usize, rows: usize) -> usize {
        let nb = n_max.div_ceil(bs);
        rows * (if nb > BMAX_SPLIT { nb } else { 0 } + 2 * level_pairs(nb, nblocks)) * 8
    }

    /// Top-k: per row, the min(k, n) highest scores (ties: lower position first) as positions ascending, i32 at
    /// `out + r * ldo * 4`, -1 for a selected position whose score is -inf; slots [min(k, n), k) get -1.
    /// `mask` (0 = none): byte per `bs` positions, row stride `ldm`; positions whose byte is 0 count as -inf.
    pub fn topk(&self, g: &Gpu, r: &Rows, k: usize, mask: u64, ldm: usize, bs: usize, out: u64, ldo: usize, scratch: u64) -> Result<()> {
        ensure!(ldo >= k, "out stride {ldo} < k {k}");
        self.run(g, r, 0, 0, r.n_max, k, bs, mask, ldm, 1, out, ldo, 0, 0, scratch)
    }

    /// Candidate blocks: block b = positions [b*bs, b*bs+bs); block score = max over it, the block holding n-1
    /// pinned to +inf; keeps the top min(nblocks, ceil(n/bs)) (ties: lower block first), dropping -inf blocks.
    /// Writes `keep[r * ldk + b]` = 1/0 for b < ceil(n/bs): the `mask` for `topk` on the later layers.
    pub fn blocks(&self, g: &Gpu, r: &Rows, bs: usize, nblocks: usize, keep: u64, ldk: usize, scratch: u64) -> Result<()> {
        let nb = r.n_max.div_ceil(bs);
        ensure!(ldk >= nb, "keep stride {ldk} < blocks");
        if nb <= BMAX_SPLIT {
            return self.run(g, r, 1, 0, nb, nblocks, bs, 0, 0, 2, 0, 0, keep, ldk, scratch);
        }
        let i = |v: usize| Arg::I(v as i32);
        g.launch(self.bmax, (nb.div_ceil(256) as u32, r.rows as u32, 1), 256, 0, &[Arg::P(r.scores), i(r.lds), Arg::P(r.ns), i(r.n_max), i(bs), Arg::P(scratch), i(nb)])?;
        self.run(g, r, 2, scratch, nb, nblocks, bs, 0, 0, 2, 0, 0, keep, ldk, scratch + (r.rows * nb * 8) as u64)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, g: &Gpu, r: &Rows, in_mode: i32, input: u64, m0: usize, kcap: usize, bs: usize, mask: u64, ldm: usize, out_mode: i32, pos: u64, ldp: usize, keep: u64, ldk: usize, scratch: u64) -> Result<()> {
        ensure!(kcap <= CHUNK / 2 && kcap > 0 && bs > 0 && r.n_max < i32::MAX as usize);
        let half = r.rows * level_pairs(m0, kcap) * 8;
        let (mut src, mut dst) = (input, scratch);
        let (mut mode, mut m) = (in_mode, m0);
        let i = |v: usize| Arg::I(v as i32);
        loop {
            let last = m <= CHUNK;
            let blocks = m.div_ceil(CHUNK);
            ensure!(last || scratch != 0, "topk: scratch needed for {m0} elements");
            g.launch(
                self.level,
                (blocks as u32, r.rows as u32, 1),
                1024,
                0,
                &[Arg::P(r.scores), i(r.lds), Arg::P(mask), i(ldm), Arg::P(src), i(m), Arg::P(r.ns), i(r.n_max), i(bs), i(kcap), Arg::I(mode), Arg::I(if last { out_mode } else { 0 }), Arg::P(dst), i(blocks * kcap), Arg::P(pos), i(ldp), Arg::P(keep), i(ldk)],
            )?;
            if last {
                return Ok(());
            }
            m = blocks * kcap;
            mode = 2;
            // ping-pong between the two level buffers
            (src, dst) = (dst, if dst == scratch { scratch + half as u64 } else { scratch });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(n: i32, ldk: i32) -> BatchRow {
        let nb = (n as usize).div_ceil(8) as i32;
        BatchRow { scores: 0x1000, mask: 0, pos: 0, keep: 0, lds: n, ldm: 0, ldin: nb, n, ldk: if ldk == 0 { nb } else { ldk }, ..Default::default() }
    }

    /// `batch_ok`: the single-level pack limits for topk (in_mode 0) and candidate blocks (in_mode 1).
    #[test]
    fn topk_batch_gate() {
        assert_eq!(std::mem::size_of::<BatchRow>(), 64);
        assert!(batch_ok(&[row(128, 0)], 512, 8, 0));
        assert!(batch_ok(&[row(16384, 0)], 512, 8, 0), "CHUNK elements fit one level");
        assert!(!batch_ok(&[row(16385, 0)], 512, 8, 0), "one past CHUNK needs a second level");
        assert!(batch_ok(&[row(32768, 0)], 2048, 8, 1), "4096 blocks at the grid-wide threshold");
        assert!(!batch_ok(&[row(32776, 0)], 2048, 8, 1), "4097 blocks take topk_blockmax");
        assert!(!batch_ok(&[row(128, 0)], 0, 8, 0));
        assert!(!batch_ok(&[row(128, 0)], CHUNK / 2 + 1, 8, 0));
        assert!(!batch_ok(&[row(128, 0)], 8, 0, 0));
        assert!(!batch_ok(&[row(128, 0)], 8, 8, 2));
        assert!(!batch_ok(&[row(128, 0)], 8, 8, -1));
        assert!(!batch_ok(&[], 8, 8, 0));
        assert!(!batch_ok(&[row(0, 0)], 8, 8, 0), "empty row");
        assert!(!batch_ok(&[row(128, 15)], 8, 8, 1), "ldk < block count");
        assert!(!batch_ok(&vec![row(64, 0); BATCH_PACK + 1], 8, 8, 0), "more than BATCH_PACK rows");
        assert!(batch_ok(&vec![row(64, 0); BATCH_PACK], 8, 8, 0));
        // mixed rows: one bad row refuses the pack
        assert!(!batch_ok(&[row(64, 0), row(20000, 0)], 8, 8, 0));
    }
}
