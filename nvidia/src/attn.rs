//! Prefill attention on tensor cores: launch helper for `sparse_attn_tc` / `sparse_attn_tc_fast` (dsx.cu).
//! `sparse_attn` stays for decode (T = 1) and as the reference. T = 4096 on the 5090: 22.2 -> 4.2 ms (fast: 2.6 ms).
//! SM70 (arch < 80, Volta) has no mma/ldmatrix/cp.async and the tc kernels are traps there: `launch` routes to the
//! CUDA-core `sparse_attn` instead — same contract and arguments, grid (T, H/8), no dynamic smem.
use crate::gpu::{Arg, Gpu, Kernel};
use anyhow::{Result, ensure};

/// rows per smem tile (TC_NT in dsx.cu for sm_80+, and NT75 for Turing sm_75)
const NT: usize = 32;
const NT75: usize = 16;
/// opt-in dynamic smem limit per block on sm_86 and sm_120
pub const MAX_SMEM: usize = 99 * 1024;

/// dynamic smem for sm_80+ (`rows` = W + K candidate rows per token)
pub fn smem_bytes(rows: usize) -> usize {
    2 * NT * 512 * 2 + 4 * 32 * (NT + 4) * 4 + 2 * 32 * (NT + 8) * 2 + 64 * 4 + 8 * 4 + rows * 4
}

/// dynamic smem for Turing sm_75 (single fp16 row tile + register prefetch, NT75 = 16)
pub fn smem_bytes_75(rows: usize, split: bool) -> usize {
    let nq = if split { 2 } else { 1 };
    NT75 * 512 * 2 + 4 * 32 * (NT75 + 4) * 4 + nq * 32 * (NT75 + 8) * 2 + 64 * 4 + 8 * 4 + rows * 4
}

pub struct SparseAttnTc {
    k: Kernel,
    kf: Kernel,
    /// true when using Turing's fp16 m16n8k8 kernels (sparse_attn_tc75*)
    turing: bool,
    /// arch < 75 (or DSX_ATTN_SERIAL=1): CUDA-core `sparse_attn` replaces tensor-core kernels
    serial: Option<Kernel>,
    /// use *_fast: single fp16/bf16 Q and P (2x fewer mma)
    pub fast: bool,
}

impl SparseAttnTc {
    /// looks the kernels up and raises their dynamic smem limit (once per Gpu)
    pub fn new(g: &Gpu) -> Result<Self> {
        let force_serial = std::env::var("DSX_ATTN_SERIAL").is_ok_and(|v| v == "1");
        if force_serial || !g.has_turing_mma() {
            let (k, kf) = (g.kernel("sparse_attn_tc")?, g.kernel("sparse_attn_tc_fast")?);
            return Ok(SparseAttnTc {
                k,
                kf,
                turing: false,
                serial: Some(g.kernel("sparse_attn")?),
                fast: false,
            });
        }
        if g.arch < 80 {
            let (k, kf) = (g.kernel("sparse_attn_tc75")?, g.kernel("sparse_attn_tc75_fast")?);
            let _ = g.set_smem_carveout(k, 100);
            let _ = g.set_smem_carveout(kf, 100);
            g.set_smem(k, g.smem_optin)?;
            g.set_smem(kf, g.smem_optin)?;
            return Ok(SparseAttnTc {
                k,
                kf,
                turing: true,
                serial: None,
                fast: false,
            });
        }
        let (k, kf) = (g.kernel("sparse_attn_tc")?, g.kernel("sparse_attn_tc_fast")?);
        let lim = MAX_SMEM.min(g.smem_optin);
        g.set_smem(k, lim)?;
        g.set_smem(kf, lim)?;
        Ok(SparseAttnTc {
            k,
            kf,
            turing: false,
            serial: None,
            fast: false,
        })
    }

    /// o[T][H][512] = sparse MQA attention of q[T][H][512] (f32) over win[win_idx[t][..W]] ++ comp[comp_idx[t][..K]]
    /// (bf16 rows, -1 = skip; comp may be 0 when K = 0), sinks[H]; same arguments as `sparse_attn`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(
        &self,
        g: &Gpu,
        q: u64,
        win: u64,
        win_idx: u64,
        w: usize,
        comp: u64,
        comp_idx: u64,
        k: usize,
        sinks: u64,
        o: u64,
        t: usize,
        nh: usize,
        hd: usize,
    ) -> Result<()> {
        ensure!(
            hd == 512 && nh % 32 == 0,
            "sparse_attn_tc: hd must be 512 and heads a multiple of 32"
        );
        let args = [
            Arg::P(q),
            Arg::P(win),
            Arg::P(win_idx),
            Arg::I(w as i32),
            Arg::P(comp),
            Arg::P(comp_idx),
            Arg::I(k as i32),
            Arg::P(sinks),
            Arg::P(o),
            Arg::I(nh as i32),
            Arg::I(hd as i32),
            Arg::F(1.0 / (hd as f32).sqrt()),
        ];
        if let Some(serial) = self.serial {
            // SM70: one warp per head over the gathered rows (nh % 32 == 0 implies nh % 8 == 0)
            return g.launch(serial, (t as u32, (nh / 8) as u32, 1), 256, 0, &args);
        }
        let smem = if self.turing { smem_bytes_75(w + k, !self.fast) } else { smem_bytes(w + k) };
        let limit = if self.turing { g.smem_optin } else { MAX_SMEM.min(g.smem_optin) };
        ensure!(
            smem <= limit,
            "sparse_attn_tc: {} rows per token ({} B) exceed smem limit ({} B)",
            w + k,
            smem,
            limit
        );
        g.launch(
            if self.fast { self.kf } else { self.k },
            (t as u32, (nh / 32) as u32, 1),
            256,
            smem as u32,
            &args,
        )
    }
}
