//! The CUDA boundary: one context + stream per device, device buffers, host-registered memory,
//! kernel launches, events and CUDA graphs. Driven from the thread that created it.
#![allow(clippy::missing_safety_doc)]

use anyhow::{Result, bail};
use cudarc::cublas::sys as cb;
use cudarc::driver::sys as cu;
use std::cell::{Cell, RefCell};
use std::ffi::{CStr, CString, c_void};

pub fn check(r: cu::CUresult, what: &str) -> Result<()> {
    if r == cu::CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let mut msg: *const std::ffi::c_char = std::ptr::null();
    unsafe { cu::cuGetErrorString(r, &mut msg) };
    let text = if msg.is_null() { format!("{r:?}") } else { unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned() };
    bail!("{what}: {text}")
}

const KERNEL_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsx.fatbin"));
/// the same kernels compiled with --fmad=false (separate multiply and add)
const KERNEL_IMAGE_NOFMA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsx_nofma.fatbin"));

/// GPU ordinals that load the kernels without fused multiply-add (a GPU that throttles FFMA, like a CMP 170HX, runs the
/// decode GEMVs faster without it). Off unless asked for: `DSX_NOFMA=1,2` by hand, `DSX_NOFMA=auto` for what
/// `pick_kernels` measured. Needs the second kernel image, built only with the `nofma` feature.
static NOFMA: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();

fn nofma_for(ordinal: i32) -> bool {
    let want = match std::env::var("DSX_NOFMA") {
        Ok(v) if v.trim() == "auto" => NOFMA.get().is_some_and(|l| l.contains(&ordinal)),
        Ok(v) => v.split(',').any(|s| s.trim().parse::<i32>().ok() == Some(ordinal)),
        Err(_) => false,
    };
    if want && KERNEL_IMAGE_NOFMA.is_empty() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| eprintln!("DSX_NOFMA: this build has no kernels without FMA (cargo feature `nofma`); using the FMA kernels"));
        return false;
    }
    want
}

/// DSX_SWAP_LOWPRI=0 (read once): every stream at the default priority and the original `repack_expert` kernel, as before Wave 10A (the A/B baseline of the expert
/// replacements' cost on the decode stream). Default: the decode stream above the side stream's, and the coalesced repack.
pub fn swap_lowpri() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_SWAP_LOWPRI").map_or(true, |v| v != "0"))
}

/// whether this build carries the kernels without FMA (cargo feature `nofma`)
pub fn has_nofma() -> bool {
    !KERNEL_IMAGE_NOFMA.is_empty()
}

/// Per GPU, time an attention-sized Q8 decode GEMV with both kernel images and keep the faster one (without FMA only when
/// it is at least 3 % faster). Only with `DSX_NOFMA=auto`; once per process, before the model's contexts load their kernels.
pub fn pick_kernels(ordinals: &[i32]) -> Result<()> {
    if NOFMA.get().is_some() || std::env::var("DSX_NOFMA").map_or(true, |v| v.trim() != "auto") || KERNEL_IMAGE_NOFMA.is_empty() {
        return Ok(());
    }
    let mut pick = vec![];
    for &o in ordinals {
        let (rows, cols) = (8192usize, 5120usize);
        // both images side by side, measured alternately after a warm-up: an idle GPU starts at a low clock and ramps
        // within ~100 ms (the first try timed both images at the same low clock and could not tell them apart)
        struct Bench {
            g: Gpu,
            k: Kernel,
            w: Buf,
            s: Buf,
            x: Buf,
            y: Buf,
        }
        let mk = |nofma: bool| -> Result<Bench> {
            let g = Gpu::new_with(o, nofma)?;
            let w = g.alloc(rows * cols)?;
            g.memset(w.ptr, rows * cols)?;
            let s = g.upload(&vec![0x1c00u16; rows * cols / 32])?;
            let x = g.alloc_zeroed(cols * 4)?;
            let y = g.alloc_zeroed(rows * 4)?;
            let k = g.kernel("gemv_q8r")?;
            Ok(Bench { g, k, w, s, x, y })
        };
        let run = |b: &Bench, m: usize| -> Result<f64> {
            b.g.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..m {
                b.g.launch(b.k, ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(b.w.ptr), Arg::P(b.x.ptr), Arg::P(b.y.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(1), Arg::I(cols as i32), Arg::I(rows as i32), Arg::P(b.s.ptr)])?;
            }
            b.g.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e6 / m as f64)
        };
        let bs = [mk(false)?, mk(true)?];
        let warm = std::time::Instant::now();
        while warm.elapsed().as_millis() < 300 {
            run(&bs[0], 20)?;
            run(&bs[1], 20)?;
        }
        let mut us = [f64::MAX; 2];
        for _ in 0..6 {
            for i in 0..2 {
                us[i] = us[i].min(run(&bs[i], 40)?);
            }
        }
        let faster = us[1] < 0.97 * us[0];
        eprintln!("GPU{o}: decode GEMV {:.1} us with FMA, {:.1} us without: kernels {}", us[0], us[1], if faster { "without FMA" } else { "as built" });
        if faster {
            pick.push(o);
        }
    }
    let _ = NOFMA.set(pick);
    Ok(())
}

/// Device memory, freed on drop.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
    ctx: cu::CUcontext,
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                cu::cuCtxSetCurrent(self.ctx);
                cu::cuMemFree_v2(self.ptr);
            }
        }
    }
}

/// The device's UUID as nvidia-smi prints it (`GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`): it names a GPU across
/// CUDA_VISIBLE_DEVICES orders and runs (tiering keeps measurements per GPU by it).
pub fn uuid(ordinal: i32) -> String {
    unsafe {
        let mut dev = 0;
        let mut u: cu::CUuuid = std::mem::zeroed();
        if cu::cuInit(0) != cu::CUresult::CUDA_SUCCESS
            || cu::cuDeviceGet(&mut dev, ordinal) != cu::CUresult::CUDA_SUCCESS
            || cu::cuDeviceGetUuid_v2(&mut u, dev) != cu::CUresult::CUDA_SUCCESS
        {
            return format!("GPU-ordinal-{ordinal}");
        }
        let b: Vec<u8> = u.bytes.iter().map(|&c| c as u8).collect();
        let h = |r: std::ops::Range<usize>| b[r].iter().map(|x| format!("{x:02x}")).collect::<String>();
        format!("GPU-{}-{}-{}-{}-{}", h(0..4), h(4..6), h(6..8), h(8..10), h(10..16))
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(cu::CUfunction);
unsafe impl Send for Kernel {}

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    P(u64),
    I(i32),
    F(f32),
    /// A struct argument passed by value: the host address of its bytes (as an integer, so `Arg` stays `Send`), exactly the size the kernel's parameter
    /// has. The driver copies them into the launch, so they may be dropped when `launch` returns (a stack array will do).
    Raw(usize),
}

pub struct Gpu {
    pub ordinal: i32,
    pub name: String,
    pub sms: usize,
    pub arch: u32,
    /// max opt-in dynamic shared memory per block reported by the device (64 KiB on Turing, 99 KiB on Ampere)
    pub smem_optin: usize,
    ctx: cu::CUcontext,
    pub stream: cu::CUstream,
    /// second stream for copies that overlap the main stream (prefill expert streaming)
    pub side: cu::CUstream,
    /// third stream for small decode work that runs beside the main stream (the hc mixes), joined by events
    pub par: cu::CUstream,
    /// lowest-priority stream for background work that must yield to the main stream (Wave 18E: the aux GPU's Engram
    /// GEMV, which runs in the gaps of the aux expert stream)
    pub eng: cu::CUstream,
    /// two lowest-priority streams for the Wave 19B exchange prefetch (copy-engine copies of a layer's mapped-host
    /// slots into device memory while the main stream works; lane 0 the deferred injection + aux slots, lane 1 the
    /// CPU's slots). Created on first use so the model's VRAM placement (decided at load, before any decode step) is
    /// the same with `DSX_WAVE19B` on or off and as before Wave 19B.
    pf: std::cell::Cell<Option<[cu::CUstream; 2]>>,
    /// the device's least-urgent stream priority (stream priority range read in `new`)
    least_prio: i32,
    module: cu::CUmodule,
    blas: Cell<cb::cublasHandle_t>,
    /// grow-only fp16 staging buffers for gemm_bf16 / gemm_bf16_sb on pre-SM80 GPUs (Turing has no bf16 tensor cores)
    bf16_x: RefCell<Option<Buf>>,
    bf16_w: RefCell<Option<Buf>>,
}

#[derive(Clone, Copy)]
pub struct Event(cu::CUevent);

unsafe impl Send for Gpu {}

impl Gpu {
    pub fn new(ordinal: i32) -> Result<Gpu> {
        Self::new_with(ordinal, nofma_for(ordinal))
    }

    /// `nofma`: load the kernels compiled without fused multiply-add
    pub fn new_with(ordinal: i32, nofma: bool) -> Result<Gpu> {
        let kimage: &[u8] = if nofma { KERNEL_IMAGE_NOFMA } else { KERNEL_IMAGE };
        if kimage.is_empty() {
            bail!("built without the `cuda` feature: no kernels");
        }
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut dev = 0;
            check(cu::cuDeviceGet(&mut dev, ordinal), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check(cu::cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            let mut name = [0 as std::ffi::c_char; 256];
            check(cu::cuDeviceGetName(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let attr = |a| -> Result<i32> {
                let mut v = 0;
                check(cu::cuDeviceGetAttribute(&mut v, a, dev), "cuDeviceGetAttribute")?;
                Ok(v)
            };
            use cu::CUdevice_attribute::*;
            let major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            let sms = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
            let smem_optin = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                .unwrap_or(48 * 1024) as usize;
            if std::env::var_os("DSX_DEBUG_GPU").is_some()
                && attr(CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1).unwrap_or(1) == 0
            {
                eprintln!("GPU{ordinal} ({name}): CAN_USE_STREAM_MEM_OPS_V1=0 (CUDA 13+ v2 stream mem ops still active)");
            }
            // Stream priorities (DSX_SWAP_LOWPRI, default on): the decode stream and the hc-mix stream at the device's highest priority, the side stream
            // (expert replacements and their repack, prefill's expert streaming) at its lowest, which is the priority every stream had before: 0 is the
            // LEAST urgent priority, so the side stream already sat at the bottom and only raising the others can make it yield. A block scheduler that has
            // blocks of both queued dispatches the high-priority stream's first (running blocks are never preempted), so a queued repack block no longer
            // goes ahead of a waiting decode block. The effect on the step time is to be measured on the rig (DSX_SWAP_LOWPRI=0 against 1).
            let (mut least, mut greatest) = (0, 0);
            if swap_lowpri() {
                check(cu::cuCtxGetStreamPriorityRange(&mut least, &mut greatest), "cuCtxGetStreamPriorityRange")?;
            }
            let make_stream = |priority: i32| -> Result<cu::CUstream> {
                let mut s = std::ptr::null_mut();
                check(cu::cuStreamCreateWithPriority(&mut s, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32, priority), "cuStreamCreateWithPriority")?;
                Ok(s)
            };
            let stream = make_stream(greatest)?;
            let side = make_stream(least)?;
            let par = make_stream(greatest)?;
            let eng = make_stream(least)?;
            let image = {
                let mut v = vec![0u64; kimage.len().div_ceil(8)];
                std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, kimage.len()).copy_from_slice(kimage);
                v
            };
            let mut module = std::ptr::null_mut();
            check(cu::cuModuleLoadData(&mut module, image.as_ptr() as *const c_void), "cuModuleLoadData")?;
            Ok(Gpu {
                ordinal,
                name,
                sms,
                arch: (major * 10 + minor) as u32,
                smem_optin,
                ctx,
                stream,
                side,
                par,
                eng,
                pf: std::cell::Cell::new(None),
                least_prio: least,
                module,
                blas: Cell::new(std::ptr::null_mut()),
                bf16_x: RefCell::new(None),
                bf16_w: RefCell::new(None),
            })
        }
    }

    /// visible CUDA devices
    pub fn count() -> Result<i32> {
        let mut n = 0;
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            check(cu::cuDeviceGetCount(&mut n), "cuDeviceGetCount")?;
        }
        Ok(n)
    }

    /// Pre-SM80: no cp.async, no bf16 mma, no m16n8k16/k32 int8 mma.
    pub fn is_pre_sm80(&self) -> bool {
        self.arch < 80
    }

    /// Turing (sm_75) and newer: ldmatrix, fp16 mma m16n8k8, int8 mma m8n8k16.
    pub fn has_turing_mma(&self) -> bool {
        self.arch >= 75
    }

    /// Ampere (sm_80) and newer: native bf16 tensor cores. Pre-SM80 routes bf16 GEMMs through fp16.
    pub fn has_bf16_tc(&self) -> bool {
        self.arch >= 80
    }

    fn bf16_scratch_ptrs(&self, nx: usize, nw: usize) -> Result<(u64, u64)> {
        let ensure_buf = |slot: &RefCell<Option<Buf>>, elems: usize| -> Result<u64> {
            let need = elems.max(1) * 2;
            let mut b = slot.borrow_mut();
            if b.as_ref().is_none_or(|buf| buf.bytes < need) {
                *b = Some(self.alloc(need)?);
            }
            Ok(b.as_ref().unwrap().ptr)
        };
        Ok((ensure_buf(&self.bf16_x, nx)?, ensure_buf(&self.bf16_w, nw)?))
    }

    /// host -> device bandwidth from pinned memory in GB/s (best of 3 copies of `stage`), which tells the link
    /// width apart (x16 vs x4)
    pub fn h2d_gbs(&self, stage: &HostBuf) -> Result<f64> {
        let d = self.alloc(stage.bytes)?;
        let mut best = 0f64;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            self.htod(d.ptr, stage.as_slice::<u8>())?;
            self.sync()?;
            best = best.max(stage.bytes as f64 / t.elapsed().as_secs_f64() / 1e9);
        }
        Ok(best)
    }

    pub fn bind(&self) {
        unsafe { cu::cuCtxSetCurrent(self.ctx) };
    }

    fn blas(&self) -> Result<cb::cublasHandle_t> {
        if self.blas.get().is_null() {
            self.bind();
            let mut h = std::ptr::null_mut();
            unsafe {
                let st = cb::cublasCreate_v2(&mut h);
                if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    bail!("cublasCreate: {st:?}");
                }
                cb::cublasSetStream_v2(h, self.stream.cast());
            }
            self.blas.set(h);
        }
        Ok(self.blas.get())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f16) . w[out][inp]^T (f16), f32 accumulation (tensor cores)
    pub fn gemm_f16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        self.gemm_f16_strided(x, w, y, rows, inp, out, inp, ldy)
    }

    /// Same as `gemm_f16` with explicit input row stride `ldx` (zero-copy grouped GEMMs!).
    pub fn gemm_f16_strided(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldx: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                ldx as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (i32) = x[rows][inp] (i8) . w[out][inp]^T (i8), i32 accumulation (Turing IMMA: 2x FP16 peak!)
    pub fn gemm_i8(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1i32, 0i32);
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const i32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_8I,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_8I,
                inp as i32,
                (&beta as *const i32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32I,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx(i8): {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (bf16) . w[out][inp]^T (bf16), f32 accumulation
    pub fn gemm_bf16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        if !self.has_bf16_tc() {
            // Turing has no bf16 tensor cores (cuBLAS falls back to SIMT). Convert bf16 -> f16 and run fp16 TC.
            let (nx, nw) = (rows * inp, out * inp);
            let (x16, w16) = self.bf16_scratch_ptrs(nx, nw)?;
            let k = self.kernel("bf16_to_f16")?;
            self.launch(k, ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(x16), Arg::I(nx as i32)])?;
            self.launch(k, ((nw as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(w), Arg::P(w16), Arg::I(nw as i32)])?;
            return self.gemm_f16(x16, w16, y, rows, inp, out, ldy);
        }
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// Batched bf16 GEMM, f32 out, `batch` problems at fixed strides (elements):
    /// y[rows][ldy] = x[rows][ldx] . op(w), with op(w) = w[out][ldw]^T (`w_t`) or w[inp][ldw] (not `w_t`)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_sb(&self, w_t: bool, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldx: usize, ldw: usize, ldy: usize,
                        sx: usize, sw: usize, sy: usize, batch: usize) -> Result<()> {
        if !self.has_bf16_tc() {
            let span_x = if batch == 0 { 0 } else { sx * (batch - 1) + rows.saturating_sub(1) * ldx + inp };
            let (w_rows, w_cols) = if w_t { (out, inp) } else { (inp, out) };
            let span_w = if batch == 0 { 0 } else { sw * (batch - 1) + w_rows.saturating_sub(1) * ldw + w_cols };
            let (x16, w16) = self.bf16_scratch_ptrs(span_x, span_w)?;
            let k = self.kernel("bf16_to_f16")?;
            if span_x > 0 {
                self.launch(k, ((span_x as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(x16), Arg::I(span_x as i32)])?;
            }
            if span_w > 0 {
                self.launch(k, ((span_w as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(w), Arg::P(w16), Arg::I(span_w as i32)])?;
            }
            let h = self.blas()?;
            self.bind();
            let (alpha, beta) = (1f32, 0f32);
            let st = unsafe {
                cb::cublasGemmStridedBatchedEx(
                    h,
                    if w_t { cb::cublasOperation_t::CUBLAS_OP_T } else { cb::cublasOperation_t::CUBLAS_OP_N },
                    cb::cublasOperation_t::CUBLAS_OP_N,
                    out as i32,
                    rows as i32,
                    inp as i32,
                    (&alpha as *const f32).cast(),
                    w16 as *const c_void,
                    cb::cudaDataType_t::CUDA_R_16F,
                    ldw as i32,
                    sw as i64,
                    x16 as *const c_void,
                    cb::cudaDataType_t::CUDA_R_16F,
                    ldx as i32,
                    sx as i64,
                    (&beta as *const f32).cast(),
                    y as *mut c_void,
                    cb::cudaDataType_t::CUDA_R_32F,
                    ldy as i32,
                    sy as i64,
                    batch as i32,
                    cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            };
            if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                bail!("cublasGemmStridedBatchedEx (f16): {st:?}");
            }
            return Ok(());
        }
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = op(W) (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmStridedBatchedEx(
                h,
                if w_t { cb::cublasOperation_t::CUBLAS_OP_T } else { cb::cublasOperation_t::CUBLAS_OP_N },
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldw as i32,
                sw as i64,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldx as i32,
                sx as i64,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                sy as i64,
                batch as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmStridedBatchedEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f32) . w[out][inp]^T (f32), exact f32 (no TF32)
    pub fn gemm_f32(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        let st = unsafe {
            cb::cublasSgemm_v2(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                &alpha,
                w as *const f32,
                inp as i32,
                x as *const f32,
                inp as i32,
                &beta,
                y as *mut f32,
                ldy as i32,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasSgemm: {st:?}");
        }
        Ok(())
    }

    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream), "cuMemcpyDtoDAsync") }
    }

    /// Record a device -> host copy on the stream (host destination may be CUDA-registered or pageable).
    pub fn dtoh_ptr(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, self.stream), "cuMemcpyDtoHAsync")?;
            Ok(())
        }
    }

    /// Record a host -> device copy on the stream (host source should be page-locked for real asynchrony).
    pub fn htod_ptr(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, self.stream), "cuMemcpyHtoDAsync")?;
            Ok(())
        }
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        // DSX_SWAP_LOWPRI=0 is the whole of the pre-Wave-10A expert replacement: the original one-thread-a-block repack kernel too
        let name = if name == "repack_expert" && !swap_lowpri() { "repack_expert_ref" } else { name };
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        unsafe { check(cu::cuModuleGetFunction(&mut f, self.module, c.as_ptr()), name)? };
        Ok(Kernel(f))
    }

    /// Load an additional fatbin image into this GPU's primary context (for
    /// auxiliary kernel sets such as the Muse-Glimmer text tower).
    pub fn load_module_image(&self, image: &[u8], what: &str) -> Result<cu::CUmodule> {
        if image.is_empty() {
            bail!("{what} is empty — build with real nvcc and --features cuda");
        }
        self.bind();
        let aligned = unsafe {
            let mut v = vec![0u64; image.len().div_ceil(8)];
            std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, image.len())
                .copy_from_slice(image);
            v
        };
        let mut module = std::ptr::null_mut();
        unsafe {
            check(cu::cuModuleLoadData(&mut module, aligned.as_ptr() as *const c_void), what)?;
        }
        Ok(module)
    }

    /// Resolve a kernel symbol inside an already loaded module image.
    pub fn function_in(&self, module: cu::CUmodule, name: &str) -> Result<Kernel> {
        self.bind();
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        unsafe { check(cu::cuModuleGetFunction(&mut f, module, c.as_ptr()), name)? };
        Ok(Kernel(f))
    }

    pub fn set_smem(&self, k: Kernel, bytes: usize) -> Result<()> {
        if bytes > self.smem_optin {
            bail!(
                "GPU{} ({}, sm_{}): requested {} B dynamic smem exceeds opt-in limit {} B",
                self.ordinal,
                self.name,
                self.arch,
                bytes,
                self.smem_optin
            );
        }
        unsafe {
            check(
                cu::cuFuncSetAttribute(
                    k.0,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                ),
                "cuFuncSetAttribute",
            )
        }
    }

    /// Request a preferred shared-memory vs L1 carveout percentage (e.g. 100 for 64 KiB smem on Turing).
    pub fn set_smem_carveout(&self, k: Kernel, pct: i32) -> Result<()> {
        unsafe {
            check(
                cu::cuFuncSetAttribute(
                    k.0,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    pct,
                ),
                "cuFuncSetAttribute(carveout)",
            )
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        self.bind();
        let mut p = 0;
        unsafe { check(cu::cuMemAlloc_v2(&mut p, bytes.max(1)), "cuMemAlloc")? };
        Ok(Buf { ptr: p, bytes, ctx: self.ctx })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<Buf> {
        let b = self.alloc(bytes)?;
        self.memset(b.ptr, bytes)?;
        Ok(b)
    }

    pub fn memset(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemsetD8Async(ptr, 0, bytes, self.stream), "cuMemsetD8Async") }
    }

    /// New buffer holding `data`, in stream order (a NULL-stream cuMemcpyHtoD from pageable memory can return before
    /// its DMA lands, and our non-blocking stream does not wait for it: kernels read stale tails).
    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buf> {
        let b = self.alloc(std::mem::size_of_val(data))?;
        self.htod_sync(b.ptr, data)?;
        Ok(b)
    }

    /// synchronous copy host -> device (any host memory)
    /// Copy in stream order (after everything already queued) and wait: `src` may be reused on return.
    /// (A plain cuMemcpyHtoD runs on the NULL stream, which does not order against our non-blocking stream.)
    pub fn htod_sync<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream), "cuMemcpyHtoDAsync")?;
            check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize")
        }
    }

    /// async copy on the stream; `src` must be page-locked (registered) for real asynchrony
    pub fn htod<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    pub fn dtoh<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), self.stream),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn download<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        self.sync()?;
        unsafe { check(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, src, n * std::mem::size_of::<T>()), "cuMemcpyDtoH")? };
        Ok(v)
    }

    pub fn sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize") }
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind();
        let (mut free, mut total) = (0, 0);
        unsafe { check(cu::cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo")? };
        Ok((free, total))
    }

    pub fn event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// an event with timing enabled (for `elapsed_ms`)
    pub fn timed_event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, 0), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// milliseconds between two completed timed events
    pub fn elapsed_ms(&self, a: Event, b: Event) -> Result<f32> {
        let mut ms = 0f32;
        unsafe { check(cu::cuEventElapsedTime_v2(&mut ms, a.0, b.0), "cuEventElapsedTime")? };
        Ok(ms)
    }

    /// record `e` on the main (side = false) or side stream
    pub fn record(&self, e: Event, side: bool) -> Result<()> {
        // the stream is this context's: another context current (a DSpark draft on an aux GPU) fails the record
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, if side { self.side } else { self.stream }), "cuEventRecord") }
    }

    /// make the main (side = false) or side stream wait for `e`
    pub fn wait(&self, e: Event, side: bool) -> Result<()> {
        unsafe { check(cu::cuStreamWaitEvent(if side { self.side } else { self.stream }, e.0, 0), "cuStreamWaitEvent") }
    }

    /// async host->device copy on the side stream (`src` should be page-locked to overlap)
    pub fn htod_side<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.side),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    /// Stream waits until the u32 at `addr` (device-visible, e.g. mapped host memory) is >= `value`.
    pub fn wait_value(&self, addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(self.stream, addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32),
                "cuStreamWaitValue32",
            )
        }
    }

    /// Stream writes `value` to the u32 at `addr` once prior work on the stream is done.
    pub fn write_value(&self, addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamWriteValue32_v2(self.stream, addr, value, 0), "cuStreamWriteValue32") }
    }

    /// `wait_value` on the lowest-priority eng stream (Wave 18E: the aux GPU's Engram GEMV).
    pub fn wait_value_eng(&self, addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(self.eng, addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32),
                "cuStreamWaitValue32(eng)",
            )
        }
    }

    /// the Wave 19B pf stream pair, created on first use (both at the least-urgent priority)
    fn pf_streams(&self) -> Result<[cu::CUstream; 2]> {
        if let Some(p) = self.pf.get() {
            return Ok(p);
        }
        self.bind();
        let mut p = [std::ptr::null_mut(); 2];
        for s in &mut p {
            unsafe { check(cu::cuStreamCreateWithPriority(s, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32, self.least_prio), "cuStreamCreateWithPriority(pf)")? };
        }
        self.pf.set(Some(p));
        Ok(p)
    }

    /// Wave 19B: stream `lane` of the pf pair waits until the u32 at `addr` is >= `value` (lowest-priority streams; the
    /// exchange prefetch's flag waits)
    pub fn wait_value_pf(&self, lane: usize, addr: u64, value: u32) -> Result<()> {
        let pf = self.pf_streams()?;
        self.bind();
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(pf[lane], addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32),
                "cuStreamWaitValue32(pf)",
            )
        }
    }

    /// Wave 19B: copy-engine host -> device copy of `bytes` from registered host memory on pf stream `lane`
    pub fn copy_htod_pf(&self, lane: usize, dst: u64, src_host: u64, bytes: usize) -> Result<()> {
        let pf = self.pf_streams()?;
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src_host as *const c_void, bytes, pf[lane]), "cuMemcpyHtoDAsync(pf)")?;
            Ok(())
        }
    }

    /// Wave 19B: pf stream `lane` waits for event `e`
    pub fn pf_wait(&self, lane: usize, e: Event) -> Result<()> {
        let pf = self.pf_streams()?;
        self.bind();
        unsafe { check(cu::cuStreamWaitEvent(pf[lane], e.0, 0), "cuStreamWaitEvent(pf)") }
    }

    /// Wave 19B: record event `e` on pf stream `lane`
    pub fn record_pf(&self, lane: usize, e: Event) -> Result<()> {
        let pf = self.pf_streams()?;
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, pf[lane]), "cuEventRecord(pf)") }
    }

    /// `write_value` on the eng stream.
    pub fn write_value_eng(&self, addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamWriteValue32_v2(self.eng, addr, value, 0), "cuStreamWriteValue32(eng)") }
    }

    /// `write_value` on the par stream (Wave 15A: the layer's `x` copy raises `XREADY` there).
    pub fn write_value_par(&self, addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamWriteValue32_v2(self.par, addr, value, 0), "cuStreamWriteValue32") }
    }

    pub fn launch(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.stream, k, grid, block, smem, args)
    }

    /// launch on the par stream (see `par`)
    pub fn launch_par(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.par, k, grid, block, smem, args)
    }

    /// fork: the par stream waits for everything enqueued on the main stream so far (`e` is recorded there)
    pub fn par_after_main(&self, e: Event) -> Result<()> {
        unsafe {
            check(cu::cuEventRecord(e.0, self.stream), "cuEventRecord")?;
            check(cu::cuStreamWaitEvent(self.par, e.0, 0), "cuStreamWaitEvent")
        }
    }

    /// join: record `e` on the par stream (the main stream waits for it with `wait(e, false)`)
    pub fn record_par(&self, e: Event) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, self.par), "cuEventRecord") }
    }

    /// async device->host copy of raw bytes on the par stream (Wave 15A: the batched layer's `x` to the exchange)
    pub fn dtoh_par_ptr(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, self.par), "cuMemcpyDtoHAsync") }
    }

    /// async host->device copy of raw bytes on the eng stream (`src` pinned; Wave 18E: GPU1's Engram rows)
    pub fn htod_eng_ptr(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, self.eng), "cuMemcpyHtoDAsync") }
    }

    /// async device->host copy of raw bytes on the eng stream (`dst` pinned; Wave 18E: GPU1's Engram result)
    pub fn dtoh_eng_ptr(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, self.eng), "cuMemcpyDtoHAsync") }
    }

    /// launch on the low-priority eng stream
    pub fn launch_eng(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.eng, k, grid, block, smem, args)
    }

    /// async device->host copy on the par stream (the prefill x download: par is idle during prefill)
    pub fn dtoh_par<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), self.par),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    /// launch on the side stream (background work that must not wait behind the main stream)
    pub fn launch_side(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.side, k, grid, block, smem, args)
    }

    /// true once all work recorded before `e` has finished (non-blocking)
    pub fn done(&self, e: Event) -> Result<bool> {
        self.bind();
        match unsafe { cu::cuEventQuery(e.0) } {
            cu::CUresult::CUDA_SUCCESS => Ok(true),
            cu::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            r => check(r, "cuEventQuery").map(|_| false),
        }
    }

    /// host waits for the work recorded before `e` (and nothing queued after it)
    pub fn event_sync(&self, e: Event) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventSynchronize(e.0), "cuEventSynchronize") }
    }

    pub fn side_sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.side), "cuStreamSynchronize") }
    }

    /// Capture the calls queued on `self.stream` inside `f` into a reusable `CudaGraph`.
    /// Note: `f` must enqueue only stream-capture-safe GPU work (no `sync`, no `dtoh`/`htod_sync`,
    /// no lazy handle creation). Warm up cuBLAS handles before calling.
    pub fn capture_graph<F: FnOnce() -> Result<()>>(&self, f: F) -> Result<CudaGraph> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamBeginCapture_v2(
                    self.stream,
                    cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                ),
                "cuStreamBeginCapture_v2",
            )?;
        }
        let body_res = f();
        let mut graph: cu::CUgraph = std::ptr::null_mut();
        let end_res = unsafe { cu::cuStreamEndCapture(self.stream, &mut graph) };
        body_res?;
        unsafe { check(end_res, "cuStreamEndCapture")? };
        let mut exec: cu::CUgraphExec = std::ptr::null_mut();
        unsafe {
            let r = cu::cuGraphInstantiateWithFlags(&mut exec, graph, 0);
            let _ = cu::cuGraphDestroy(graph);
            check(r, "cuGraphInstantiateWithFlags")?;
        }
        Ok(CudaGraph(exec))
    }

    /// Replay a previously captured `CudaGraph` on `self.stream` (single driver call!).
    pub fn launch_graph(&self, g: &CudaGraph) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuGraphLaunch(g.0, self.stream), "cuGraphLaunch") }
    }

    fn launch_on(&self, stream: cu::CUstream, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let mut vals = [0u64; 32];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 32];
        for (i, a) in args.iter().enumerate() {
            vals[i] = match *a {
                Arg::P(p) => p,
                Arg::I(v) => v as u32 as u64,
                Arg::F(v) => v.to_bits() as u64,
                Arg::Raw(_) => 0,
            };
        }
        for i in 0..args.len() {
            ptrs[i] = match args[i] {
                Arg::Raw(addr) => addr as *mut c_void,
                _ => (&mut vals[i] as *mut u64).cast(),
            };
        }
        self.bind();
        unsafe {
            check(
                cu::cuLaunchKernel(k.0, grid.0, grid.1, grid.2, block, 1, 1, smem, stream, ptrs.as_mut_ptr(), std::ptr::null_mut()),
                "cuLaunchKernel",
            )
        }
    }
}

/// Reusable instantiated CUDA Graph (`CUgraphExec`).
pub struct CudaGraph(cu::CUgraphExec);

unsafe impl Send for CudaGraph {}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { let _ = cu::cuGraphExecDestroy(self.0); }
        }
    }
}

/// Host memory registered with CUDA (page-locked, DMA-able). Allocated 2 MB-aligned with transparent huge pages:
/// on .102 the IOMMU halves DMA bandwidth from 4 KB-page memory (13 vs 24.7 GB/s measured).
pub struct HostBuf {
    ptr: *mut u8,
    pub bytes: usize,
    /// registered ranges (offset, len): one, or 2 GiB pieces for hugepage buffers over 4 GiB
    regs: Vec<(usize, usize)>,
}

unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    /// buffers over 4 GiB are registered in pieces of this size (from the start); a copy must not cross a piece
    /// boundary (cuMemcpyHtoDAsync: invalid argument), so callers lay their contents out within pieces
    pub const PIECE: usize = 2 << 30;

    pub fn new(bytes: usize) -> Result<HostBuf> {
        let align = 2 << 20;
        let size = bytes.div_ceil(align) * align;
        unsafe {
            let layout = std::alloc::Layout::from_size_align(size, align)?;
            let ptr = std::alloc::alloc(layout);
            if ptr.is_null() {
                bail!("host alloc of {size} bytes failed");
            }
            // hugepages, then zero on all cores: zeroing first (alloc_zeroed: posix_memalign + a one-thread memset,
            // 26 s for the 107.6 GB arena) faulted every page in as 4 KiB before the madvise, and 4 KiB pinned pages
            // copy to an RTX 3090 at 13.5 GB/s against 24.6 from hugepages (bench/pcie.cu)
            // DSX_ARENA_HUGEPAGE=0 asks for 4 KiB pages instead (A/B runs), the default is 2 MiB ones
            let advice = if std::env::var("DSX_ARENA_HUGEPAGE").is_ok_and(|v| v == "0") { MADV_NOHUGEPAGE } else { MADV_HUGEPAGE };
            let advised = libc_madvise(ptr, size, advice);
            fault_in_paced(ptr, size, align);
            if size >= 1 << 30 {
                report_backing(ptr as usize, size, advice, advised);
            }
            // PORTABLE | DEVICEMAP: usable from every context, and addressable by kernels (zero-copy)
            // one cuMemHostRegister of ~100 GB of hugepages raised memory pressure past systemd-oomd's limit within
            // half a minute (a 4 KiB-page buffer of the same size registers in ~8 s without it), so big buffers are
            // registered in 2 GiB pieces, waiting between pieces while pressure is high; the pieces are contiguous and
            // only host pointers into them are used (dev_ptr is for small buffers)
            let piece = if size > 4 << 30 { HostBuf::PIECE } else { size };
            let mut regs = vec![];
            let mut off = 0;
            let mut waited = 0f64;
            while off < size {
                let n = piece.min(size - off);
                check(cu::cuMemHostRegister_v2(ptr.add(off) as *mut c_void, n, 1 | 2), "cuMemHostRegister")?;
                regs.push((off, n));
                off += n;
                while off < size && waited < 120.0 && mem_pressure() > 20.0 {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    waited += 0.5;
                }
            }
            if regs.len() > 1 && std::env::var_os("DSX_TIME_PIN").is_some() {
                eprintln!("host buffer: registered in {} pieces, {waited:.1} s waiting on memory pressure", regs.len());
            }
            Ok(HostBuf { ptr, bytes: size, regs })
        }
    }
    pub fn host_ptr(&self) -> *mut u8 {
        self.ptr
    }
    /// The device address of this memory in `gpu`'s context (zero-copy access from kernels).
    pub fn dev_ptr(&self, gpu: &Gpu) -> Result<u64> {
        gpu.bind();
        let mut d = 0;
        unsafe { check(cu::cuMemHostGetDevicePointer_v2(&mut d, self.ptr as *mut c_void, 0), "cuMemHostGetDevicePointer")? };
        Ok(d)
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.bytes / std::mem::size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / std::mem::size_of::<T>()) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe {
            for &(off, _) in &self.regs {
                cu::cuMemHostUnregister(self.ptr.add(off) as *mut c_void);
            }
            std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.bytes, 2 << 20).unwrap());
        }
    }
}

unsafe extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

/// /proc/pressure/memory's "some avg10" (percent of the last 10 s with a task stalled on memory)
fn mem_pressure() -> f64 {
    std::fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|s| s.lines().next().and_then(|l| l.split_whitespace().find_map(|w| w.strip_prefix("avg10=")).and_then(|v| v.parse().ok())))
        .unwrap_or(0.0)
}

/// Zero (fault in) `size` bytes at `ptr` on all cores, 1 GiB at a time. Hugepage faults may compact memory, and 16
/// threads stalling in compaction drove memory pressure past systemd-oomd's limit (50% for 20 s) and got the process
/// killed; so between chunks this waits while /proc/pressure/memory's "some avg10" is above 20%, and after 60 s of
/// waiting in total it gives up on hugepages (MADV_NOHUGEPAGE) for the rest.
unsafe fn fault_in_paced(ptr: *mut u8, size: usize, align: usize) {
    use rayon::prelude::*;
    let pressure = mem_pressure;
    let (base, chunk) = (ptr as usize, 1usize << 30);
    let (mut waited, mut huge) = (0f64, true);
    let mut off = 0;
    while off < size {
        let n = chunk.min(size - off);
        (0..n / align).into_par_iter().for_each(|i| unsafe { std::ptr::write_bytes((base + off + i * align) as *mut u8, 0, align) });
        off += n;
        while huge && off < size && pressure() > 20.0 {
            if waited >= 60.0 {
                unsafe { madvise((base + off) as *mut c_void, size - off, MADV_NOHUGEPAGE) };
                eprintln!("host buffer: memory pressure stayed high, 4 KiB pages for the last {:.1} GB", (size - off) as f64 / 1e9);
                huge = false;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            waited += 0.5;
        }
    }
    if size > 1 << 30 && waited > 0.0 {
        eprintln!("host buffer: {:.1} GB faulted in, {waited:.1} s waiting on memory pressure", size as f64 / 1e9);
    }
}

/// madvise(2) advice values (Linux)
const MADV_HUGEPAGE: i32 = 14;
const MADV_NOHUGEPAGE: i32 = 15;

/// madvise(2) on Linux, where the transparent-huge-page advice exists; true when the kernel took it
unsafe fn libc_madvise(p: *mut u8, len: usize, advice: i32) -> bool {
    #[cfg(target_os = "linux")]
    {
        unsafe { madvise(p as *mut c_void, len, advice) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (p, len, advice);
        false
    }
}

/// The bracketed value of a transparent_hugepage knob ("always [madvise] never" -> "madvise")
fn thp_knob(name: &str) -> String {
    std::fs::read_to_string(format!("/sys/kernel/mm/transparent_hugepage/{name}"))
        .ok()
        .and_then(|s| s.split_once('[').and_then(|(_, r)| r.split_once(']')).map(|(v, _)| v.to_string()))
        .unwrap_or_else(|| "?".into())
}

/// (Rss, AnonHugePages) in bytes of this process's mappings that overlap [addr, addr + len)
fn smaps_huge(addr: usize, len: usize) -> Option<(usize, usize)> {
    Some(sum_smaps(&std::fs::read_to_string("/proc/self/smaps").ok()?, addr, len))
}

/// `smaps_huge` over the text of /proc/self/smaps: Rss and AnonHugePages summed over the mappings overlapping the range
fn sum_smaps(smaps: &str, addr: usize, len: usize) -> (usize, usize) {
    let (mut inside, mut rss, mut huge) = (false, 0usize, 0usize);
    for line in smaps.lines() {
        // a mapping starts with "lo-hi perms ..."; its fields follow as "Key:   N kB"
        let head = line.split_whitespace().next().unwrap_or("");
        if let Some((lo, hi)) = head.split_once('-').and_then(|(a, b)| Some((usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?))) {
            inside = lo < addr + len && hi > addr;
        } else if inside {
            let kb = |key: &str| line.strip_prefix(key).and_then(|v| v.trim().strip_suffix("kB")).and_then(|v| v.trim().parse::<usize>().ok());
            rss += kb("Rss:").unwrap_or(0) << 10;
            huge += kb("AnonHugePages:").unwrap_or(0) << 10;
        }
    }
    (rss, huge)
}

/// One line on how a big host buffer (the expert arena) is backed once faulted in, so a run's page size is on record next
/// to its speed: its experts are read by the CPU through the TLB, which holds 6 MB of 4 KiB pages or 3 GB of 2 MiB ones
/// on a Broadwell (1536 STLB entries).
fn report_backing(addr: usize, len: usize, advice: i32, advised: bool) {
    let asked = match (advice, advised) {
        (MADV_HUGEPAGE, true) => "hugepage advice applied",
        (MADV_NOHUGEPAGE, true) => "DSX_ARENA_HUGEPAGE=0: 4 KiB pages asked for",
        _ => "no madvise (not Linux, or the kernel refused it)",
    };
    let backing = match smaps_huge(addr, len) {
        Some((rss, huge)) if rss > 0 => format!("{:.1} of {:.1} GB resident in 2 MiB pages ({:.0}%)", huge as f64 / 1e9, rss as f64 / 1e9, 100.0 * huge as f64 / rss as f64),
        _ => "page backing unknown".into(),
    };
    eprintln!("host buffer: {:.1} GB, {asked}, {backing}, THP enabled={} defrag={}", len as f64 / 1e9, thp_knob("enabled"), thp_knob("defrag"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smaps_sums_the_mappings_that_overlap_the_buffer() {
        // a 4 MiB arena at 0x7f0000200000 split by an advice change into a hugepage head and a 4 KiB tail, between two
        // unrelated mappings (one ends exactly where the arena starts, one starts exactly where it ends)
        let smaps = "\
7effffe00000-7f0000200000 rw-p 00000000 00:00 0
Size:               4096 kB
Rss:                4096 kB
AnonHugePages:      4096 kB
7f0000200000-7f0000400000 rw-p 00000000 00:00 0
Size:               2048 kB
Rss:                2048 kB
AnonHugePages:      2048 kB
VmFlags: rd wr mr mw me ac hg
7f0000400000-7f0000600000 rw-p 00000000 00:00 0
Size:               2048 kB
Rss:                1024 kB
AnonHugePages:         0 kB
VmFlags: rd wr mr mw me ac nh
7f0000600000-7f0000800000 r--p 00000000 08:01 42 /model.gguf
Size:               2048 kB
Rss:                2048 kB
AnonHugePages:         0 kB
";
        assert_eq!(sum_smaps(smaps, 0x7f0000200000, 4 << 20), (3 << 20, 2 << 20));
        // a range inside no mapping sums to nothing
        assert_eq!(sum_smaps(smaps, 0x100000, 4096), (0, 0));
    }
}
