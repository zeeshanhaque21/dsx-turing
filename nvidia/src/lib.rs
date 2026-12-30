//! dsx: DeepSeek-V4.1-Flash(-1017) on one desktop (2x RTX 3090 or one RTX 5090, 128 GB RAM): dense half on the GPU,
//! routed experts spread over VRAM, a RAM arena and the file. The shared parts (config, readers, formats, CPU
//! reference, server) are in `dsx-core` and re-exported here under their old paths.

pub use dsx_core::{dspark, fitq2, formats, gguf, iqgrid, looped, model, numerics, safetensors, t16};

#[cfg(feature = "cuda")]
pub mod attn;
#[cfg(feature = "cuda")]
pub mod fitq2_cuda;
#[cfg(feature = "cuda")]
pub mod fitq2_dspark;
#[cfg(feature = "cuda")]
pub mod fitq2_dfly2;
pub mod fitq2_gpu;
pub mod fitq2_engine;
pub mod cpu;
pub mod engram_gather;
#[cfg(feature = "cuda")]
pub mod experts;
#[cfg(feature = "cuda")]
pub mod gpu;
#[cfg(feature = "cuda")]
pub mod gpumodel;
#[cfg(feature = "cuda")]
pub mod handoff;
pub mod muse_chat;
#[cfg(feature = "cuda")]
pub mod muse_gpu;
/// Bounded host cache arena for parked conversation lineages (no CUDA dependency of its own).
pub mod hostcache;
/// Automatic expert tiering across media (learned use, persistent state, idle warming, SSD buffer for HDD models).
pub mod tier;
pub mod q6;
pub mod spec;
#[cfg(feature = "cuda")]
pub mod topk;

/// The server (from dsx-core) and the GPU engine behind it.
pub mod server {
    pub use dsx_core::server::*;
    pub mod prefix;
    /// pure cache policy: LRU/admission arithmetic, independent of the GPU
    pub mod session_policy;
    /// DRAM-budget continuous-batching admission & strict D/P non-overlap time-slicer
    pub mod batch_sched;
    /// host cache manager for several conversation lineages (needs the GPU state capture in `gpumodel`)
    #[cfg(feature = "cuda")]
    pub mod session_cache;
    #[cfg(feature = "cuda")]
    pub mod real;
}
