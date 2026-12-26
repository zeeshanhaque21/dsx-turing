//! dsx-core: what both runners share. DeepSeek-V4.1-Flash(-1017) config and weight handles, GGUF and safetensors
//! readers, block formats and numerics, the CPU reference forward (exact model.py semantics) and DSpark draft
//! reference, and the OpenAI / Anthropic compatible server that drives any `server::Engine`.

pub mod draft;
pub mod dspark;
pub mod fitq2;
#[allow(dead_code)]
pub mod fitq2_vectors;
pub mod formats;
pub mod gguf;
pub mod iqgrid;
pub mod looped;
pub mod model;
pub mod numerics;
mod page_cache;
pub mod safetensors;
pub mod server;
pub mod suffix;
pub mod t16;
pub mod verify_gov;
pub mod vision;
