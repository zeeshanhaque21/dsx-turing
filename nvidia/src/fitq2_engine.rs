//! CPU-resident end-to-end execution of `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`
//! (FITQ 2.0.1, 2.60 bpw), driven by `dsx gen-fitq2` / `dsx bench-fitq2`.
//!
//! Design (v1, measurements in `FITQ2_E2E_RESULTS.md`):
//!
//! * Dense weights (attention, shared experts, indexer, compressor,
//!   norms, head) are decoded once at load into f32 with the rotation
//!   unapplied in f64 (`unrotate` semantics, `fitq-v2/FORMAT.md` §7 /
//!   `reader2`), so the forward is plain f32 matvecs in the same basis
//!   `dsx_core::model::Model::ref_step` runs in. The GGUF engine cannot
//!   take this checkpoint (no GGUF; `rot_in`/`rot_out` differ).
//! * Routed experts (30,720 tensors, ~154 GB packed) stay in packed
//!   `streams` form in host RAM and run through the Phase-5 `kernel6`
//!   AVX2 kernels (`cpu::fitq2_k6`, all 10 expert codes). Activations are
//!   rotated block-128 (`rot_in=128` for every expert) so the kernels
//!   compute the rotated-basis dot directly. `down` `K=2304` is not a
//!   multiple of 512, so the GPU kernels in `kernels/fitq2.cu` cannot
//!   serve it; the CPU path is exact for every K.
//! * Engram `packedrow fq6` tables (~138.8 GiB, `R ~ 384M`) are NEVER
//!   loaded: row streams are `pread` from shards 52–53 on demand and
//!   decoded with `fitq2::decode_packed_row_f32`.
//!
//! The forward mirrors `Model::ref_step` (HC stream `st.h` of `hc*dim`,
//! pre-mix chaining, fake-FP8/FP4 caches, RoPE on the last `rope_dim`,
//! compressor flush, indexer top-k with candidate blocks, noaux_tc
//! router, grouped `wo_a`, SwiGLU with the limit on the gate only,
//! Engram `wkv` + `q*k` gating). Deltas vs the reference: routed-expert
//! `down` runs in the rotated basis instead of unrotating the weights
//! (Hadamard orthonormality, f32), and dense matvecs run through rayon
//! over rows (arithmetic identical).

use anyhow::{Context, Result, bail};
use dsx_core::fitq2::{self, CodeDesc, FitqManifest, TensorRecord};
use dsx_core::model::{Config, hc_mixes_pub, hc_post_pub, hc_pre_pub};
use dsx_core::numerics::{self, Rope, fake_fp4, fake_fp8, rmsnorm_inplace, round_bf16, round_bf16_slice, sigmoid, silu, softplus};
use dsx_core::safetensors::SafeTensors;
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::cpu::fitq2_k5;
use crate::cpu::fitq2_k6;

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------

pub(crate) fn cfg_usize(c: &Value, key: &str) -> usize {
    c[key].as_u64().unwrap_or_else(|| panic!("config: missing {key}")) as usize
}

pub(crate) fn cfg_f32(c: &Value, key: &str) -> f32 {
    c[key].as_f64().unwrap_or_else(|| panic!("config: missing {key}")) as f32
}

pub(crate) fn cfg_vec(c: &Value, key: &str) -> Vec<usize> {
    c[key].as_array().unwrap_or_else(|| panic!("config: missing {key}"))
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

// ---------------------------------------------------------------------------
// dequantization helpers
// ---------------------------------------------------------------------------

pub(crate) fn sign_vec_pub(words: &[u32], n: usize) -> Vec<f32> {
    sign_vec(words, n)
}

/// `bit i = 1 -> multiply by -1`, LSB-first u32 words.
fn sign_vec(words: &[u32], n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| if (words[i / 32] >> (i % 32)) & 1 == 1 { -1.0 } else { 1.0 })
        .collect()
}

/// `W = diag(s_out) had_out(N) W~ had_in(K) diag(s_in)` in f64, rounded
/// once to f32 (FORMAT.md §7.2). `had` includes the `1/sqrt(b)` factor.
pub(crate) fn unrotate_f64(wt: &[f32], n: usize, k: usize, rot_in: usize, rot_out: usize, s_in: Option<&[f32]>, s_out: Option<&[f32]>) -> Vec<f32> {
    let mut x: Vec<f64> = wt.par_iter().map(|v| *v as f64).collect();
    if rot_in > 1 {
        let sin = s_in.expect("sign_in required when rot_in > 1");
        let inv = 1.0 / (rot_in as f64).sqrt();
        x.par_chunks_mut(k).for_each(|row| {
            for base in (0..k).step_by(rot_in) {
                let mut h = 1usize;
                while h < rot_in {
                    for off in (0..rot_in).step_by(2 * h) {
                        for i in 0..h {
                            let a = row[base + off + i];
                            let c = row[base + off + h + i];
                            row[base + off + i] = a + c;
                            row[base + off + h + i] = a - c;
                        }
                    }
                    h *= 2;
                }
                for i in 0..rot_in {
                    row[base + i] *= inv * sin[base + i] as f64;
                }
            }
        });
    }
    if rot_out > 1 {
        let sout = s_out.expect("out_signs required when rot_out > 1");
        let inv = 1.0 / (rot_out as f64).sqrt();
        let mut xt = vec![0.0f64; n * k];
        xt.par_chunks_mut(n).enumerate().for_each(|(j, col)| {
            for r in 0..n {
                col[r] = x[r * k + j];
            }
            for base in (0..n).step_by(rot_out) {
                let mut h = 1usize;
                while h < rot_out {
                    for off in (0..rot_out).step_by(2 * h) {
                        for i in 0..h {
                            let a = col[base + off + i];
                            let c = col[base + off + h + i];
                            col[base + off + i] = a + c;
                            col[base + off + h + i] = a - c;
                        }
                    }
                    h *= 2;
                }
                for i in 0..rot_out {
                    col[base + i] *= inv * sout[base + i] as f64;
                }
            }
        });
        x.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
            for j in 0..k {
                row[j] = xt[j * n + r];
            }
        });
    }
    x.par_iter().map(|v| *v as f32).collect()
}

pub(crate) fn part_bytes<'a>(st: &'a SafeTensors, man: &FitqManifest, name: &str, part: &str) -> Result<&'a [u8]> {
    let t = man.resolve_part(st, name, part).with_context(|| format!("resolve {name} part {part}"))?;
    Ok(st.bytes(t))
}

/// Decode an `exact` tensor (F16/BF16/F32) to f32.
pub(crate) fn decode_exact(st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<Vec<f32>> {
    let rec = man.tensors.get(name).with_context(|| format!("record {name} missing"))?;
    let bytes = part_bytes(st, man, name, "data")?;
    let n: usize = rec.shape.iter().product();
    let out: Vec<f32> = match rec.dtype.as_deref() {
        Some("F32") => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        Some("BF16") => bytes.chunks_exact(2).map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32()).collect(),
        Some("F16") => bytes.chunks_exact(2).map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32()).collect(),
        other => bail!("unsupported exact dtype {other:?} for {name}"),
    };
    anyhow::ensure!(out.len() == n, "{name}: decoded {} != {n}", out.len());
    Ok(out)
}

/// Dequantize a `packed` / `plain8` tensor with the rotation unapplied.
pub(crate) fn dequant_dense(st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<Vec<f32>> {
    let rec = man.tensors.get(name).with_context(|| format!("record {name} missing"))?;
    let (n, k) = (rec.shape[0], rec.shape[1]);
    let s_row_b = part_bytes(st, man, name, "s_row")?;
    let s_row: Vec<f32> = s_row_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    anyhow::ensure!(s_row.len() == n, "{name}: s_row len {} != N {n}", s_row.len());
    let mut wt = vec![0.0f32; n * k];
    match rec.kind.as_str() {
        "packed" => {
            let desc = rec.descriptor().with_context(|| format!("{name}: unsupported code"))?;
            let unit = rec.unit.with_context(|| format!("{name}: missing unit"))?;
            let streams = part_bytes(st, man, name, "streams")?;
            let n_nt = n / 16;
            let n_kt = k / 16;
            anyhow::ensure!(streams.len() == n_kt * n_nt * desc.w * 4, "{name}: streams byte count");
            // Parallelize over row-tile strips (disjoint rows in wt)
            wt.par_chunks_mut(16 * k).enumerate().for_each(|(nt, strip)| {
                let mut tile = vec![0u32; desc.w];
                for kt in 0..n_kt {
                    let base = (kt * n_nt + nt) * desc.w * 4;
                    for (wi, c) in streams[base..base + desc.w * 4].chunks_exact(4).enumerate() {
                        tile[wi] = u32::from_le_bytes(c.try_into().unwrap());
                    }
                    let q = fitq2::decode_tile_q(desc, &tile);
                    for r in 0..16 {
                        let sr = s_row[nt * 16 + r] * unit;
                        let dst = &mut strip[r * k + kt * 16..r * k + kt * 16 + 16];
                        for j in 0..16 {
                            dst[j] = (q[r * 16 + j] as f32 - desc.centre) * sr;
                        }
                    }
                }
            });
        }
        "plain8" => {
            let q = part_bytes(st, man, name, "u8")?;
            anyhow::ensure!(q.len() == n * k, "{name}: u8 byte count");
            wt.par_chunks_mut(k).enumerate().for_each(|(r, dst)| {
                let sr = s_row[r];
                let src = &q[r * k..(r + 1) * k];
                for j in 0..k {
                    dst[j] = (src[j] as f32 - 128.0) * sr;
                }
            });
        }
        other => bail!("{name}: dequant_dense called on kind {other}"),
    }
    let s_in = if rec.rot_in.unwrap_or(1) > 1 {
        let sign_name = rec.sign_in.as_ref().and_then(|s| s.as_deref()).with_context(|| format!("{name}: sign_in missing"))?;
        Some(load_signs(st, man, sign_name)?)
    } else {
        None
    };
    let s_out = if rec.rot_out.unwrap_or(1) > 1 {
        let bits = part_bytes(st, man, name, "out_signs")?;
        let words: Vec<u32> = bits.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        Some(sign_vec(&words, n))
    } else {
        None
    };
    Ok(unrotate_f64(&wt, n, k, rec.rot_in.unwrap_or(1), rec.rot_out.unwrap_or(1), s_in.as_deref(), s_out.as_deref()))
}

/// Load a `signs` record (LSB-first bit words) as ±1 f32 signs.
pub(crate) fn load_signs(st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<Vec<f32>> {
    let rec = man.tensors.get(name).with_context(|| format!("signs record {name} missing"))?;
    let bits = part_bytes(st, man, name, "bits")?;
    let words: Vec<u32> = bits.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(sign_vec(&words, rec.shape[0]))
}

/// `int8row` embedding: `w = fp32(scale) * fp32(u - 128)` as f32 `[vocab][dim]`.
pub(crate) fn dequant_int8row(st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<Vec<f32>> {
    let rec = man.tensors.get(name).with_context(|| format!("record {name} missing"))?;
    let (r, d) = (rec.shape[0], rec.shape[1]);
    let q = part_bytes(st, man, name, "u8")?;
    let scales = part_bytes(st, man, name, "scale")?;
    anyhow::ensure!(q.len() == r * d && scales.len() == r * 2, "{name}: int8row byte counts");
    let mut out = Vec::with_capacity(r * d);
    for row in 0..r {
        let s = f16::from_le_bytes(scales[row * 2..row * 2 + 2].try_into().unwrap()).to_f32();
        out.extend(q[row * d..(row + 1) * d].iter().map(|&b| (b as f32 - 128.0) * s));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// expert storage (packed, host RAM)
// ---------------------------------------------------------------------------

pub struct ExpertMat {
    pub desc: CodeDesc,
    pub tiles: Vec<u8>, // repacked (big-endian words), kernel6 layout
    pub s_row: Vec<f32>,
    pub out_signs: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
}

pub struct Expert {
    pub gate: ExpertMat, // [inter][dim]
    pub up: ExpertMat,   // [inter][dim] (same code as gate in this checkpoint)
    pub down: ExpertMat, // [dim][inter]
    pub gate_up_sign_in: Vec<f32>, // shared [dim] for the layer
    pub down_sign_in: Vec<f32>,    // per expert [inter]
}

fn load_expert_mat(st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<ExpertMat> {
    let rec = man.tensors.get(name).with_context(|| format!("expert record {name} missing"))?;
    let desc = rec.descriptor().with_context(|| format!("{name}: unsupported expert code"))?;
    let streams = part_bytes(st, man, name, "streams")?;
    let words: Vec<u32> = streams.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let s_row_b = part_bytes(st, man, name, "s_row")?;
    let s_row: Vec<f32> = s_row_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let out_signs = if rec.rot_out.unwrap_or(1) > 1 {
        let bits = part_bytes(st, man, name, "out_signs")?;
        let words_s: Vec<u32> = bits.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        Some(sign_vec(&words_s, rec.shape[0]))
    } else {
        None
    };
    let ntiles = (rec.shape[1] / 16) * (rec.shape[0] / 16);
    Ok(ExpertMat {
        desc,
        tiles: fitq2_k6::repack_tiles_k6(desc, &words, ntiles)?,
        s_row,
        out_signs,
        n: rec.shape[0],
        k: rec.shape[1],
    })
}

// ---------------------------------------------------------------------------
// Engram (SSD-backed packedrow)
// ---------------------------------------------------------------------------

pub struct EngramTable {
    pub file: File,
    pub streams_offset: usize,
    pub scales_offset: usize,
    pub desc: CodeDesc,
    pub n_rows: usize,
    pub d: usize,
    pub row_words: usize,
    cache: Arc<Mutex<HashMap<u64, Vec<f32>>>>,
}

impl EngramTable {
    pub fn open(dir: &Path, man: &FitqManifest, name: &str) -> Result<Self> {
        let rec = man.tensors.get(name).with_context(|| format!("engram record {name} missing"))?;
        let desc = rec.descriptor().with_context(|| format!("{name}: unsupported packedrow code"))?;
        let shard = &man.shards[rec.shard];
        let streams_name = rec.parts.get("streams").with_context(|| format!("{name}: no streams part"))?;
        let scales_name = rec.parts.get("scale").with_context(|| format!("{name}: no scale part"))?;
        let path = dir.join(&shard.file);
        let file = File::open(&path).with_context(|| format!("open engram shard {}", path.display()))?;
        #[cfg(unix)]
        unsafe {
            use std::os::unix::io::AsRawFd;
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }
        let mut file = file;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).context("engram shard: header length")?;
        let hlen = u64::from_le_bytes(len_buf) as usize;
        let mut header = vec![0u8; hlen];
        file.read_exact(&mut header).context("engram shard: header")?;
        let hdr: Value = serde_json::from_slice(&header).context("engram shard: header JSON")?;
        let off = |n: &str| -> Result<usize> {
            hdr.get(n)
                .and_then(|v| v.get("data_offsets"))
                .and_then(|v| v[0].as_u64())
                .map(|v| v as usize + shard.data_offset)
                .with_context(|| format!("engram part {n} not in shard header"))
        };
        let d = rec.shape[1];
        Ok(EngramTable {
            file,
            streams_offset: off(streams_name)?,
            scales_offset: off(scales_name)?,
            desc,
            n_rows: rec.shape[0],
            d,
            row_words: fitq2::packedrow_row_words(desc, d),
            cache: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Decode row `row` (`[d]` f32) on demand. `row` must be `< n_rows`.
    pub fn row(&self, row: u64) -> Result<Vec<f32>> {
        if let Some(v) = self.cache.lock().unwrap().get(&row) {
            return Ok(v.clone());
        }
        use std::os::unix::io::AsRawFd;
        // Raw `pread(2)` via libc: FileExt::pread is not available on this
        // toolchain's std for File (only for the trait's own impls).
        let fd = self.file.as_raw_fd();
        let mut words_raw = vec![0u8; self.row_words * 4];
        let mut done = 0;
        while done < words_raw.len() {
            let n = unsafe {
                libc::pread(fd, words_raw[done..].as_mut_ptr() as *mut libc::c_void, words_raw.len() - done, (self.streams_offset + row as usize * self.row_words * 4 + done) as libc::off_t)
            };
            anyhow::ensure!(n > 0, "engram pread streams: short read at row {row} (n={n})");
            done += n as usize;
        }
        let words: Vec<u32> = words_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut scale_raw = [0u8; 2];
        let mut done = 0;
        while done < 2 {
            let n = unsafe {
                libc::pread(fd, scale_raw[done..].as_mut_ptr() as *mut libc::c_void, 2 - done, (self.scales_offset + row as usize * 2 + done) as libc::off_t)
            };
            anyhow::ensure!(n > 0, "engram pread scale: short read at row {row} (n={n})");
            done += n as usize;
        }
        let scale = f16::from_le_bytes(scale_raw).to_f32();
        let v = fitq2::decode_packed_row_f32(self.desc, &words, self.d, scale);
        let mut c = self.cache.lock().unwrap();
        if c.len() > 131072 {
            c.clear();
        }
        c.insert(row, v.clone());
        Ok(v)
    }
}

// ---------------------------------------------------------------------------
// Engram hash constants (deterministic from config + tokenizer.json)
// ---------------------------------------------------------------------------

fn is_prime_64(mut n: u64) -> bool {
    if n < 2 { return false; }
    if n % 2 == 0 { return n == 2; }
    let mut p = 3u64;
    while p * p <= n {
        if n % p == 0 { return false; }
        p += 2;
    }
    true
}

fn next_prime(mut cand: u64, seen: &mut HashSet<u64>) -> u64 {
    cand += 1;
    while !is_prime_64(cand) || seen.contains(&cand) {
        cand += 1;
    }
    seen.insert(cand);
    cand
}

/// Multipliers generated once with the checkpoint's own numpy PCG64
/// (`engram_ngram_multipliers(10007 * lid, 4, 99092)`); hardcoded because
/// numpy is unavailable on the host and the values are pinned by config.
const ENGRAM_MULTIPLIERS: [[u64; 4]; 2] = [
    [76632096046245, 4839876093313, 35959672319349, 73987337458391],
    [67716810739261, 51510806800915, 30921347202721, 82619226485591],
];

/// `(token_map, primes, multipliers, pad_id)` — mirrors
/// `_EngramHasher.__init__` / `_EngramLayout.from_tc` in
/// `fitq-v2/fitq/convert/families/deepseek_v41.py`.
pub(crate) fn build_engram_layout(tc: &Value, tokenizer_path: &Path) -> Result<(Vec<u32>, Vec<Vec<Vec<u64>>>, Vec<Vec<u64>>, u32)> {
    let layer_ids = cfg_vec(tc, "engram_layer_ids");
    let max_ngram = cfg_usize(tc, "engram_max_ngram_size");
    let n_heads = cfg_usize(tc, "engram_n_heads");
    let vocab_base = cfg_usize(tc, "engram_vocab_size") as u64;
    let mut seen = HashSet::new();
    let mut primes: Vec<Vec<Vec<u64>>> = Vec::new();
    for _ in &layer_ids {
        let mut per_layer = Vec::new();
        for _ in 1..max_ngram {
            let mut heads = Vec::new();
            for _ in 0..n_heads {
                heads.push(next_prime(vocab_base - 1, &mut seen));
            }
            per_layer.push(heads);
        }
        primes.push(per_layer);
    }
    anyhow::ensure!(
        layer_ids.iter().enumerate().all(|(li, &lid)| ENGRAM_MULTIPLIERS.get(li).is_some_and(|_| lid == [1, 14][li])),
        "engram layers {layer_ids:?} not in hardcoded multipliers"
    );
    let multipliers: Vec<Vec<u64>> = ENGRAM_MULTIPLIERS.iter().map(|m| m.to_vec()).collect();
    let _ = &layer_ids;
    // Compressed token map: decode every token id with the `tokenizers`
    // crate, normalize exactly as the reference sequence
    // (NFKC, NFD, StripAccents, Lowercase, collapse ws, strip, sentinel
    // handling for a lone space), assign ids in first-seen order.
    let tok = tokenizers::Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow::anyhow!("tokenizer.json at {}: {e}", tokenizer_path.display()))?;
    let v = tok.get_vocab_size(true);
    let mut key_to_new: HashMap<String, u32> = HashMap::new();
    let mut token_map = vec![0u32; v];
    for tid in 0..v {
        let tid32 = tid as u32;
        let txt = tok.decode(&[tid32], false).unwrap_or_default();
        let key = if txt.contains('\u{FFFD}') {
            tok.id_to_token(tid32).unwrap_or_else(|| txt.clone())
        } else {
            let norm = engram_key(&txt);
            if norm.is_empty() { txt } else { norm }
        };
        let next = key_to_new.len() as u32;
        let nid = *key_to_new.entry(key).or_insert(next);
        token_map[tid as usize] = nid;
    }
    let expected = cfg_usize(tc, "engram_compressed_vocab_size");
    anyhow::ensure!(
        key_to_new.len() == expected,
        "engram compressed vocab: got {} normalized keys, expected {expected}",
        key_to_new.len()
    );
    let pad_id = token_map[cfg_usize(tc, "engram_pad_token_id")];
    Ok((token_map, primes, multipliers, pad_id))
}

/// Reference normalizer sequence for one decoded token string.
fn engram_key(tok: &str) -> String {
    use tokenizers::Normalizer;
    use tokenizers::normalizers::{Lowercase, NFKC, NFD, Strip, StripAccents};
    use tokenizers::normalizers::replace::{Replace, ReplacePattern};
    use tokenizers::tokenizer::NormalizedString;
    const SENTINEL: &str = "\u{E000}";
    let mut ns = NormalizedString::from(tok);
    let _ = NFKC.normalize(&mut ns);
    let _ = NFD.normalize(&mut ns);
    let _ = StripAccents.normalize(&mut ns);
    let _ = Lowercase.normalize(&mut ns);
    if let Ok(r) = Replace::new(ReplacePattern::Regex("[ \t\r\n]+".to_string()), " ".to_string()) {
        let _ = r.normalize(&mut ns);
    }
    if ns.get() == " " {
        if let Ok(r) = Replace::new(ReplacePattern::Regex("^ $".to_string()), SENTINEL.to_string()) {
            let _ = r.normalize(&mut ns);
        }
    }
    let _ = Strip::new(true, true).normalize(&mut ns);
    if ns.get() == SENTINEL {
        if let Ok(r) = Replace::new(ReplacePattern::String(SENTINEL.to_string()), " ".to_string()) {
            let _ = r.normalize(&mut ns);
        }
    }
    ns.get().to_string()
}

// ---------------------------------------------------------------------------
// Layer weights
// ---------------------------------------------------------------------------

pub struct LayerW {
    pub ratio: usize,
    pub attn_norm: Vec<f32>,
    pub wq_a: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub wq_b: Vec<f32>,
    pub wkv: Vec<f32>,
    pub kv_norm: Vec<f32>,
    pub wo_a: Vec<f32>, // [n_heads*head_dim][o_lora] — applied per group
    pub wo_b: Vec<f32>,
    pub attn_sink: Vec<f32>, // [n_heads]
    pub gate_w: Vec<f32>,    // [n_experts][dim] (exact BF16)
    pub gate_bias: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub sh_w1: Vec<f32>, // gate [inter][dim]
    pub sh_w3: Vec<f32>, // up   [inter][dim]
    pub sh_w2: Vec<f32>, // down [dim][inter]
    pub hc_attn_fn: Vec<f32>,
    pub hc_attn_scale: Vec<f32>,
    pub hc_attn_base: Vec<f32>,
    pub hc_ffn_fn: Vec<f32>,
    pub hc_ffn_scale: Vec<f32>,
    pub hc_ffn_base: Vec<f32>,
    pub comp_wkv: Option<Vec<f32>>,
    pub comp_wgate: Option<Vec<f32>>,
    pub comp_norm: Option<Vec<f32>>,
    pub idx_wq_b: Option<Vec<f32>>,
    pub idx_wk: Option<Vec<f32>>,
    pub idx_weights_proj: Option<Vec<f32>>,
    pub idx_k_norm: Option<Vec<f32>>,
    pub experts: Vec<Expert>,
    pub engram_wkv: Option<Vec<f32>>, // [2*hc*dim][24*dim]
    pub engram_qk: Option<Vec<f32>>,  // [hc][dim] = q_weight * k_weight
}

fn load_layer(st: &SafeTensors, man: &FitqManifest, l: usize, cfg: &Config) -> Result<LayerW> {
    let p = format!("layers.{l}");
    let mut w = LayerW {
        ratio: cfg.compress_ratios[l],
        attn_norm: decode_exact(st, man, &format!("{p}.attn_norm.weight"))?,
        wq_a: dequant_dense(st, man, &format!("{p}.attn.wq_a.weight"))?,
        q_norm: decode_exact(st, man, &format!("{p}.attn.q_norm.weight"))?,
        wq_b: dequant_dense(st, man, &format!("{p}.attn.wq_b.weight"))?,
        wkv: dequant_dense(st, man, &format!("{p}.attn.wkv.weight"))?,
        kv_norm: decode_exact(st, man, &format!("{p}.attn.kv_norm.weight"))?,
        wo_a: dequant_dense(st, man, &format!("{p}.attn.wo_a.weight"))?,
        wo_b: dequant_dense(st, man, &format!("{p}.attn.wo_b.weight"))?,
        attn_sink: decode_exact(st, man, &format!("{p}.attn.attn_sink"))?,
        gate_w: decode_exact(st, man, &format!("{p}.ffn.gate.weight"))?,
        gate_bias: decode_exact(st, man, &format!("{p}.ffn.gate.bias"))?,
        ffn_norm: decode_exact(st, man, &format!("{p}.ffn_norm.weight"))?,
        sh_w1: dequant_dense(st, man, &format!("{p}.ffn.shared_experts.w1.weight"))?,
        sh_w3: dequant_dense(st, man, &format!("{p}.ffn.shared_experts.w3.weight"))?,
        sh_w2: dequant_dense(st, man, &format!("{p}.ffn.shared_experts.w2.weight"))?,
        hc_attn_fn: decode_exact(st, man, &format!("{p}.hc_attn_fn"))?,
        hc_attn_scale: decode_exact(st, man, &format!("{p}.hc_attn_scale"))?,
        hc_attn_base: decode_exact(st, man, &format!("{p}.hc_attn_base"))?,
        hc_ffn_fn: decode_exact(st, man, &format!("{p}.hc_ffn_fn"))?,
        hc_ffn_scale: decode_exact(st, man, &format!("{p}.hc_ffn_scale"))?,
        hc_ffn_base: decode_exact(st, man, &format!("{p}.hc_ffn_base"))?,
        comp_wkv: None,
        comp_wgate: None,
        comp_norm: None,
        idx_wq_b: None,
        idx_wk: None,
        idx_weights_proj: None,
        idx_k_norm: None,
        experts: Vec::with_capacity(cfg.n_experts),
        engram_wkv: None,
        engram_qk: None,
    };
    // Compressor / indexer presence is by record existence (the reference
    // `om`/`ov` optionals), not by ratio > 0: e.g. layer 20 (ratio 1) has
    // a compressor, layers 24/36 have an indexer but no `wk`/`k_norm`.
    let any = |name: &str| -> Result<Option<Vec<f32>>> {
        if !man.tensors.contains_key(name) {
            return Ok(None);
        }
        let rec = man.tensors.get(name).unwrap();
        if rec.kind == "exact" { decode_exact(st, man, name).map(Some) } else { dequant_dense(st, man, name).map(Some) }
    };
    w.comp_wkv = any(&format!("{p}.attn.compressor.wkv.weight"))?;
    w.comp_wgate = any(&format!("{p}.attn.compressor.wgate.weight"))?;
    w.comp_norm = any(&format!("{p}.attn.compressor.norm.weight"))?;
    w.idx_wq_b = any(&format!("{p}.attn.indexer.wq_b.weight"))?;
    w.idx_wk = any(&format!("{p}.attn.indexer.wk.weight"))?;
    w.idx_weights_proj = any(&format!("{p}.attn.indexer.weights_proj.weight"))?;
    w.idx_k_norm = any(&format!("{p}.attn.indexer.k_norm.weight"))?;
    if cfg.engram_layers.contains(&l) {
        w.engram_wkv = Some(dequant_dense(st, man, &format!("{p}.engram.wkv.weight"))?);
        let q = decode_exact(st, man, &format!("{p}.engram.q_weight"))?;
        let k = decode_exact(st, man, &format!("{p}.engram.k_weight"))?;
        anyhow::ensure!(q.len() == k.len() && q.len() == cfg.hc * cfg.dim, "{p}.engram.q_weight/k_weight shape");
        w.engram_qk = Some(q.iter().zip(&k).map(|(a, b)| a * b).collect());
    }
    // Routed experts: one shared gate_up sign_in per layer.
    let first = format!("{p}.ffn.experts.0.gate_up");
    let first_rec = man.tensors.get(&first).with_context(|| format!("{first} missing"))?;
    let gate_up_sign = load_signs(st, man, first_rec.sign_in.as_ref().and_then(|s| s.as_deref()).with_context(|| format!("{first}: sign_in missing"))?)?;
    for e in 0..cfg.n_experts {
        let gu = format!("{p}.ffn.experts.{e}.gate_up");
        let dn = format!("{p}.ffn.experts.{e}.down");
        let dn_rec = man.tensors.get(&dn).unwrap();
        let down_sign = load_signs(st, man, dn_rec.sign_in.as_ref().and_then(|s| s.as_deref()).unwrap_or(""))?;
        // gate_up is [2*inter][dim] in input_major (kt outer, nt inner) order:
        // de-interleave per kt so gate gets nt=0..inter/16 and up gets nt=inter/16..2*inter/16.
        let gu_mat = load_expert_mat(st, man, &gu)?;
        anyhow::ensure!(gu_mat.n == 2 * cfg.inter && gu_mat.k == cfg.dim, "{gu}: gate_up shape");
        let n_kt = cfg.dim / 16;
        let half_nt = cfg.inter / 16;
        let row_bytes = half_nt * gu_mat.desc.w * 4;
        let mut gate_tiles = Vec::with_capacity(n_kt * row_bytes);
        let mut up_tiles = Vec::with_capacity(n_kt * row_bytes);
        for kt in 0..n_kt {
            let base = kt * 2 * row_bytes;
            gate_tiles.extend_from_slice(&gu_mat.tiles[base..base + row_bytes]);
            up_tiles.extend_from_slice(&gu_mat.tiles[base + row_bytes..base + 2 * row_bytes]);
        }
        let (g_os, u_os) = match gu_mat.out_signs {
            Some(ref os) => (Some(os[..cfg.inter].to_vec()), Some(os[cfg.inter..].to_vec())),
            None => (None, None),
        };
        let gate = ExpertMat { desc: gu_mat.desc, tiles: gate_tiles, s_row: gu_mat.s_row[..cfg.inter].to_vec(), out_signs: g_os, n: cfg.inter, k: cfg.dim };
        let up = ExpertMat { desc: gu_mat.desc, tiles: up_tiles, s_row: gu_mat.s_row[cfg.inter..].to_vec(), out_signs: u_os, n: cfg.inter, k: cfg.dim };
        w.experts.push(Expert {
            gate,
            up,
            down: load_expert_mat(st, man, &dn)?,
            gate_up_sign_in: gate_up_sign.clone(),
            down_sign_in: down_sign,
        });
    }
    Ok(w)
}

// ---------------------------------------------------------------------------
// model + state
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub expert_matvecs: u64,
    pub expert_cpu_us: u128,
    pub engram_rows: u64,
    pub engram_us: u128,
    pub steps: u64,
}

pub struct Fitq2Model {
    pub cfg: Config,
    pub embed: Vec<f32>, // [vocab][dim]
    pub head: Vec<f32>,  // [vocab][dim]
    pub out_norm: Vec<f32>,
    pub layers: Vec<LayerW>,
    pub engram_tables: HashMap<usize, EngramTable>,
    pub rope: Rope,
    pub comp_rope: Rope,
    pub token_map: Vec<u32>,
    pub engram_primes: Vec<Vec<Vec<u64>>>,
    pub engram_multipliers: Vec<Vec<u64>>,
    pub engram_pad: u32,
    pub stats: Arc<Mutex<Stats>>,
}

pub struct LayerState {
    pub window: Vec<Vec<f32>>, // ring [window][head_dim]
    pub comp_kv_state: Vec<Vec<f32>>,   // [ratio][head_dim]
    pub comp_score_state: Vec<Vec<f32>>, // [ratio][head_dim]
    pub comp_cache: Vec<Vec<f32>>,       // compressed latents
    pub idx_k_cache: Vec<Vec<f32>>,
}

impl LayerState {
    fn new(ratio: usize, window: usize, head_dim: usize) -> Self {
        LayerState {
            window: vec![vec![0.0; head_dim]; window],
            comp_kv_state: vec![vec![0.0; head_dim]; ratio.max(1)],
            comp_score_state: vec![vec![0.0; head_dim]; ratio.max(1)],
            comp_cache: Vec::new(),
            idx_k_cache: Vec::new(),
        }
    }
}

pub struct State {
    pub pos: usize,
    pub h: Vec<f32>, // hc * dim residual stream
    pub layers: Vec<LayerState>,
    pub engram_hist: Vec<i64>, // compressed token ids
    pub topk: Vec<i32>,        // last indexer selection (window-relative)
    pub candidates: Vec<bool>,
    pub comp_src: usize,
    pub idxk_src: usize,
}

impl State {
    pub fn new(m: &Fitq2Model) -> Self {
        State {
            pos: 0,
            h: vec![],
            layers: m.cfg.compress_ratios.iter().map(|&r| LayerState::new(r, m.cfg.window, m.cfg.head_dim)).collect(),
            engram_hist: Vec::new(),
            topk: Vec::new(),
            candidates: Vec::new(),
            comp_src: 0,
            idxk_src: 0,
        }
    }
}

impl Fitq2Model {
    pub fn load(dir: &Path, tokenizer_path: &Path, threads: usize) -> Result<Self> {
        rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build_global()?;
        let cfg_json: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json")?)?;
        let tc = &cfg_json["text_config"];
        let rs = &tc["rope_scaling"];
        let cfg = Config {
            vocab: cfg_usize(tc, "vocab_size"),
            dim: cfg_usize(tc, "hidden_size"),
            inter: cfg_usize(tc, "moe_intermediate_size"),
            n_layers: cfg_usize(tc, "num_hidden_layers"),
            n_heads: cfg_usize(tc, "num_attention_heads"),
            head_dim: cfg_usize(tc, "head_dim"),
            rope_dim: cfg_usize(tc, "qk_rope_head_dim"),
            q_lora: cfg_usize(tc, "q_lora_rank"),
            o_lora: cfg_usize(tc, "o_lora_rank"),
            o_groups: cfg_usize(tc, "o_groups"),
            n_experts: cfg_usize(tc, "n_routed_experts"),
            top_k: cfg_usize(tc, "num_experts_per_tok"),
            window: cfg_usize(tc, "sliding_window"),
            idx_heads: cfg_usize(tc, "index_n_heads"),
            idx_dim: cfg_usize(tc, "index_head_dim"),
            idx_topk: cfg_usize(tc, "index_topk"),
            cand_layer: cfg_usize(tc, "candidate_source_layer_id"),
            cand_blocks: cfg_usize(tc, "candidate_topk_blocks"),
            cand_block: cfg_usize(tc, "candidate_block_size"),
            hc: cfg_usize(tc, "hc_mult"),
            sinkhorn_iters: cfg_usize(tc, "hc_sinkhorn_iters"),
            hc_eps: cfg_f32(tc, "hc_eps"),
            eps: cfg_f32(tc, "rms_norm_eps"),
            swiglu_limit: cfg_f32(tc, "swiglu_limit"),
            route_scale: cfg_f32(tc, "routed_scaling_factor"),
            rope_theta: cfg_f32(tc, "rope_theta"),
            compress_rope_theta: cfg_f32(tc, "compress_rope_theta"),
            rope_factor: rs["factor"].as_f64().unwrap() as f32,
            beta_fast: rs["beta_fast"].as_f64().unwrap() as f32,
            beta_slow: rs["beta_slow"].as_f64().unwrap() as f32,
            original_seq_len: rs["original_max_position_embeddings"].as_u64().unwrap() as usize,
            compress_ratios: cfg_vec(tc, "compress_ratios"),
            kv_sources: cfg_vec(tc, "kv_source_layer_ids"),
            index_sources: cfg_vec(tc, "index_source_layer_ids"),
            engram_layers: cfg_vec(tc, "engram_layer_ids"),
            engram_rows: cfg_vec(tc, "engram_num_embeddings").iter().map(|&v| v as u64).collect(),
            engram_heads: cfg_usize(tc, "engram_n_heads"),
            engram_dim: cfg_usize(tc, "engram_head_dim"),
            engram_ngram: cfg_usize(tc, "engram_max_ngram_size"),
            engram_pad: cfg_usize(tc, "engram_pad_token_id") as i64,
            engram_token_map: vec![],
            engram_primes: vec![],
            engram_multipliers: vec![],
            dspark_targets: vec![],
            expert_rot: vec![],
        };
        let man = FitqManifest::load(dir)?;
        let st = SafeTensors::open(dir, &[])?;
        let embed = dequant_int8row(&st, &man, "embed.weight")?;
        let head = dequant_dense(&st, &man, "head.weight")?;
        let out_norm = decode_exact(&st, &man, "norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            eprintln!("fitq2: loading layer {l}/{}", cfg.n_layers);
            layers.push(load_layer(&st, &man, l, &cfg)?);
        }
        drop(st);
        let (token_map, primes, multipliers, pad_id) = build_engram_layout(tc, tokenizer_path)?;
        let mut engram_tables = HashMap::new();
        for &l in &cfg.engram_layers {
            let name = format!("layers.{l}.engram.embed.weight");
            engram_tables.insert(l, EngramTable::open(dir, &man, &name)?);
        }
        let rope = Rope::new(cfg.rope_dim, 0, cfg.rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);
        let comp_rope = Rope::new(cfg.rope_dim, cfg.original_seq_len, cfg.compress_rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);
        Ok(Fitq2Model {
            cfg,
            embed,
            head,
            out_norm,
            layers,
            engram_tables,
            rope,
            comp_rope,
            token_map,
            engram_primes: primes,
            engram_multipliers: multipliers,
            engram_pad: pad_id,
            stats: Arc::new(Mutex::new(Stats::default())),
        })
    }

    /// `y = W x`, `W` is `[n][k]` f32 row-major (rayon over rows).
    fn dense_matvec(w: &[f32], x: &[f32], n: usize, k: usize, y: &mut [f32]) {
        assert_eq!(w.len(), n * k, "dense_matvec w shape mismatch");
        assert_eq!(x.len(), k, "dense_matvec x shape mismatch");
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            let row = &w[r * k..(r + 1) * k];
            *out = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        });
    }

    /// Rotate `x` in place in block-128 blocks: `x <- had_128(x) * signs / sqrt(128)`.
    fn rotate_activation(x: &mut [f32], signs: &[f32], sign_first: bool) {
        let n = x.len();
        debug_assert!(n % 128 == 0);
        let inv = 1.0 / 128f32.sqrt();
        for base in (0..n).step_by(128) {
            let mut block = x[base..base + 128].to_vec();
            if sign_first {
                for i in 0..128 {
                    block[i] *= signs[base + i];
                }
            }
            let mut h = 1usize;
            while h < 128 {
                for i in (0..128).step_by(2 * h) {
                    for j in i..i + h {
                        let (a, c) = (block[j], block[j + h]);
                        block[j] = a + c;
                        block[j + h] = a - c;
                    }
                }
                h *= 2;
            }
            if sign_first {
                for i in 0..128 {
                    block[i] *= inv;
                }
            } else {
                for i in 0..128 {
                    block[i] *= signs[base + i] * inv;
                }
            }
            x[base..base + 128].copy_from_slice(&block);
        }
    }

    fn expert_matvec(exp: &ExpertMat, x_rot: &[f32], out: &mut [f32], stats: &mut Stats) -> Result<()> {
        let (a, ascale, asum) = fitq2_k5::quantize_a8_block128(x_rot)?;
        out.fill(0.0);
        fitq2_k6::matvec_k6_range(exp.desc, &exp.tiles, &exp.s_row, exp.n, exp.k, &a, &ascale, &asum, out, 1, 0, exp.n / 16)?;
        if let Some(ref os) = exp.out_signs {
            Self::rotate_activation(out, os, false);
        }
        stats.expert_matvecs += 1;
        Ok(())
    }

    /// One routed expert: gate+up in the shared rotated basis, SwiGLU
    /// (limit on the gate only), `down` in the rotated basis. `wt` is
    /// `scores[e] / wsum * route_scale` (reference `run`).
    fn expert_forward(&self, exp: &Expert, x: &[f32], wt: f32, out: &mut [f32], stats: &mut Stats) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut x_rot = x.to_vec();
        Self::rotate_activation(&mut x_rot, &exp.gate_up_sign_in, true);
        let mut g = vec![0.0f32; self.cfg.inter];
        let mut u = vec![0.0f32; self.cfg.inter];
        Self::expert_matvec(&exp.gate, &x_rot, &mut g, stats)?;
        Self::expert_matvec(&exp.up, &x_rot, &mut u, stats)?;
        let lim = self.cfg.swiglu_limit;
        let mut mid: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| {
            round_bf16(silu(g.min(lim)) * u.clamp(-lim, lim) * wt)
        }).collect();
        let mut mid_rot = mid.clone();
        Self::rotate_activation(&mut mid_rot, &exp.down_sign_in, true);
        let _ = &mut mid;
        Self::expert_matvec(&exp.down, &mid_rot, out, stats)?;
        stats.expert_cpu_us += t0.elapsed().as_micros() as u128;
        Ok(())
    }

    /// Shared expert: `sh_gate` (w1), `sh_up` (w3), `sh_down` (w2), wt=1.
    fn shared_expert(&self, w: &LayerW, x: &[f32], out: &mut Vec<f32>) {
        let inter = self.cfg.inter;
        let mut g = vec![0.0f32; inter];
        let mut u = vec![0.0f32; inter];
        Self::dense_matvec(&w.sh_w1, x, inter, self.cfg.dim, &mut g);
        Self::dense_matvec(&w.sh_w3, x, inter, self.cfg.dim, &mut u);
        let lim = self.cfg.swiglu_limit;
        let mid: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| round_bf16(silu(g.min(lim)) * u.clamp(-lim, lim))).collect();
        out.resize(self.cfg.dim, 0.0);
        Self::dense_matvec(&w.sh_w2, &mid, self.cfg.dim, inter, out);
    }

    /// Engram: gather the 24 rows, `kv = wkv(e)` -> `(key, value)`, gate
    /// each HC stream with `q_weight * k_weight` (reference `engram`).
    fn engram(&self, st: &mut State, l: usize, stats: &mut Stats) -> Result<()> {
        let t0 = std::time::Instant::now();
        let w = &self.layers[l];
        let li = self.cfg.engram_layers.iter().position(|&x| x == l).unwrap();
        let hist = &st.engram_hist;
        let n = self.cfg.engram_ngram;
        let t = hist.len() - 1;
        let mut toks = vec![0i64; n];
        let mut blocked = false;
        for s in 0..n {
            let src = if t >= s { hist[t - s] } else { -1 };
            blocked = blocked || t < s || src == -1;
            toks[s] = if blocked { self.cfg.engram_pad } else { src };
        }
        let mult = &self.engram_multipliers[li];
        let per_layer = (n - 1) * self.cfg.engram_heads;
        let primes_flat: Vec<u64> = self.engram_primes[li].iter().flatten().copied().collect();
        let mut offsets = vec![0u64; per_layer];
        for i in 1..per_layer {
            offsets[i] = offsets[i - 1] + primes_flat[i - 1];
        }
        let mut rolling: i128 = (toks[0] as i128).wrapping_mul(mult[0] as i128);
        let mut ids: Vec<u64> = Vec::new();
        for i in 1..n {
            rolling ^= (toks[i] as i128).wrapping_mul(mult[i] as i128);
            for hd in 0..self.cfg.engram_heads {
                let col = (i - 1) * self.cfg.engram_heads + hd;
                ids.push(rolling.rem_euclid(primes_flat[col] as i128) as u64 + offsets[col]);
            }
        }
        let table = &self.engram_tables[&l];
        let hd = self.cfg.engram_dim;
        let mut e = vec![0.0f32; ids.len() * hd];
        for (k, &row) in ids.iter().enumerate() {
            let r = table.row(row)?;
            e[k * hd..(k + 1) * hd].copy_from_slice(&r);
        }
        stats.engram_rows += ids.len() as u64;
        let d = self.cfg.dim;
        let mut kv = vec![0.0f32; (self.cfg.hc + 1) * d];
        Self::dense_matvec(w.engram_wkv.as_ref().unwrap(), &e, (self.cfg.hc + 1) * d, ids.len() * hd, &mut kv);
        let (key, value) = kv.split_at(self.cfg.hc * d);
        let wqk = w.engram_qk.as_ref().unwrap();
        for k in 0..self.cfg.hc {
            let h = &st.h[k * d..(k + 1) * d];
            let kk = &key[k * d..(k + 1) * d];
            let rh = 1.0 / (h.iter().map(|v| v * v).sum::<f32>() / d as f32 + self.cfg.eps).sqrt();
            let rk = 1.0 / (kk.iter().map(|v| v * v).sum::<f32>() / d as f32 + self.cfg.eps).sqrt();
            let dt: f32 = (0..d).map(|i| h[i] * wqk[k * d + i] * kk[i]).sum::<f32>() * rh * rk / (d as f32).sqrt();
            let gate = sigmoid(dt.abs().max(1e-6).sqrt().copysign(dt));
            for i in 0..d {
                st.h[k * d + i] = round_bf16(st.h[k * d + i] + gate * value[i]);
            }
        }
        stats.engram_us += t0.elapsed().as_micros() as u128;
        Ok(())
    }

    fn attention(&self, st: &mut State, l: usize, x: &[f32]) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let t = st.pos;
        let (hd, rd, nh) = (c.head_dim, c.rope_dim, c.n_heads);
        let lw = &self.layers[l];
        let rope = if lw.ratio > 0 { &self.comp_rope } else { &self.rope };
        let mut qr = vec![0.0f32; c.q_lora];
        Self::dense_matvec(&lw.wq_a, x, c.q_lora, c.dim, &mut qr);
        rmsnorm_inplace(&mut qr, &lw.q_norm, c.eps);
        round_bf16_slice(&mut qr);
        let mut q = vec![0.0f32; nh * hd];
        Self::dense_matvec(&lw.wq_b, &qr, nh * hd, c.q_lora, &mut q);
        for h in 0..nh {
            rope.apply(&mut q[h * hd + hd - rd..(h + 1) * hd], t, false);
        }
        let mut kv = vec![0.0f32; hd];
        Self::dense_matvec(&lw.wkv, x, hd, c.dim, &mut kv);
        rmsnorm_inplace(&mut kv, &lw.kv_norm, c.eps);
        rope.apply(&mut kv[hd - rd..], t, false);
        fake_fp8(&mut kv, 32);
        let ls = &mut st.layers[l];
        ls.window[t % c.window] = kv.clone();
        let oldest = t % c.window + 1;
        let mut slots: Vec<i64> = (oldest..c.window).chain(0..oldest).map(|i| i as i64).collect();
        for s in slots.iter_mut() {
            if *s as usize > t {
                *s = -1;
            }
        }
        let mut comp_rows: Vec<Vec<f32>> = Vec::new();
        let mut latent: Option<Vec<f32>> = None;
        if lw.ratio > 0 {
            let ratio = lw.ratio;
            let compress_len = (t + 1) / ratio;
            if c.kv_sources.contains(&l) {
                let ls = &mut st.layers[l];
                if ratio == 1 {
                    let mut v = vec![0.0f32; hd];
                    Self::dense_matvec(lw.comp_wkv.as_ref().unwrap(), x, hd, c.dim, &mut v);
                    rmsnorm_inplace(&mut v, lw.comp_norm.as_ref().unwrap(), c.eps);
                    latent = Some(v);
                } else {
                    let mut kvp = vec![0.0f32; hd];
                    Self::dense_matvec(lw.comp_wkv.as_ref().unwrap(), x, hd, c.dim, &mut kvp);
                    let mut sc = vec![0.0f32; hd];
                    Self::dense_matvec(lw.comp_wgate.as_ref().unwrap(), x, hd, c.dim, &mut sc);
                    let slot = t % ratio;
                    ls.comp_kv_state[slot] = kvp;
                    ls.comp_score_state[slot] = sc;
                    if (t + 1) % ratio == 0 {
                        let mut v = vec![0.0f32; hd];
                        for j in 0..hd {
                            let mx = (0..ratio).map(|s| ls.comp_score_state[s][j]).fold(f32::NEG_INFINITY, f32::max);
                            let den: f32 = (0..ratio).map(|s| (ls.comp_score_state[s][j] - mx).exp()).sum();
                            v[j] = (0..ratio).map(|s| ls.comp_kv_state[s][j] * (ls.comp_score_state[s][j] - mx).exp() / den).sum();
                        }
                        round_bf16_slice(&mut v);
                        rmsnorm_inplace(&mut v, lw.comp_norm.as_ref().unwrap(), c.eps);
                        latent = Some(v);
                    }
                }
                st.comp_src = l;
            }
            if c.index_sources.contains(&l) {
                if compress_len == 0 {
                    st.topk = vec![];
                } else {
                    st.topk = self.indexer(st, l, x, &qr, latent.as_deref(), c.window as i32)?;
                }
            }
            if let Some(mut lat) = latent {
                rope.apply(&mut lat[hd - rd..], t + 1 - ratio, false);
                fake_fp4(&mut lat, 16, true);
                st.layers[l].comp_cache.push(lat);
            }
            let src = &st.layers[st.comp_src].comp_cache;
            for &i in &st.topk {
                if i >= 0 {
                    comp_rows.push(src[i as usize - c.window].clone());
                }
            }
        }
        let ls = &st.layers[l];
        let rows: Vec<&Vec<f32>> = slots
            .iter()
            .filter(|&&s| s >= 0)
            .map(|&s| &ls.window[s as usize])
            .chain(comp_rows.iter())
            .collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let sc: Vec<f32> = rows.iter().map(|r| qh.iter().zip(r.iter()).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(-1e30f32, f32::max);
            let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let den: f32 = ex.iter().sum::<f32>() + (lw.attn_sink[h] - mx).exp();
            let oh = &mut o[h * hd..(h + 1) * hd];
            for (e, r) in ex.iter().zip(&rows) {
                let p = e / den;
                for j in 0..hd {
                    oh[j] += p * r[j];
                }
            }
            round_bf16_slice(oh);
            rope.apply(&mut oh[hd - rd..], t, true);
        }
        // grouped low-rank output projection
        let gsz = nh * hd / c.o_groups;
        let mut r = vec![0.0f32; c.o_groups * c.o_lora];
        for gi in 0..c.o_groups {
            let mut og = o[gi * gsz..(gi + 1) * gsz].to_vec();
            fake_fp8(&mut og, 32);
            let wa = &lw.wo_a[gi * c.o_lora * gsz..(gi + 1) * c.o_lora * gsz];
            let rg = &mut r[gi * c.o_lora..(gi + 1) * c.o_lora];
            rg.par_iter_mut().enumerate().for_each(|(ri, out)| {
                let row = &wa[ri * gsz..(ri + 1) * gsz];
                *out = row.iter().zip(&og).map(|(a, b)| a * b).sum();
            });
        }
        round_bf16_slice(&mut r);
        let mut out = vec![0.0f32; c.dim];
        Self::dense_matvec(&lw.wo_b, &r, c.dim, c.o_groups * c.o_lora, &mut out);
        Ok(out)
    }

    fn indexer(&self, st: &mut State, l: usize, x: &[f32], qr: &[f32], latent: Option<&[f32]>, offset: i32) -> Result<Vec<i32>> {
        let c = &self.cfg;
        let t = st.pos;
        let ratio = self.layers[l].ratio;
        let (id, rd, nh) = (c.idx_dim, c.rope_dim, c.idx_heads);
        let rope = &self.comp_rope;
        let lw = &self.layers[l];
        if c.kv_sources.contains(&l) {
            if let Some(lat) = latent {
                let mut k = vec![0.0f32; id];
                Self::dense_matvec(lw.idx_wk.as_ref().unwrap(), lat, id, c.head_dim, &mut k);
                rmsnorm_inplace(&mut k, lw.idx_k_norm.as_ref().unwrap(), c.eps);
                rope.apply(&mut k[id - rd..], t + 1 - ratio, false);
                fake_fp4(&mut k, 32, false);
                st.layers[l].idx_k_cache.push(k);
            }
            st.idxk_src = l;
        }
        let mut q = vec![0.0f32; nh * id];
        Self::dense_matvec(lw.idx_wq_b.as_ref().unwrap(), qr, nh * id, c.q_lora, &mut q);
        for h in 0..nh {
            rope.apply(&mut q[h * id + id - rd..(h + 1) * id], t, false);
            fake_fp4(&mut q[h * id..(h + 1) * id], 32, false);
        }
        let mut wts = vec![0.0f32; nh];
        Self::dense_matvec(lw.idx_weights_proj.as_ref().unwrap(), x, nh, c.dim, &mut wts);
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        let kc = &st.layers[st.idxk_src].idx_k_cache;
        let end = (t + 1) / ratio;
        let mut score: Vec<f32> = (0..end)
            .map(|s| {
                let k = &kc[s];
                (0..nh)
                    .map(|h| q[h * id..(h + 1) * id].iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>().max(0.0) * round_bf16(wts[h] * wscale))
                    .sum()
            })
            .collect();
        if l == c.cand_layer {
            let bs = c.cand_block;
            let nb = (end + bs - 1) / bs;
            let mut bscore: Vec<f32> = (0..nb)
                .map(|b| score[b * bs..((b + 1) * bs).min(end)].iter().cloned().fold(f32::NEG_INFINITY, f32::max))
                .collect();
            let last = (end - 1) / bs;
            bscore[last] = f32::INFINITY;
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by(|&a, &b| bscore[b].partial_cmp(&bscore[a]).unwrap());
            let mut keep = vec![false; end];
            for &b in order.iter().take(c.cand_blocks.min(nb)) {
                if bscore[b] > f32::NEG_INFINITY {
                    for i in b * bs..((b + 1) * bs).min(end) {
                        keep[i] = true;
                    }
                }
            }
            st.candidates = keep;
        } else if l > c.cand_layer {
            for (s, v) in score.iter_mut().enumerate() {
                if !st.candidates.get(s).copied().unwrap_or(false) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let k = c.idx_topk.min(end);
        let mut order: Vec<usize> = (0..end).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
        let mut idx: Vec<usize> = order[..k].to_vec();
        idx.sort();
        Ok(idx
            .iter()
            .map(|&i| if i < end && score[i] > f32::NEG_INFINITY { i as i32 + offset } else { -1 })
            .collect())
    }

    fn moe(&self, l: usize, x: &[f32], stats: &mut Stats) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let lw = &self.layers[l];
        let scores: Vec<f32> = (0..c.n_experts)
            .map(|e| softplus(lw.gate_w[e * c.dim..(e + 1) * c.dim].iter().zip(x).map(|(a, b)| a * b).sum()).sqrt())
            .collect();
        let mut order: Vec<usize> = (0..c.n_experts).collect();
        order.sort_by(|&a, &b| (scores[b] + lw.gate_bias[b]).partial_cmp(&(scores[a] + lw.gate_bias[a])).unwrap());
        let sel = &order[..c.top_k];
        let wsum: f32 = sel.iter().map(|&e| scores[e]).sum();
        let mut y = vec![0.0f32; c.dim];
        for &e in sel {
            let mut eo = vec![0.0f32; c.dim];
            self.expert_forward(&lw.experts[e], x, scores[e] / wsum * c.route_scale, &mut eo, stats)?;
            for i in 0..c.dim {
                y[i] += eo[i];
            }
        }
        let mut sh = Vec::new();
        self.shared_expert(lw, x, &mut sh);
        for i in 0..c.dim {
            y[i] += sh[i];
        }
        round_bf16_slice(&mut y);
        Ok(y)
    }

    fn ref_layer(&self, st: &mut State, l: usize, pre_mix: &[f32], stats: &mut Stats) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let lw = &self.layers[l];
        if c.engram_layers.contains(&l) {
            self.engram(st, l, stats)?;
        }
        let res = st.h.clone();
        let (a_pre, a_post, a_comb) = hc_mixes_pub(c, &st.h, &lw.hc_attn_fn, &lw.hc_attn_scale, &lw.hc_attn_base);
        let mut x = hc_pre_pub(c, &st.h, pre_mix);
        rmsnorm_inplace(&mut x, &lw.attn_norm, c.eps);
        round_bf16_slice(&mut x);
        let a = self.attention(st, l, &x)?;
        st.h = hc_post_pub(c, &a, &res, &a_post, &a_comb);
        let res = st.h.clone();
        let (f_pre, f_post, f_comb) = hc_mixes_pub(c, &st.h, &lw.hc_ffn_fn, &lw.hc_ffn_scale, &lw.hc_ffn_base);
        let mut x = hc_pre_pub(c, &st.h, &a_pre);
        rmsnorm_inplace(&mut x, &lw.ffn_norm, c.eps);
        round_bf16_slice(&mut x);
        let f = self.moe(l, &x, stats)?;
        st.h = hc_post_pub(c, &f, &res, &f_post, &f_comb);
        Ok(f_pre)
    }

    pub fn step(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let d = c.dim;
        st.engram_hist.push(self.token_map[token as usize] as i64);
        let mut e = self.embed[token as usize * d..(token as usize + 1) * d].to_vec();
        round_bf16_slice(&mut e);
        st.h = (0..c.hc).flat_map(|_| e.iter().cloned()).collect();
        let mut pre_mix = vec![0.0f32; c.hc];
        pre_mix[0] = 1.0;
        let mut stats = Stats::default();
        for l in 0..c.n_layers {
            pre_mix = self.ref_layer(st, l, &pre_mix, &mut stats)?;
        }
        let mut x = hc_pre_pub(c, &st.h, &pre_mix);
        rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
        st.pos += 1;
        let mut logits = vec![0.0f32; c.vocab];
        Self::dense_matvec(&self.head, &x, c.vocab, d, &mut logits);
        let mut s = self.stats.lock().unwrap();
        s.steps += 1;
        s.expert_matvecs += stats.expert_matvecs;
        s.expert_cpu_us += stats.expert_cpu_us;
        s.engram_rows += stats.engram_rows;
        s.engram_us += stats.engram_us;
        Ok(logits)
    }
}

pub fn greedy(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Greedy generation: prefill `prompt`, then decode `n` tokens. Returns
/// (generated ids, prompt ms, decode ms per token).
pub fn generate(m: &Fitq2Model, prompt: &[u32], n: usize) -> Result<(Vec<u32>, f64, Vec<f64>)> {
    let mut st = State::new(m);
    let t0 = std::time::Instant::now();
    let mut logits = Vec::new();
    for &tok in prompt {
        logits = m.step(&mut st, tok)?;
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut out = Vec::new();
    let mut step_ms = Vec::new();
    for _ in 0..n {
        let next = greedy(&logits);
        out.push(next);
        let t = std::time::Instant::now();
        logits = m.step(&mut st, next)?;
        step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((out, prefill_ms, step_ms))
}

/// Batch decode: `b` independent streams, one token per stream per step.
pub fn generate_batch(m: &Fitq2Model, prompts: &[Vec<u32>], n: usize) -> Result<(Vec<Vec<u32>>, Vec<f64>)> {
    anyhow::ensure!(!prompts.is_empty(), "empty batch");
    let mut states: Vec<State> = prompts.iter().map(|_| State::new(m)).collect();
    let mut logits: Vec<Vec<f32>> = Vec::new();
    for (si, prompt) in prompts.iter().enumerate() {
        let mut l = Vec::new();
        for &tok in prompt {
            l = m.step(&mut states[si], tok)?;
        }
        logits.push(l);
    }
    let mut outs: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    let mut step_ms = Vec::new();
    for _ in 0..n {
        let t = std::time::Instant::now();
        for si in 0..prompts.len() {
            let next = greedy(&logits[si]);
            outs[si].push(next);
            logits[si] = m.step(&mut states[si], next)?;
        }
        step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((outs, step_ms))
}
