# FITQ 2.0.1 Dual-GPU End-to-End 16K Results (`DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`)

Measured on **2× RTX 2080 Ti (22 GiB `sm_75`, PCIe Gen3 ×16)** + **Xeon E5-2698 v4 (20C/40T Broadwell `AVX2`, 251 GiB DDR4)** + **SSD-backed `packedrow fq6` Engram** (shards 52–53, `pread` only).

**Command:**
```sh
dsx bench-fitq2-16k \
  --model DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw \
  --prompt-file ids4096.txt \
  --prompt-len 16384 \
  --batches 1,2,4,8 \
  -n 32 --chunk 256 --threads 36 --vram-reserve-mb 1800
```

## Model Placement (Loaded ONCE Across All `B ∈ {1, 2, 4, 8}`)

- **GPU 0:** `20,196 / 22,000 MiB` (`19.72 / 21.48 GiB`) — layers `0..19` FP16 dense + `engram_wkv` (L1, L14) + `1,058` routed experts
- **GPU 1:** `20,206 / 21,998 MiB` (`19.73 / 21.48 GiB`) — layers `20..39` FP16 dense + `lm_head` FP16 + `841` routed experts
- **Host RAM:** `13,461` routed experts (`kernel6` AVX2 repacked, unsplit `gate_up [4608, 5120]`) + `embed` (`f32`)
- **SSD (`pread` only):** `packedrow fq6` Engram tables (`layers.1` & `layers.14`, ~138.8 GiB)
- **Cold load:** `2,302.4 s` (SATA SSD read across 54 shards)
- **Post-exit GPU state:** GPU 0 `1 MiB / 0%`, GPU 1 `17 MiB / 0%`

## Gate 1 — Coherence Check

- Prompt: `"The capital of France is"` (`[671, 6102, 294, 8760, 344]`)
- v2 output: `" Paris. Berlin is in Germany. Madrid is in Spain. Rome is in Italy"`
- v3 output: `" Paris.. But wait, is it? No, it's actually Lyon"`

## Gate 2 — Resident `16,384`-Token Prefill + 32-Step Decode (`B = 1, 2, 4, 8`)

| `B` | Total Prefill Tok | Prefill (`ms`) | Prefill (`tok/s`) | Decode (`ms`) | `ms/step` | Decode (`tok/s`) | GPU Hit `%` | `dense_ms` | `attn_ms` | `exp_gpu_ms` | `exp_cpu/stream_ms` | `engram_ms` | `hc_ms` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 16,384 | 755,133.7 | **21.7** | 16,076.3 | **502.39** | **1.99** | 12.8% | 63,698.7 | 99,063.9 | 5,115.1 | 149,576.2 | 311,490.6 | 99,716.7 |
| **2** | 32,768 | 701,568.7 | **46.7** | 27,648.7 | **864.02** | **2.31** | 12.8% | 125,542.1 | 198,171.5 | 9,246.1 | 110,092.0 | 6,854.3 | 199,031.6 |
| **4** | 65,536 | 1,362,201.1 | **48.1** | 41,567.2 | **1,298.97** | **3.08** | 12.8% | 252,631.7 | 396,941.6 | 16,825.5 | 171,287.1 | 12,360.4 | 396,361.2 |
| **8** | 131,072 | 2,686,268.0 | **48.8** | 60,857.5 | **1,901.80** | **4.21** | 12.7% | 507,186.8 | 795,812.1 | 30,952.4 | 300,591.1 | 24,783.1 | 785,134.6 |

## Comparison vs Milestone 18 `IQ1_S` Baseline

| Metric | Milestone 18 `IQ1_S` | FITQ2 `2.60bpw` (`v3` Dual-GPU) | Notes |
|---|---:|---:|---|
| Routed expert pool size | Fits ~36%+ in 2×22 GiB VRAM | `174.2 GB` (`12.8%` in 2×22 GiB VRAM) | `2.60bpw` is ~2× larger than `IQ1_S` |
| `B=1` Decode | `37.01 tok/s` | **`1.99 tok/s`** (`502.39 ms/step`) | `87.2%` experts in DDR4 RAM (`2.38 GB/tok`) |
| `B=8` Decode | `104.53–242.61 tok/s` | **`4.21 tok/s`** (`1,901.80 ms/step`) | CPU `kernel6` AVX2 + GPU overlapped |
| Prefill (`4K` / `16K`) | `1,266 tok/s` (`4K×1`) | **`21.7–48.8 tok/s`** (`16K×1..8`) | 1-pass streaming MoE itself hit **`436 tok/s`** (`300.6 s` / `131K` tok) |

## Next High-Leverage Optimization Targets (from `B=8` Profile)

1. **`attn_ms` (`795.8 s`, 29.6%):** Replace scalar `fitq2_attn_batch_f32` with `sparse_attn_tc75` Tensor-Core attention.
2. **`hc_ms` (`785.1 s`, 29.2%):** Move `hc_mixes` / `hc_pre` / `hc_post` onto GPU (eliminates CPU copy-backs of `h_chunk`).
3. **`dense_ms` (`507.2 s`, 18.9%):** Keep activations resident on GPU across pre-MoE sub-chunks (`256 → 1024+`).
4. **Expert placement:** Replace round-robin `12.8%` uniform placement with trace-guided hot-expert placement.
5. **Cold load (`2,302 s`):** Stream directly via `pread` + `posix_fadvise` without `mmap` page-cache pressure.

*(Combined targets #1–#3 remove ~78% of `B=8 × 16K` prefill wall time, bringing prefill toward the `~300 s` `exp_stream_tc` floor / **`~300–430+ tok/s`**.)*
