# dsx-turing: DeepSeek-V4.1-Flash on 2x RTX 2080 Ti (sm_75) and Broadwell Xeons

This is a fork of [lxe/dsx](https://github.com/lxe/dsx) (MIT, copyright Aleksey Smolenchuk, see `LICENSE`).
Everything not listed here is upstream's work.
The fork targets one machine class: two Turing GPUs (RTX 2080 Ti, 22 GB each) plus a many-core Broadwell Xeon (AVX2, no AVX-512, no VNNI) that runs the cold MoE experts.

## What this fork adds

### Turing (sm_75) tensor-core kernels

Turing has no `cp.async`, no bf16 MMA and no `m16n8k32` MMA, so the sm_80 paths cannot be reused.
The new kernels use only sm_75 instructions: HMMA `m16n8k8` f16, IMMA `m8n8k16` s8, and `ldmatrix`.
On other architectures the kernels exist as `__trap()` stubs and the host only selects them when the device is sm_75.

| Kernel | Where | What it does |
|---|---|---|
| `indexer_score_tc75` | `nvidia/src/kernels/turing_custom.cuh` | Prefill sparse indexer on fp16 tensor cores (the scalar kernel is shuffle-bound) |
| `gemv_q8_imma75` + `quant_act_q8_75` | `turing_custom.cuh` | Dense Q8_0 GEMM for 1 to 8 tokens on int8 tensor cores (the fp32 path is ALU-bound on Turing from T = 6) |
| `sparse_attn_tile75` | `turing_custom.cuh` | Split-K decode and verify attention with 16-row tiles: about 17 KB of shared memory instead of 36 KB, so 3 blocks fit one SM instead of 1 |
| `sparse_attn_tc75`, `sparse_attn_tc75_fast` | `nvidia/src/attn.rs`, `dsx.cu` | Sparse attention on fp16 `m16n8k8` tensor cores |
| `expert_fast` int8 MMA (`imma8816`) | `nvidia/src/kernels/sm75.cuh`, `expert_fast.cuh` | Routed-expert GEMV on Turing's native int8 MMA |
| `gemv_q5g4`, `gemv_q5s8` (+ `_1`, `_1_col` forms), `gemv_q6g4_1_col` | `dsx.cu` | Q5_K and Q6_K dense GEMVs for 1 and multiple tokens (upstream had the base `q5p` and `q6p` plane kernels) |

`sm75.cuh` holds the shared helpers (`ldmatrix`, int8 and f16 MMA wrappers) and keeps the dp4a fallback for sm_70.

### Broadwell AVX2 CPU path

- `nvidia/src/cpu/qdot.rs`: AVX2 quantized dot kernels with L1-resident sign-mask tables for the IQ2 grids, and a BMI2 fast-path check.
- `nvidia/src/cpu/pool.rs`: a topology-aware expert pool.
  It reads physical-core sibling groups from sysfs and places one worker per physical core on large servers (tested layout: 20C/40T Xeon E5-2698 v4).
  Two physical cores are kept for GPU issue and the coordinator, two more for Engram and tiering helpers.
  The original 12700K reference layout is used only when exactly CPUs `0..20` are allowed.

### Hybrid Dense-TP2 (`DSX_DENSE_TP2=1`)

`nvidia/src/gpumodel/tp2.rs` splits the bandwidth-heavy dense sub-layers across both GPUs on single-token decode steps while keeping whole-expert placement unchanged.
Attention is split by heads and groups with one mapped-host all-reduce per layer (about 18 us p50 on 2x 2080 Ti).
The shared expert is split by rows and columns and adds its partial straight into the existing handoff, with no extra sync.
It is opt-in because it costs about 4 GB on GPU1, which pushes some experts to the CPU: on Maya-S IQ2_XXS it was 7% slower at B=1 (18.51 against 19.98 tok/s), so measure it on your own model.

### Continuous batching (`dsx-server --parallel N`, N = 2 to 8)

`nvidia/src/gpumodel/batch.rs` and `nvidia/src/server/batch_sched.rs`:

- Each request owns a KV slot (about 58 MB per 16K-context slot) and slot swaps are O(1) pointer swaps.
- Dense GEMMs read the weights once for all B streams.
- Per-stream attention reads each stream's own slot buffers directly.
- Routed and shared MoE run across GPU0, GPU1 and the CPU pool for all rows at once.
- Engram rows are gathered by an asynchronous helper (`RowGather`) while layer 0 runs.
- The hyper-connection mixes use 8 split partial dots (`HC_SPLITS = 8`), reduced in the single-token decode order, so row `i` of a batch is bit-identical to the single-token step of the same stream.

### Zero-VRAM suffix speculation (`DSX_SERVER_SUFFIX_SPEC=1`)

`core/src/suffix/` holds an online suffix automaton, tool-result "shadow" views and a drafter with a source ladder.
It is pure Rust on the CPU, costs microseconds per step and uses no VRAM.
`core/src/verify_gov.rs` is an expected-tokens-per-millisecond governor that decides the verify length.
It is active only with `--parallel 1` and without `--dspark`.
With `--parallel` above 1 it is inert.

### DSpark on GPU1 with Q5_K and Q6_K heads

`nvidia/src/gpumodel/dspark.rs` now copies Q5_K and Q6_K head planes to the drafter GPU and runs them with the same planes kernels, instead of refusing.

### Opt-in verify-tail pruning (`DSX_VERIFY_TAIL=1`)

On verify passes (more than one row), singleton CPU tail picks well below their row's best weight are dropped (`verify_route_mask`, threshold `DSX_VERIFY_TAIL_THR`, default 0.15).
Row 0 is never pruned.
It is off by default, and a pure-Rust reference (`prune_route` in `verify_gov.rs`) is the specification the kernel must match bit for bit.

### Probes

`nvidia/src/bin/allreduce-probe.rs` and `nvidia/src/bin/tflops-probe.rs` measure the two-GPU all-reduce latency and the sm_75 tensor-core throughput.

## Verified results

Hardware: 2x RTX 2080 Ti 22 GB (sm_75, about 12 GB/s host link), Xeon E5-2698 v4 (20C/40T), 251 GiB RAM, model on NVMe.
Every number is a single run: no variance was measured.
Adaptive expert placement keeps learning during a session, so early and late runs of the same model differ.

Models: AtomicChat `IQ2_XS-Engram-Q2_K` and Maya-S `IQ2_XXS` (with an Unsloth IQ4_NL Engram table), both DeepSeek-V4.1-Flash-1214.

### Continuous batching, aggregate tok/s (`dsx bench-batch`, ctx 16384, 64 tokens per stream, `DSX_DENSE_TP2=0`)

| B | Maya-S IQ2_XXS | AtomicChat IQ2_XS |
|---:|---:|---:|
| 1 | 25.98 | 27.03 |
| 2 | 28.42 | 24.24 |
| 4 | 36.21 | 29.29 |
| 8 | 45.22 | 31.67 |

### Single stream

| Measure | Maya-S IQ2_XXS | AtomicChat IQ2_XS |
|---|---:|---:|
| `dsx gen`, ctx 16384, 128 tokens | 19.98 (young tier file) | 27.11 (mature tier file) |
| Plain-decode baseline inside the speculation run (ctx 4096), later in the session | 29.52 | 25.94 |
| `dsx-server`, warm request, decode tok/s | 28.14 | 29.41 |
| `dsx-server --parallel 4`, 4 concurrent, aggregate wall tok/s | 24.04 | 26.99 |

The 4-stream server run is slower than the `bench-batch` sweep suggests (it includes four prefills and the HTTP layer).
The cause was not isolated.

### Speculation

DSpark (AtomicChat drafter) did not beat plain decode on either model: 0.59x to 0.80x on Maya-S and 0.88x to 0.98x on AtomicChat.
The `auto` mode made zero verify passes, so its ratio is plain-against-plain noise and not a speedup.
Suffix speculation was enabled in the Maya-S server smoke runs (active only in the single-stream one), and no separate speedup figure was measured.

### Correctness checks

- `cargo test -p dsx-core`: 95 of 95 pass (79 unit, 1 native-quant, 14 server, 1 t16 golden).
- CUDA unit tests on real 2080 Ti hardware: 7 of 7 pass (3 in `gpu_expert_fast`, 4 in `gpu_turing_custom`: `indexer_score_tc75`, `sparse_attn_tile75`, `gemv_q8_imma75` against their reference kernels, plus an exact-parity check of `verify_route_mask`).
- Batch parity: stream 0's 16 greedy tokens are identical at B = 1, 2 and 4 (`bench-batch`, `DSX_TIER=0 DSX_ADAPT=0 DSX_DENSE_TP2=0 DSX_IMMA_Q8=0`, fixed placement).

## Building and testing

```sh
# type-check everything without a CUDA toolkit
NVCC=/usr/bin/true LUMEN_ALLOW_LOCAL_COMPILE=1 cargo check -p dsx --features cuda

# CPU tests
cargo test -p dsx-core

# on a Turing box with CUDA: kernel parity and microbenchmarks
cargo test --release -p dsx --features cuda --test gpu_turing_custom -- --nocapture

# batching sweep
cargo run --release -p dsx --features cuda -- bench-batch --model <first-shard.gguf> \
  --ids @<prompt.ids> --streams 1,2,4,8 -n 64 --ctx 16384 --chunk 256 --arena-gb 150
```

## Known limits

- Tuned and measured only on 2x 2080 Ti with one Xeon model.
  Other Turing parts and other CPUs are untested.
- `DSX_DENSE_TP2` and `DSX_VERIFY_TAIL` are off by default because neither won in the measurements above.
- Suffix speculation does nothing under `--parallel` above 1.
- The Maya-S quality figures published by its authors assume Maya's own Engram table, which these runs did not use.
