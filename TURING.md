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
| `iq2xxs_gemm_hmma75_t16`, `_t32`, `_t64` | `turing_custom.cuh`, `nvidia/src/gpumodel/prefill.rs` | Fused IQ2_XXS prefill expert GEMM on f16 `m16n8k8` HMMA: it reads the raw GGUF bytes, so the f16 expansion (`dequant_f16_iq8`) and cuBLAS are skipped for experts with up to 256 tokens (`DSX_PREFILL_HMMA=0` opts out) |
| `iq1s_gemm_hmma75_t16`, `_t32`, `_t64` | `turing_custom.cuh`, `nvidia/src/gpumodel/prefill.rs` | The same fused prefill GEMM for IQ1_S experts (Maya-XS), the same tiles and `DSX_PREFILL_HMMA` guard: the 8 KB nibble codebook sits in shared memory and each pair of weights is one `PRMT`, one `HSUB2` and one `HFMA2`, `fma(g, d (2s + 1), +-d (2s + 1) / 8)`, within one f16 ulp of the dequantized value. **Not yet run on a GPU** (checked in host emulation and clang CUDA only), so treat it as unvalidated until `test_iq1s_gemm_hmma75_accuracy_edges_and_speed` passes on the box |
| `q6k_gemm_hmma75_{m16,m32}_{r64,r32,r16}` + `q6k_act_f16_75` | `turing_custom.cuh`, `nvidia/src/gpumodel.rs`, `nvidia/src/gpumodel/batch.rs` | Fused Q6 plane GEMM for a batched decode step of 4 to 32 streams, and for the verify passes of one stream (4 to 8 rows, see "Speculative verify on the fused Q6 GEMM" below): one f16 `m16n8k8` HMMA kernel reads each weight once for every stream, where `gemv_q6g4` / `gemv_q6s8` re-read the matrix once per tile of 8 streams. It covers q_a, q_b, kv, o_a (grouped), o_b, the shared expert and the head. Weights are decoded in registers to the f16 product `(code - 32) * sc` (exact below 2048, within 2^-12 relative above), the f16 `d` of each 256 weights is applied in fp32, and the activations go through an f32 to f16 pre-pass scaled per token by an exact power of two, so nothing can overflow f16 (nrms about 3e-4 against the exact decode in host emulation, which sums the HMMA products more exactly than the hardware does). It rounds x to f16, so a batched step of 4 or more streams is no longer bit-identical to `step` (nor to a step of fewer streams); its own rows stay identical in any such step, and `DSX_Q6K_HMMA=0` restores the old parity. `ptxas`: 72 to 140 registers, 0 bytes of stack and spills. `DSX_Q6K_HMMA=0` keeps the old kernels (the A/B baseline), `DSX_Q6K_HMMA=1` or `DSX_Q6K_HMMA_MIN_M=n` lowers the stream count from which it runs (default 4), `DSX_Q6K_HMMA_BN=16\|32\|64` forces the rows per block. It has run on 2x RTX 2080 Ti: 0 spills in `ptxas` again after the Wave 4B merge, a batched step of 4 to 32 streams on Maya-XS 11 to 41% faster than the old kernels (+11 / +28 / +41 / +38% at B = 4 / 8 / 16 / 32, from the Wave 4B verification), and 31 to 34 thousand verify-pass launches in the 128-token DSpark runs below, none of them falling back to the old kernels. The host emulation is `nvidia/tools/q6k_hmma75_host_emu.sh` |
| `q8a_dot` (the `gemv_q8r*` family) | `dsx.cu` | Coalesced Q8_0 dot: a warp walks 128-element segments with fully coalesced weight and activation loads (452 to 543 GB/s across shapes, about 88% of the 616 GB/s GDDR6 peak at best; on 5120 x 5120 it reads 486 GB/s against 455 GB/s for the old kernel, +7%) |
| `argmax_f32`, `hc_add_post_rows` | `dsx.cu` | Device-side greedy argmax for decode (`step_argmax`, 8-byte readback) and a row-batched hyper-connection post-add for continuous batching |

`sm75.cuh` holds the shared helpers (`ldmatrix`, int8 and f16 MMA wrappers) and keeps the dp4a fallback for sm_70.

### Broadwell AVX2 CPU path

- `nvidia/src/cpu/qdot.rs`: AVX2 quantized dot kernels with L1-resident sign-mask tables for the IQ2 grids, and a BMI2 fast-path check.
- `nvidia/src/cpu/pool.rs`: a topology-aware expert pool.
  It reads physical-core sibling groups from sysfs and places one worker per physical core on large servers (tested layout: 20C/40T Xeon E5-2698 v4).
  Two physical cores are kept for GPU issue and the coordinator, two more for Engram and tiering helpers.
  The original 12700K reference layout is used only when exactly CPUs `0..20` are allowed.
  `DSX_POOL_SMT=1` also runs a worker on the SMT sibling of each pool core (36 workers on the 20C/40T Xeon), and `DSX_POOL_JOIN=1` lets the calling thread run expert work when it is pinned alone outside the pool.
- `rows_iq2_xxs_asm` in `qdot.rs`: a spill-free inline-asm IQ2_XXS kernel for Haswell and Broadwell AVX2 CPUs, 1 to 4 tokens, bit-exact against the default kernel.
  In the `cpubench` pool test (T = 1, reading from RAM) 36 threads read 36.5 GB/s, against 29.5 GB/s with the previous kernel.
- `rows_iq1_s_asm` and `rows_iq1_s_v2` in `qdot.rs` (IQ1_S, the Maya-XS expert format): an inline-asm kernel for Haswell and Broadwell AVX2 CPUs (1 to 4 tokens) and an intrinsics kernel for 1 to 8 tokens (every other case).
  Both decode the 8 sub-blocks of a 256-weight block at once in ymm (indices, scales, shift signs) and add the +-1/8 shift term with one `madd` per token instead of a scalar loop, so each 32 weights cost 13 decode instructions plus 5 per token in the asm block, which touches no stack (the block loop around it still reloads a few loop variables per 256 weights).
  They are bit-identical to the reference kernel `rows_iq1_s` in the unit tests (run under x86 emulation, so no speed was measured there); `cpubench ab iq1s` is the interleaved speed A/B.
  `DSX_IQ1S_REF=1` pins the reference kernel, `DSX_CPU_IQ1S=auto|ref|v2|asm|t1` picks any of them.
- `rows_iq1_s_t1` (`DSX_CPU_IQ1S=t1`, opt-in, one token only, the asm kernel for 2 to 4 tokens): the same arithmetic as `rows_iq1_s_asm::<1>`, bit for bit, with the block epilogue and the +-1/8 shift term inside the asm block and the next chunk of weights software-prefetched.
  llvm-mca's Broadwell model puts the compiled `rows_iq1_s_asm::<1>` at 238 uops per 256 weights (3.97 per cycle, so it is bound by the 4-wide issue, not by a load port or by registers) and `rows_iq1_s_t1` at 212, 60.2 against 53.7 cycles per block.
  That is a model, and the prefetch is not in it.
  Timed on the rig with `CPUB_IQ1S_OLD=asm CPUB_IQ1S_NEW=t1 cpubench ab iq1s` (interleaved), `t1` read 9% faster in cache and 8% / 11% faster with the 18 / 20 thread pool, but only 3% faster at 36 threads (26.9 to 27.7 GB/s), where DRAM is the limit.
  End to end at B = 32 on Maya-XS both kernels gave 98.9 tok/s (mean over both run orders), so `auto` keeps `asm` and `t1` stays opt-in.
- `rows_iq1_s_r2` and the 2-bit shadow (`nvidia/src/cpu/iq1s_shadow.rs`, `DSX_IQ1S_REPACK=0|1|auto`, default `auto`): every IQ1_S weight is `d (2 s + 1) (g + delta)` with g in {-1, 0, +1}, so the codebook can be unpacked once at start-up into 2 bits per weight with no lookup at run time.
  The R2 block is 74 bytes per 256 weights (fp16 d, 8 meta bytes, 64 code bytes) against 50, and a start-up pass copies the experts the CPU computes (the ones no GPU holds, hottest first) into one 2 MiB-aligned huge-page buffer next to the pinned arena, which stays as it is.
  The kernel turns a plane of codes into weight bytes `15 + (2 s + 1) g` with one `vpshufb`, multiplies with the int8 activations by `vpmaddubsw`, sums four sub-blocks as i16 and removes the bias with an exact per-lane `-15 * sum(x)`, so every output is bit-identical to `rows_iq1_s` (unit tests under x86 emulation, plus end to end through `CpuMoe`).
  llvm-mca's Broadwell model: 25.1 cycles and 100 uops per block at one token against 60.1 / 238 for `rows_iq1_s_asm` and 53.6 / 212 for `rows_iq1_s_t1`, and 65 against 101 cycles at four tokens, 115 against 183 at eight.
  That is a model; `cpubench ab iq1s-r2` (try `CPUB_THREADS_LIST=1,18,20,36`) is the interleaved A/B on the rig, and it prints ms per call and GB/s of IQ1_S bytes for both sides.
  Measured, bit-identical outputs checked first: in cache on one thread the new kernel is 2.01x at one token (0.029 to 0.015 ms per 64 rows), 1.70x at two, 1.50x at four and 1.54x at eight, so the model's 2.39x at one token was optimistic.
  Streamed from RAM with 18 to 36 threads it is 1.16 to 1.50x (one thread: 2.09x at one token, 1.28x at eight): at 36 threads 26.6 to 32.6 GB/s of IQ1_S bytes at one token (1.23x), 1.39x at two, 1.44x at four and 1.42x at eight; at 18 threads 1.34x, 1.33x, 1.40x, 1.16x.
  At 36 threads and one token the new side already reads 48.2 GB/s of its own larger blocks out of the 55 GB/s DRAM ceiling, so more compute savings cannot show up there.
  The shadow costs 1.48x the IQ1_S bytes of the experts it covers: 95.1 GB for all 10,349 CPU experts of Maya-XS, built in 8.4 to 8.6 s, 100% in 2 MiB pages.
  It takes at most `tier::ram_headroom()` (MemAvailable and the memory cgroup, less their reserves: 16 GiB and 4 GiB) and `DSX_IQ1S_REPACK_MAX_GB`, shadowing the hottest experts first, and logs `iq1s repack: N/M CPU experts -> X GB in Ys, 2 MiB pages Z%`.
  Experts without an entry (an expert an adaptive store hands back later, one tiering moved into the arena, a file-backed one) run the IQ1_S kernels, which give the same bits.
  A pinned IQ1_S kernel (`DSX_IQ1S_REF`, `DSX_CPU_IQ1S`) turns it off, and `DSX_IQ1S_REPACK=0` allocates nothing.

### Hybrid Dense-TP2 (`DSX_DENSE_TP2=1`)

`nvidia/src/gpumodel/tp2.rs` splits the bandwidth-heavy dense sub-layers across both GPUs on single-token decode steps while keeping whole-expert placement unchanged.
Attention is split by heads and groups with one mapped-host all-reduce per layer (about 18 us p50 on 2x 2080 Ti).
The shared expert is split by rows and columns and adds its partial straight into the existing handoff, with no extra sync.
It is opt-in because it costs about 4 GB on GPU1, which pushes some experts to the CPU: on Maya-S IQ2_XXS it was 7% slower at B=1 (18.51 against 19.98 tok/s) before Milestone 2, so measure it on your own model.
After the Milestone 2 reserve tightening (51 more experts stay on GPU1) and with the SMT pool it was 5.5% faster at B=1 (34.18 against 32.41 tok/s, see below).

### Continuous batching (`dsx-server --parallel N`, N = 2 to 32)

`nvidia/src/gpumodel/batch.rs` and `nvidia/src/server/batch_sched.rs`:

- Each request owns a KV slot (about 74 MB on the device per 16K-context slot, 58 MB of it packed, so about 2.4 GB for 32) and slot swaps are O(1) pointer swaps.
  The slots are reserved on GPU0 before the experts are placed, so every slot costs resident experts.
  `KvSlot::estimate_bytes` counts every buffer as `cuMemAlloc` rounds it (above 1 MiB to a multiple of 2 MiB), so the reserve matches the device; the packed sum was 24.5% low at 32 slots (1913.7 against 2382.4 MB).
  On the rig 32 slots took 2380.3 MB against an estimate of 2383.3 MB (-0.1%).
  The engines log the KV slots' device bytes against the estimate (a warning beyond 2%; runs of the same 32 slots differ by about 0.7%) and, once everything is allocated, the free VRAM of every GPU in CUDA's count.
  That count is about 497 MiB per 2080 Ti below `nvidia-smi`'s 22528 MiB total, memory the driver keeps, so "22528 minus used" overstates the free VRAM by that much.
- The VRAM left free after the experts is `--main-gb` / `--aux-gb` (negative: free memory minus that), now -0.85 and -0.45 for `bench-batch` and for `dsx-server` with `--parallel` above 1 (the single-stream engine and every other command keep -1.5 and -1.0).
  `DSX_VRAM_HEADROOM_MB=<main>[,<aux>]` overrides both flags, `1431,954` being the old values.
  The new values are derived from the stage 2 peaks (733 and 1063 MiB free at 32 slots with the old ones, in CUDA's count) and predicted about 480 to 560 MiB free on the main GPU and 460 to 540 MiB on the aux GPU at 32 slots.
  Measured on Maya-XS at 32 slots: 538 and 503 MiB free (both inside the prediction), a peak `nvidia-smi` use of 21478 and 21496 of 22528 MiB, and no out-of-memory in 5 of 5 runs.
  A GPU below 256 MiB free still gets a warning.
  The larger KV reserve (2.43 GB at 32 slots, 74.5 MB per slot) is repaid by the lower headroom: 4757 experts stay resident (1675 on the main GPU, 3082 on the aux GPU) against 4654 before, 103 more.
  That did not move throughput: divergent streams at B = 8 / 16 / 32 gave 74.9 / 88.2 / 98.9 tok/s against 76.4 / 84.2 / 104.8 before, which is parity within the 5% a second run of an A/B pair loses, since 103 experts are about 1% of the CPU's expert reads and the CPU pool is 92 to 95% busy at B = 32.
- Dense GEMMs read the weights once for all B streams up to B = 8, and once per tile of 8 streams beyond that.
  The kernels hold 8 per-token accumulators in registers (`handoff::MAXT`), so a larger batch runs in tiles of 8 rows (`GpuModel::for_token_tiles`).
  Every row is the same dot by the same kernel in any tile, so a row does not depend on where the tiles fall.
- Per-stream attention reads each stream's own slot buffers directly, one stream after another.
- Routed and shared MoE run across GPU0, GPU1 and the CPU pool for all rows at once.
  The GPUs' resident experts also run in tiles of 8 tokens (`GpuExperts::run_device_fast`), the CPU's in tiles of 8 per expert (`qdot::dot_rows_sel`), so an expert that more than 8 streams picked is read once per tile.
- The exchange with the CPU worker holds 32 tokens (`handoff::MAX_BATCH`, `XCH_MAX_BATCH` in `dsx.cu`; a unit test compares them).
  It is 8 MiB of pinned memory (sized for dims up to 7168; 6 MB of it is used at dim 5120).
- The buffers for more than 8 rows (the router's result rows, the shared expert's rows, each GPU's expert staging, the step scratch) are allocated only by the batch engine, and sized by its `--parallel`.
  A single-stream engine allocates what it always did, and `--parallel` up to 8 reserves the same 16 MiB of GPU0 VRAM beyond the KV slots as before, so B = 1, 4 and 8 place their experts as before.
- Admission (`DramBudgetConfig::for_slots`) holds a step's predicted CPU expert reads to a time budget that grows with `--parallel`, about 120 ms for up to 4 slots, 175 ms at 8, 320 ms at 16 and 490 ms at 32 on the priors.
  `DSX_ADMISSION_SLO_MS` sets it directly, and real overload still throttles below `--parallel`.
- Status: type-checked on a host without CUDA, with the exchange layout, tiling and admission tests run there.
  The `qdot.rs` test that tokens beyond 8 are tiled bit-identically also ran there, on the Broadwell AVX2 kernels under qemu (speed was not measured).
  The `moe.rs` 32-token test has not run, `dsx.cu` has not been compiled, and nothing above B = 8 has run on a GPU.
  The B = 1, 4 and 8 paths must be re-measured for bit-exactness and latency before this merges.
  Not done: batching the per-stream attention launches (about 200 per stream per step) and an 8-token-tile-free IMMA kernel for the dense GEMMs.
- Engram rows are gathered by an asynchronous helper (`RowGather`) while layer 0 runs.
- The hyper-connection mixes use 8 split partial dots (`HC_SPLITS = 8`), reduced in the single-token decode order, so row `i` of a batch is bit-identical to the single-token step of the same stream.

### PCIe expert streaming (`DSX_PCIE_OFFLOAD=0|gpu1|both`, default `gpu1`)

`nvidia/src/gpumodel/pcie_offload.rs` (GPU lanes), `pcie_plan.rs` (planning, pure) and a hook in the CPU worker (`handoff.rs`).

- During a batched step the Broadwell pool reads the RAM-resident experts of every layer, DRAM-bound at about 26 GB/s, while both GPUs are mostly idle.
  Each GPU has its own PCIe link, and a probe that streamed from the same pinned memory measured 25.9 GB/s for the pool alone, 25.4 + 11.0 + 11.0 GB/s with both links streaming (the pool lost 2%).
  So a share of each layer's CPU experts is DMA'd to a GPU, computed there and added to the CPU's sum.
- Only batched decode steps stream (the main GPU's host side flags them in the exchange like `DSX_DEFER`'s flag), so B=1 and the verify passes of one stream (MTP, DSpark) are untouched.
  A streamed expert goes through the GPU kernels where the CPU's kernels would have run it, and which experts stream depends on what the other rows of the step picked, so a row's last bits depend on its batch.
  Runs that compare B=1 with B>=2 or batch compositions bit for bit need `DSX_PCIE_OFFLOAD=0`, like `DSX_DEFER`.
- Per layer the CPU worker picks the experts routed to the most tokens (a streamed expert costs the same link time whatever its token count), `DSX_PCIE_FRAC` of them (default 0.15 with `gpu1`, 0.45 with `both`, split between the lanes alternately), and posts them to the lanes.
  Nothing is streamed for fewer than `DSX_PCIE_MIN_TOKENS` rows (default 2, so B=1 is untouched) or fewer than `DSX_PCIE_MIN_EXPERTS` CPU experts in the layer (default 3), and one lane takes at most `DSX_PCIE_MAX_PER_GPU` per half of a handoff (default 12).
- A lane has its own `Gpu` handle on the device, so it never touches the model's streams.
  The DMA copies raw GGUF bytes from the arena into one of two staging buffers while the compute stream repacks the previous one (`repack_expert`, about a ninth of the DMA time) and runs the resident store's own `moe_gu_fast` / `moe_down_fast` kernels on one of two repacked slots.
  The slots are table entries `(layer, slot)` of a store built by `GpuExperts::build_stream`, and the picks are renamed to the slot id, so a streamed expert is the same bytes through the same kernels as a resident one.
- The sums come back through a pinned mailbox and a `cuStreamWriteValue32` flag, and the CPU worker adds them to its own `y` before it raises the CPU flag.
  GPU0's stream, `combine_experts`, the exchange flags and DSX_DEFER's deferred slots are unchanged.
  Under `DSX_DEFER=R` a handoff's two halves (picks ranked below R, and the rest added a layer late) each stream their own experts into their own sum, so every pick is computed exactly once.
- A lane that fails (no VRAM, a missing kernel, an expert outside the arena) switches streaming off and the CPU computes that layer's streamed experts itself; a lane that has not answered after 20 s aborts the process like the pool's workers do.
  `DSX_PCIE_OFFLOAD=0` allocates nothing and starts no thread.
- Each lane takes 54.5 MB of VRAM at dim 5120 with IQ1_S (estimate 53.4 MB) and 60.8 MB with IQ2_XXS (estimate 59.6 MB): two raw buffers, two repacked slots and the one-call scratch of the fast kernels.
  The engine logs the estimate against the measured bytes at start, and with `both` `BatchScratch::reserve_bytes` reserves the main GPU's lane before the experts are placed.
  The aux GPU's lane is taken from its headroom.
  A `gpu1` lane cost 2 resident experts on the main GPU and 6 on the aux GPU (Maya-XS), and `both` 7 and 8.
- Two deadlocks that the unit tests could not see were found on the rig and fixed.
  The lane shares the GPU's primary context with the engine, whose streams sit in `cuStreamWaitValue32` for the CPU worker, while the worker waits for the lane.
  A first use inside the driver (a lazily loaded kernel, pageable copy staging) cannot finish behind such a wait, so `Streamer::new` runs a throw-away job per streamed type pair at startup.
  And a `cuModuleGetFunction` per job on the main GPU's lane blocked on the driver lock that the engine's `cuLaunchKernel` held, so the lane resolves its repack kernel once.
  The regression test is `a_lane_runs_while_another_stream_waits_for_the_host`.
- `DSX_BATCH_PROF=1` adds the experts streamed, their picks and layers, the lane results the CPU had to recompute and the time the CPU waited for the lanes.
- Measured on 2x RTX 2080 Ti with the DRAM at 55 GB/s, on divergent prompts of 64 tokens each, with 0 lane fallbacks in every step.
  A lane moves 7.3 to 7.5 GB/s of expert bytes end to end (62 to 64% of the 11.7 GB/s the link carries alone), and about 5.9 GB/s while the pool reads the same DRAM (1.2 ms per IQ1_S expert, 1.7 ms per IQ2_XXS expert).
  So the lane, not the CPU, sets the step time once it is given more than about a sixth of the experts, and the first default share of 0.30 was a net loss against `DSX_PCIE_OFFLOAD=0`: -4.4 / -21.7 / -28.1% at B = 8 / 16 / 32 on Maya-XS and -23.5 / -35.3 / -32.3% on Maya-S.
  `gpu1` with `DSX_PCIE_FRAC=0.15` is the share that won, and it is the default: Maya-XS 71.8 tok/s at B = 8 (+14.8%) and 105.2 at B = 32 (+7.5%) against 62.6 and 97.9 with streaming off (the mean of two controls that were 2 to 7% apart), and -2.0% at B = 16, which is inside that spread.
  On Maya-S the same share gave +6.6 / +1.3 / +2.9% at B = 8 / 16 / 32, because its CPU pool stays 95% busy and the lane costs 1.7 ms per expert.
  `both` lost at B = 32 at every share tried (0.25: -4.1%, 0.35: -6.4%, 0.45: -20.9%) because the main GPU already carries the dense Q6 GEMMs there, so it stays opt-in.
  With one prompt on every stream (`DSX_BENCH_SAME=1`) a layer almost never has 3 CPU experts to give, the lanes got 0 experts per step, and B = 32 stayed at the Wave 4C 204 tok/s.
  Each share was run once, so read a gain under about 5% as noise.
  The balanced share falls with B (about 0.26 at B = 8 and 0.16 at B = 32, a first-order estimate from the lane-limited runs), so a share that depends on B was the follow-up.
- Wave 6B measured that follow-up at `--parallel 8`: 8 KV slots reserved (about 250 more resident experts than the 32-slot runs above), the warmed tier, `--streams 1,4,8 -n 64`, two interleaved rounds with the second reversed.
  The CPU then picks only 13 to 17% of the experts, and the lane is neutral at B <= 8.
  B = 8 aggregate tok/s: 79.0 with streaming off, 77.8 at 0.15, 77.8 at 0.22 and 68.6 at 0.28 (-13%).
  B = 4: 54.5 / 53.5 / 53.3 / 54.1.
  Raising `DSX_PCIE_MIN_EXPERTS` to 6, 8 or 10 (a lane round trip costs more than the CPU saves on a small set) did not separate from streaming off either (B = 8: 76.1 to 77.2 against 78.6, and 80.2 at `DSX_PCIE_FRAC=0.22` with 8), inside the 3 to 7% run to run spread.
  So there is no B-dependent share to ship for B <= 8, and the default stays.
  The +14.8% at B = 8 above belongs to the larger KV reserve, where far fewer experts are resident and the CPU is the wall.
- Status: `nvidia/tests/gpu_pcie_offload.rs` runs on both GPUs (6 of 6).
  A lane agrees with the resident store to 6.8e-8 normalised rms (bound 1e-4), and with the CPU kernels to 6.3e-3 (IQ1_S) and 2.9e-3 (IQ2_XXS), which is the int8-activation CPU path against the f16 GPU path.
  The planning logic (no pick lost or computed twice, with and without `DSX_DEFER`, against the real `split_picks`) has unit tests.

### Wave 6B: the B = 8 decode step on Maya-XS (`--parallel 8`)

- Profile (`nsys`, 8 KV slots reserved, 1,930 + 3,066 resident experts).
  With one prompt on every stream (the pure-GPU ceiling) a step is 68.1 ms and GPU0 is the wall: 52.9 ms of kernels, 77.9% busy, half of it the Q6 GEMMs (26.7 ms).
  With divergent prompts and a cold tier a step is 184 ms and the CPU pool is busy 89 to 93% of it; once the adaptive placement has settled the CPU picks 13 to 17% of the experts and a step is about 100 ms in the bench (about 120 ms under `nsys`, GPU0 busy 56% of it).
- The fused Q6 GEMM read 1.3 to 1.5 times the matrix from DRAM.
  The `hi` (32 B per row and pass) and `sc` (8 B) planes were loaded with the evict-first `ldcs` hint, so every pass fetched a whole 32 B sector again (`ncu`: 51.4 MB read at r32 and 44.5 MB at r16 for the 34.4 MB `q_b`, DRAM at 90% of peak at r32).
  They now take the normal cache path and only `lo` streams: 36.7 MB read (1.07 times), a cache hint on read-only loads with no change to the arithmetic (the Q6 accuracy and identical-token tests pass; no old-versus-new bit diff was run), and 5 to 35% faster per matrix (isolated test at 8 streams, same rows per block: head 3.3 to 2.6 ms, o_a 140 to 91 us, q_b 118 to 98 us, o_b -7%, kv and q_a -5 to -7%).
  A prefetch two passes deep on top of that did not help the large matrices and was dropped.
  What is left is no longer DRAM-bound (61 to 66% of the peak) and has no warp eligible in 65 to 80% of the cycles; the stall reasons (long scoreboard, MIO throttle, barrier, read on the prefetch variant that was not kept) have no single cause.
- `idx_q_b`, the indexer's query projection, was the one Q6 matrix still run per stream in a batched step: 64 `gemv_q6g4` launches per step at B = 8 (8 streams x 8 indexer layers, 1.34 ms).
  The layer loop now runs it as one fused GEMM per indexer layer over all rows, with the rope and the fp4 round trip once over all rows too (`rope_pos` and `fake_fp4` do the arithmetic of the per-stream kernels): 160 fewer GPU0 launches per step.
  Its rows see f16 activations like the other batched Q6 matrices, so a batched run is no longer token-identical to the previous tree at every position: on the confident nothink prompt (one prompt on every stream, adaptation off) stream 0 matched for 30 of 32 tokens at B = 4 and B = 8, and a near-tie flipped at token 31.
- `q6k_auto_bn`: up to 8 rows of x the host runs r32 from 8192 matrix rows and r16 below, the fastest of the three on all seven shapes in one run each (head 2.25 ms against 2.61 ms at r64; every other shape is ahead of the runner-up by under 4 us, from one run each).
  It was measured at 8 rows of x; 4 to 7 rows and the verify passes of one stream run the same m16 kernels and were not measured separately.
- Same day on Maya-XS, 8 KV slots, the warmed tier, base / new / new / base with 90 s cool-downs (two values per cell, aggregate tok/s unless noted):

| | a49afb8 | Wave 6B |
|---|---|---|
| B = 1, `-n 64` | 31.6 / 31.4 | 31.5 / 31.4 |
| B = 4 divergent, `-n 64` | 55.5 / 55.1 (13.8 per stream) | 57.9 / 57.1 (14.4) |
| B = 8 divergent, `-n 64` | 79.1 / 76.3 (9.7 per stream) | 88.9 / 81.8 (10.7) |
| B = 8 one prompt on every stream, `-n 32`, offload off | 114.8 / 114.0 (14.3 per stream) | 128.3 / 130.1 (16.2) |
| `dsx-server --parallel 8`, 8 concurrent Rust requests, median decode step at B = 8 | 84.7 / 84.7 ms | 78.3 / 77.1 ms |
| the same run, aggregate tok/s with prefill and tail | 52.3 / 52.0 | 53.4 / 51.8 |
| the same run, median per-stream decode tok/s | 10.7 / 10.7 | 10.9 / 11.3 |

- A step of the Wave 6B tree at B = 8 on GPU0 (`nsys`, steady state): kernel time 69.3 to 61.5 ms, 2,497 to 2,337 kernels, the Q6 GEMMs 26.7 to 21.1 ms.
- Leads this profile measured and this wave did not take.
  The IQ1_S fast MoE kernels (`moe_gu_fast`, `moe_down_fast`: 20 ms of the 61 ms of GPU0 kernel time per step, 25 ms on GPU1) reach 117 to 147 GB/s in isolation, 25 to 30% of what the card streams elsewhere.
  `ncu` puts them at 24.5% of the DRAM peak with `lg_throttle` the first stall (many 2 to 16 byte loads per thread, 162 registers, 31% achieved occupancy), so wider loads in the repacked layout are the next step.
  Batched attention is 6 ms per step, and `engram_kv` (`gemv_q8_imma75`, 2 calls) 1 ms.
- PCIe streaming has no B-dependent share to gain at B <= 8 (see the sweep above).

### Wave 6A on Wave 6B: the IQ1_S R2 shadow end to end (Maya-XS, `--parallel 8`)

- One binary (the merged tree), 8 KV slots, the warmed tier restored before and after every run, `--streams 1,4,8 -n 64`, `DSX_PCIE_OFFLOAD=0`, in the order `DSX_IQ1S_REPACK=0` / `auto` / `auto` / `0` with 90 s cool-downs, and a 36-thread DRAM read of 55.1 to 55.2 GB/s before every run.
  Two values per cell, in run order:

| | `DSX_IQ1S_REPACK=0` | `auto` | change |
|---|---|---|---|
| B = 1, aggregate tok/s | 30.4 / 30.7 | 30.9 / 31.0 | +1.3% |
| B = 4 divergent, aggregate tok/s | 59.3 / 58.8 (14.8 / 14.7 per stream) | 62.4 / 62.8 (15.6 / 15.7) | +6.0% |
| B = 8 divergent, aggregate tok/s | 80.7 / 79.0 (10.1 / 9.9) | 90.9 / 82.8 (11.4 / 10.4) | +8.8% |
| B = 4, median step of the last 32 steps | 62.5 / 63.1 ms | 60.6 / 61.4 ms | +3.1% tok/s |
| B = 8, median step of the last 32 steps | 88.5 / 85.5 ms | 83.2 / 83.0 ms | +4.7% tok/s |
| B = 4, CPU busy per step (median of the last 32) | 33.4 / 36.2 ms | 28.5 / 24.2 ms | -24% |
| B = 8, CPU busy per step (median of the last 32) | 61.6 / 57.0 ms | 50.8 / 49.2 ms | -16% |
| B = 8 one prompt on every stream, `-n 32`, aggregate tok/s (off first, `auto` second) | 127.1 | 133.6 | +5.1% |
| the same run, CPU busy per step | 21.6 ms | 16.4 ms | -24% |

- The 64-step totals include the cold first steps and are the noisy figure: the two `auto` runs differ by 9.9% at B = 8 (90.9 and 82.8) and the two `0` runs by 2.1%.
  The steady state (the last 32 steps) is tighter, with the two `auto` medians 0.2% apart at B = 8 (83.2 and 83.0 ms) and the two `0` medians 3.5% apart, and it gains about half as much as the totals.
  `auto` was ahead in each pair on both measures: by 5.2% and 6.8% at B = 4 and 12.7% and 4.8% at B = 8 in the totals.
  CPU busy time fell 16 to 24% but the step shortened by 3 to 5%, so the step is no longer limited by the CPU pool alone; this run was not profiled (in the Wave 6B profile GPU0 was the other wall).
  B = 1 moved +1.7% and +0.9% in the two pairs, small and in the same direction both times; the B = 1 path logs no per-step lines, so it has no steady-state figure.
  Each pair is one run per side, and the shared-prompt B = 8 row is a single pair.
- The shadow's cost, from `iq1s repack: 10349/10349 CPU experts -> 95.1 GB in 8.6s, 2 MiB pages 100% (memory headroom 136 GB, cap 136 GB)`: 8.4 to 8.6 s at start-up, next to a 109.7 GB host buffer, and `MemAvailable` (sampled every 5 s from the second shadow run on) fell to 53 GiB of 251 GiB at its lowest.
  By design it shadows only the hottest experts that fit in `tier::ram_headroom()`, so a box with less memory gets a partial shadow, not an out-of-memory.
  `dsx-server --parallel 8` was ready after 86 s.
  `auto` stays the default: ahead in every pair, up to 8.6 s of start-up, and it turns itself off on cores the kernel was not written for.
- PCIe streaming on top, one run (the fifth, covering 10,356 experts) with `DSX_PCIE_OFFLOAD=gpu1` (share 0.15) and the shadow: B = 1 31.7, B = 4 60.8, B = 8 83.8 tok/s against 31.0, 62.6 and 86.9 with it off, so 2.4% higher at B = 1 and 2.9% and 3.5% lower at B = 4 and B = 8 in the totals, while its steady median step at B = 8 is 80.5 ms against 83.1 ms, about 3% shorter.
  The two measures disagree and there is one run, so this is inconclusive; Wave 6B found no gain from the lane at 8 KV slots (see the sweep above) and it stays off here.
- `dsx-server --parallel 8`, 8 concurrent Rust requests, `max_tokens` 128, shadow on, offload off: 8 of 8 HTTP 200 and each answer contains a Rust `fn` (a check on the text).
  Median decode step at B = 8 76.4 ms from 16 steps (the Wave 6B tree measured 77.1 and 78.3 ms, so 0.9 to 2.4% less, one run), median per-stream decode 11.6 tok/s (8.7 to 13.3), median time to first token 2.5 s (p95 4.7 s).
  Aggregate 56.8 tok/s with prefill and tail, over 667 tokens because some answers stopped before 128, so it does not compare with the Wave 6B rows.

### Wave 7 (7A + 7B): the IQ1_S decode tile and the B = 8 step on Maya-XS (`--parallel 8`)

- Wave 7A takes the lead the Wave 6B profile left open, the IQ1_S fast MoE kernels (`moe_gu_fast`, `moe_down_fast` and their `32` variants for B = 16 and 32).
  Their tile looked up the 8 KB `iq1s_grid4` table with 64 scattered 32-bit `__ldg` gathers per x-block and matrix pair, so the loads went through L1.
  The table is now copied once per block into shared memory and the gathers are shared-memory reads.
  The repacked layout is untouched, so the VRAM change is 0 B, and every output is bit-identical to the previous tile.
- Isolated on an RTX 2080 Ti (`sm_75`, `nvcc 13.5`), `test_iq1s_moe_fast_speed_and_parity`, `9cb6494` against Wave 7A (`31a5e41`), time per call and the bytes of weights read per second:

| kernel | `9cb6494` | Wave 7A |
|---|---|---|
| `moe_gu_fast`, B = 1 / 4 / 8 | 211 / 454 / 523 us (131 / 142 / 141 GB/s) | 126.5 / 261 / 298.5 us (219 / 247 / 247 GB/s) |
| `moe_down_fast`, B = 1 / 4 / 8 | 115.6 / 253 / 295 us (120 / 127 / 125 GB/s) | 74.3 / 153 / 182 us (186 / 210 / 203 GB/s) |
| `moe_gu_fast32`, B = 16 / 32 | 1030 / 1588 us (72 / 46 GB/s) | 558 / 946 us (132 / 78 GB/s) |
| `moe_down_fast32`, B = 16 / 32 | 603 / 903 us (61 / 41 GB/s) | 404 / 613 us (91 / 60 GB/s) |

  The throughput of `moe_gu_fast` and `moe_gu_fast32` is up 67 to 85%, and that of `moe_down_fast` and `moe_down_fast32` 47 to 65%.
- Wave 7B cuts launches at B = 8.
  `hc_pre_norm_rows` runs `hc_pre` and the following `rmsnorm` of every row in one launch (bit-identical to the pair, for rows up to 8192 wide), and the f16 copy of an activation that two fused Q6 GEMMs read (q_a and kv on x, q_b and idx_q_b on qr) is converted once.
  GPU0 launches per step fell from 2,337 to 2,208, 129 fewer (`nsys` over a 48-step B = 8 divergent run).
  `DSX_BATCH_FUSE=0` keeps the merged launches apart for an exact A/B, and `DSX_BATCH_FUSE=1` is the default.
- `sparse_attn_tile75_batch` spilled 100 B at 80 registers and 3 blocks per SM; with `#pragma unroll 1` on its two row loops the spill is 8 B at the same 80 registers and 3 blocks per SM.
  Isolated at B = 8 over 16 cycled KV layers: 127.9 to 122.5 us (-4.2%).
  A variant with no spill at 2 blocks per SM was rejected at 135.3 us.
  In the `nsys` run the kernel's time per step fell from 4.50 to 3.93 ms; that is the kernel's share of the step, not the step.
- Counterbalanced on Maya-XS (`IQ1_S`, 8 KV slots, `DSX_IQ1S_REPACK=auto`, `DSX_PCIE_OFFLOAD=0`, the tier restored before and after every leg, DRAM at 50 GB/s or more before every leg), aggregate tok/s:

| | `9cb6494` | 7A | 7A + 7B | 7A + 7B against `9cb6494` |
|---|---|---|---|---|
| B = 1 | 31.0 | 32.5 | 32.5 | +4.8% |
| B = 4 divergent | 58.9 | 64.5 | 64.9 | +10.2% |
| B = 8 one prompt on every stream (`DSX_BENCH_SAME=1`) | 133.8 | 138.5 | 139.0 | +3.9% |
| `dsx-server --parallel 8`, 8 concurrent coding requests, `max_tokens` 128, 8 of 8 HTTP 200 | 56.3 | 59.2 | 59.2 | +5.2% |
| B = 8 divergent | 88.7 | 87.4 | 85.5 | not resolved |

- Wave 7A carries the end-to-end gain.
  Wave 7B on top of 7A is equal within noise at B = 1, B = 4 and `--parallel 8` (32.5 against 32.5, 64.9 against 64.5, 59.2 against 59.2), and at B = 8 with one prompt on every stream it is 139.0 (4 legs) against 138.5 (2 legs), with `DSX_BATCH_FUSE=0` at 137.6.
  What 7B adds that was measured is the 129 launches and the attention kernel time above, not a wall-clock gain.
- B = 8 divergent did not improve and is not resolved.
  The three trees read 88.7, 87.4 and 85.5 tok/s, inside a run to run spread of 6 to 10 tok/s, and the sign flipped between legs.
  A profile of the post-7A tree (`nsys`) explains why the GPU gain does not show there: `moe_gu_fast` plus `moe_down_fast` fell from 18.9 to about 10.8 ms per step, so the step is now bounded by the CPU pool (busy 65.4 ms per step) and by idle gaps on GPU0 (35.84 ms per step).
- Status, on 2x RTX 2080 Ti: `cargo test -p dsx --lib` 184 of 184, `gpu_expert_fast` 7 of 7, `gpu_turing_custom` 12 of 12, `gpu_pcie_offload` 6 of 6.

### Wave 8 (8A + 8B): the start of a B >= 2 step and the B = 4 to 8 Q6 GEMM on Maya-XS (`--parallel 8`)

- Wave 8A starts from an `nsys` of the B = 8 step on `88eba8e`, which charged 10 ms of GPU0's idle to the host before the first layer and 8 ms more to layer 1's Engram rows.
  `decode_batch_step` began with `adapt_flush`, which blocks until every in-flight expert replacement landed (8 a step, about 0.8 ms each).
  It now commits the finished ones (`adapt_commit`) and lets the rest copy and repack on the side stream during the step, as the single-token step always did; `DSX_ADAPT_FLUSH=1` restores the wait.
  The Engram rows are 264-byte random reads of a 103 GB table that is not in the page cache, and layer 1 waited 7 to 10 ms for them.
  The gather now starts first, hashes every layer's rows up front and queues the page reads of all of them at once (`madvise` WILLNEED), and the tokens' embedding rows are queued the same way; `DSX_ROWGATHER_WILLNEED=0` turns it off.
  GPU1's 40-layer plan (about 2 ms of launches) is enqueued by the aux-enqueue helper thread, which now exists whenever aux GPUs do (it was Dense-TP2 only), and the step joins it on every exit path; `DSX_ASYNC_AUX_ENQUEUE=0` keeps it inline.
  `DSX_BATCH_PROF=1` also prints the host phases.
  A B >= 2 decode step now reaches its first layer 10 to 15 ms sooner.
- Wave 8B adds `q6k_gemm_hmma75_m8_r32` and `q6k_gemm_hmma75_m8_r16` for up to 8 rows of x.
  The m16 kernels spend their second token tile on zero tokens at B <= 8 and read only 64 B of `lo` per row and pass.
  The m8 kernels run one token tile (half the HMMAs, activation staging and accumulators) and 8 groups per pass: twice the weight bytes in flight per block, 128 B runs per row, half the barriers.
  They take the same groups per warp in the same order, so every row is bit-identical to the m16 kernel on the same rows in the host emulator; the old kernels are byte-identical in SASS, and VRAM and layout do not change.
  `ptxas` for `sm_75`: `m8_r16` 76 registers and 8,960 B of shared memory, `m8_r32` 92 registers and 13,312 B, no spills.
  `DSX_Q6K_B8_OPT=0|1` (default 1) picks the m16 or the m8 kernels in one binary, and `r64` keeps `m16`.
  The fused GEMM runs from 4 rows of x by default (`DSX_Q6K_HMMA_MIN_M`), so B = 1 does not use it.
- Isolated on an RTX 2080 Ti (`sm_75`, `nvcc 13.5`), `test_q6k_b8_suite_speed_and_parity`, weights cycled out of L2, time per call and the bytes of weights read per second, m16 against m8 at B = 8:

| shape | m16 | m8 | x |
|---|---|---|---|
| `kv` | 29.0 us (74 GB/s) | 17.6 us (122 GB/s) | 1.65 |
| `q_a` | 38.1 us (141 GB/s) | 24.5 us (219 GB/s) | 1.55 |
| `q_b` | 92.9 us (371 GB/s) | 75.3 us (457 GB/s) | 1.23 |
| `o_a` | 84.0 us (328 GB/s) | 58.4 us (472 GB/s) | 1.44 |
| `o_b` | 107.3 us (321 GB/s) | 77.4 us (444 GB/s) | 1.39 |
| `sh_gate`, `sh_up` | 47.5 us (204 GB/s) | 29.7 us (326 GB/s) | 1.60 |
| `sh_down` | 30.9 us (313 GB/s) | 21.7 us (447 GB/s) | 1.43 |
| `idx_q_b` | 22.4 us (385 GB/s) | 19.3 us (446 GB/s) | 1.16 |
| `head` (once a step) | 2,385 us (228 GB/s) | 1,547 us (351 GB/s) | 1.54 |

  Every one of the 12 shapes wins at B = 1, 4 and 8 (1.13 to 1.67 times), and the worst normalised rms of the m8 kernels against the exact decode is 4.73e-4.
  The production `bn` pick is within 3% of the best of r16 and r32 on every shape, so the dispatch thresholds did not change.
  The dense Q6 GEMMs of one decode step, simulated from the real shape mix, take 22.64 to 15.56 ms at B = 4 and 23.09 to 16.07 ms at B = 8 (7.01 ms, 30.4%).
- Counterbalanced on Maya-XS (`IQ1_S`, 8 KV slots, `DSX_IQ1S_REPACK=auto`, `DSX_PCIE_OFFLOAD=0`, the warmed tier restored before and after every leg, a 36-thread DRAM read of 55.1 to 55.2 GB/s before every leg, 90 s cool-downs, order A B B A), aggregate tok/s unless noted.
  Wave 8A against `88eba8e`, mean of two legs per cell:

| | `88eba8e` | Wave 8A | change |
|---|---|---|---|
| B = 1 | 32.5 | 32.5 | 0.0% |
| B = 4 divergent, `-n 64` | 63.3 | 71.1 | +12.3% |
| B = 8 divergent, `-n 64` | 94.7 | 102.9 | +8.6% |
| B = 8 one prompt on every stream (`DSX_BENCH_SAME=1`), `-n 32` | 140.2 | 152.2 | +8.5% |
| `dsx-server --parallel 8`, 8 concurrent Rust requests, `max_tokens` 128, median decode step at B = 8 | 66.0 / 67.8 ms | 58.8 / 59.0 ms | -12.0% |
| the same run, aggregate tok/s with prefill and tail | 60.4 / 56.1 | 64.5 / 61.6 | +8.3% |

  Wave 8B on Wave 8A, `DSX_Q6K_B8_OPT=0` against `1` in one binary on a later day, two legs per cell in run order:

| | Wave 8A (`OPT=0`) | Wave 8A + 8B (`OPT=1`) | change |
|---|---|---|---|
| B = 1 | 32.6 / 32.5 | 32.5 / 32.5 | 0.0% |
| B = 4 divergent, `-n 64` | 70.3 / 72.7 | 77.8 / 73.0 | +5.5% |
| B = 8 divergent, `-n 64` | 103.0 / 93.7 | 110.6 / 106.7 | +10.5% |
| B = 8 one prompt on every stream, `-n 32` | 151.8 / 151.8 | 165.3 / 169.1 | +10.2% |
| the same run, ms per step and per-stream tok/s | 52.7 ms, 18.97 | 47.8 ms, 20.90 | -9.3% |
| `dsx-server --parallel 8`, median decode step at B = 8 | 58.8 / 59.6 ms | 56.2 / 53.5 ms | -7.3% |
| the same run, aggregate tok/s with prefill and tail | 64.7 / 63.7 | 63.4 / 67.0 | +1.5% |

- The sizes chain: from `88eba8e` the two waves together are about +18% at B = 4 divergent, +20% at B = 8 divergent, +20% at B = 8 with one prompt on every stream and +10% on the server burst, with the server's median decode step at B = 8 from 66.9 to about 54.6 ms (arithmetic over the two sessions' ratios, not one run) and B = 1 unchanged.
- The B = 8 divergent legs spread by 4 to 9 tok/s inside one variant because the tier keeps adapting, so read the means.
  Wave 8B was ahead in every leg at B = 4 and B = 8 divergent, by 0.4% at the closest (73.0 against 72.7 at B = 4).
  The server's burst aggregate is within noise (63.7 to 64.7 against 63.4 to 67.0): it includes the prefill (median time to first token 2.5 s) and the tail, and the decode step is the cleaner figure.
  All 4 server legs: 8 of 8 HTTP 200, each answer a Rust `fn`, finish `stop` (one stream of one leg hit `length`).
- Token identity needs static placement (`DSX_ADAPT=0`).
  With it, stream 0's tokens are identical between `OPT=0` (twice) and `OPT=1` at B = 1 (32 and 64 tokens), B = 4 (32) and B = 8 (32).
  With live adaptation even the two `OPT=0` legs differ from each other (stream 0 matches 0 of 64 tokens between them at B = 8), so the divergent runs say nothing about identity.
  The bench prints stream 0 only and no logit dump was compared on the rig; the bit comparison is the host emulator's.
- Status, on 2x RTX 2080 Ti: `cargo test -p dsx --lib` 185 of 185, `dsx-core` 95 of 95, `gpu_turing_custom` 13 of 13, `gpu_expert_fast` 7 of 7, `gpu_pcie_offload` 6 of 6.

### Wave 9 (9A + 9B): the device picks the tokens and a `--parallel` burst prefills in one pass on Maya-XS (`--parallel 8`)

- Wave 9A takes two host costs off the end of a B >= 2 decode step.
  The host used to download B x 129,280 f32 logits (4.1 MB at B = 8), clone them per row and scan them.
  `sample_f32_batch` (`kernels/sample.cuh`, one 1024-thread block a stream) now reduces each stream's row on GPU0, and the host reads 8 bytes a stream.
  Greedy is the CPU argmax bit for bit (lowest id among equal logits, NaN never wins).
  A temperature stream with `top_p >= 1` is one categorical draw at the host's uniform from the sampler's distribution: the same distribution, not the same bits.
  A stream with a hesitation penalty, a stream with `top_p < 1` and a lone stream keep the host path.
  `DSX_GPU_SAMPLE=0` restores the old readback, and `DSX_GPU_SAMPLE=greedy` keeps the argmax only.
  `adapt_step` keeps the hottest candidates and the coldest residents as they stream by (`keep_best`) in place of two full sorts; `DSX_ADAPT_SELECT=0` restores the sorts, and the two pick the same sets up to ties in the scores.
- Isolated on an RTX 2080 Ti (`sm_75`, `nvcc 13.5`), `readback_latency`, per step:

| B | host: full logits, clone and scan | device: `sample_f32_batch` and the picks |
|---|---|---|
| 1 | 333 us (505 KB) | 34 us (8 B) |
| 4 | 1,249 us (2,020 KB) | 35 us (32 B) |
| 8 | 2,398 us (4,040 KB) | 40 us (64 B) |

  The host `after_pass` of a B = 8 step fell from 1.40 to 0.55 ms with `DSX_ADAPT_SELECT` (1.41 to 0.61 ms at B = 4).
  With static placement (`DSX_ADAPT=0`) the tokens of stream 0 are identical to the Milestone 8 binary's at B = 1, 4 and 8 (32 tokens each), with both knobs on and with both off.
  With live adaptation they differ between runs and between variants, as they did before.
- Wave 9B packs the prefill of a burst.
  Before it the batch engine prefilled one request per pass, so every pass streamed again the experts no GPU holds, and 8 short prompts cost about 8 times one prompt's streaming.
  `GpuModel::prefill_packed` runs one chunk of each of N >= 2 waiting sequences, each in its own KV slot, as one pass.
  Everything that does not depend on the sequence (embeddings, hyper-connection mixes, norms, router, shared and routed experts, Engram GEMM and gate, residuals) runs once over the flat rows.
  The attention half runs once per sequence on its own rows with its slot swapped in, so one sequence's window ring, compressed and indexer caches, positions and Engram history never meet another's.
  Sequences that end their prompt go last, so the decoder half works on one contiguous suffix, and the head runs on the last row of each finishing sequence only.
  A pass packs when 2 or more sequences sit in distinct slots, the rows total at most `min(chunk, decoder cone)`, the chunks that end a prompt have at most `DSX_PACKED_PREFILL_FIN_MAX` rows (default `window`, 128), and there is no verify, loop adapter, DSpark capture or image.
  Anything else prefills one chunk at a time as before, and `DSX_PACKED_PREFILL=0` keeps one sequence per pass.
  Every first token, packed or not, and every full-row stream of a decode step is sampled through one helper (`RealBatch::sample_row`).
- Parity.
  Packed prefill is not token-identical to serial prefill: its rounding differs with the shape of the pass, and a different chunk split of serial prefill does the same.
  `gpu_packed_prefill` first measures a floor in the same run: the same prompt prefilled serially in two chunk splits, no packing at all.
  That floor is a logits nrms of 0.29 to 0.47 and a KV nrms of 0.44 to 0.60, and its top-1 token differs on 2 of 4 prompts.
  The encoder layers see every position in both splits and the decoder half only the last chunk, and the rounding probably grows through the hard top-k routing of a 1.5-bit model (the mechanism was not isolated): the floor's window-ring nrms grows from exactly 0 at layer 0 through 7e-3 to 1e-2 at layer 1 and 2e-2 to 3e-2 at layer 2 to 0.34 to 0.49 at layer 39.
  Packed against serial is the same size as that floor and has no jump: averaged over the 40 layers the window ring's nrms is 0.19 packed (24 sequence comparisons a layer) against 0.25 for the floor (4 prompts a layer), and the packed mean is at or below the floor's at 39 of the 40 layers (all but layer 21).
  The single worst packed sequence does exceed the floor's worst, which comes from only 4 prompts, at 24 of the 39 layers from 1 on, by up to 1.7 times (layer 9), so beyond the first layers the test asks only for a bound of 0.8.
  At layers 0, 1 and 2 the worst packed ring is 0, 1.1e-2 and 2.9e-2 against a floor of 0, 1.05e-2 and 3.2e-2.
  These per-layer figures are from a third run with `DSX_TEST_LAYERS=1`, which prints every layer, under the same default environment.
  Results on 2x RTX 2080 Ti, Maya-XS, two runs with identical nrms; the wall times are the second run's, and the first, with a cold page cache, was up to 1.8 times slower on 8 sequences:

| scenario | logits nrms | KV nrms | top-1 agrees | packed / serial |
|---|---|---|---|---|
| serial re-chunking floor, 4 prompts | 0.29 to 0.47 | 0.44 to 0.60 | 2 of 4 | |
| 2 sequences | 0.385 | 0.387 | 0 of 2 | 1.16 s / 1.43 s |
| 4 sequences | 0.364 | 0.391 | 3 of 4 | 1.64 s / 2.44 s |
| 8 sequences | 0.512 | 0.477 | 5 of 8 | 2.98 s / 5.98 s |
| 5 chunked prompts at non-zero positions, 2 passes | 0.184 | 0.267 | 3 of 5 | 3.16 s / 5.50 s |
| 5 mixed finishing and continuing, 2 passes | 0.369 | 0.402 | 4 of 5 | 2.53 s / 3.69 s |
| one prompt packed with 1 and with 3 neighbours | 0.169 | | | |

  Positions, Engram history and the compressed and indexer row counts are equal exactly.
  Where the floor of a cache is under 0.05 (in this run the window rings of layers 0 to 2 and the compressor carry of layer 2) the test holds packing to 3 times the floor plus 1e-3: layer 0, whose floor is exactly 0, agrees to 0.0, and the ring of the one prompt packed with different neighbours is 0, 5.1e-3 and 1.9e-2 at layers 0, 1 and 2.
  Every other comparison must stay under 0.8, since a cache that was never written scores exactly 1.0.
  The first version of the test used a fixed 0.08 and a top-1 check; the floor shows neither can hold on a model like this one.
- Counterbalanced on Maya-XS (`IQ1_S`, 8 KV slots, `DSX_IQ1S_REPACK=auto`, `DSX_PCIE_OFFLOAD=0`, the warmed tier restored before and after every leg, a 36-thread DRAM read of 55 GB/s before every leg, 90 s cool-downs, order A B B A, one binary):
  `dsx-server --parallel 8`, 1 cold and 1 warm sequential request, then 8 concurrent Rust requests, `max_tokens` 128, temperature 0, `DSX_PACKED_PREFILL=0` (A, the Wave 9A behaviour) against `=1` (B).

| | A: `DSX_PACKED_PREFILL=0` (2 legs) | B: `DSX_PACKED_PREFILL=1` (2 legs) | change |
|---|---|---|---|
| burst aggregate tok/s with prefill and tail | 69.3 / 70.6 (69.9) | 78.5 / 75.0 (76.7) | +9.7% |
| median time to first token | 2.43 / 2.46 s | 2.13 / 2.14 s | -13% |
| maximum time to first token (the last request served) | 4.58 / 4.59 s | 2.14 / 2.14 s | -53% |
| median per-stream decode tok/s | 14.9 / 15.2 | 17.9 / 18.1 | +20% |
| decode steps at B = 8 in the burst | 16 / 28 | 45 / 37 | |
| median decode step at B = 8 | 54.9 / 57.1 ms | 56.0 / 55.2 ms | equal |
| HTTP 200, answer is a Rust `fn` | 8 of 8, 8 of 8 | 8 of 8, 8 of 8 | |

  In an A leg the 8 prompts prefill one after another, so the last one served has its first token at 4.6 s.
  In a B leg the first request served prefills alone (0.33 s), and the other 7 share one pass of 1.8 s, so every one of them has its first token at 2.1 s.
  All 8 streams then decode together: 37 to 45 steps at a true B = 8 against 16 to 28, while the step itself costs the same.
  The higher per-stream rate is probably fewer streams waiting behind a later prefill; it was not isolated.
  The aim of 95 to 115 tok/s and 1 to 2 s was not met.
  The 1.8 s pass was not profiled, so what bounds it is not known.
  Two further B legs half an hour later gave 76.1 and 77.9 tok/s (76.9 on the four legs of B), and `DSX_PREFILL_CPU=0` on top of B, counterbalanced B C C B, gave 75.3 and 77.6 (76.4) with a median first token of 2.2 s: no gain, so the default stays.
- No regression outside the server.
  `bench-batch` never calls the packed path or the server's sampling helper, and its decode code in the merged tree is the Wave 9A binary's except for the visibility of one function (`pin_issue_thread`).
  One-binary comparison of the Wave 9A binary (V) against the merged one with `DSX_PACKED_PREFILL=1` (B), aggregate tok/s, legs in run order:

| | V: Wave 9A | B: Wave 9A + 9B |
|---|---|---|
| B = 1, `-n 64` | 33.6 / 33.6 | 33.6 / 33.5 / 33.5 |
| B = 8 one prompt on every stream (`DSX_BENCH_SAME=1`), `-n 32`, order V B B V | 178.8 / 177.0 | 181.1 / 179.9 |
| B = 4 divergent, `-n 64`, all legs in run order | 84.5 / 82.1 / 80.1 / 73.3 (80.0) | 72.6 / 73.1 / 77.8 / 79.0 / 79.5 (76.4) |
| B = 8 divergent, `-n 64`, all legs in run order | 109.4 / 109.8 / 108.5 / 110.9 (109.7) | 107.8 / 105.5 / 118.0 / 96.4 / 100.4 (105.6) |
| B = 4 static placement (`DSX_ADAPT=0`), order V B B V | 62.2 / 61.4 (61.8), 26.8% CPU picks | 61.7 / 62.8 (62.2), 26.8% CPU picks |
| B = 8 static placement (`DSX_ADAPT=0`), order V B B V | 77.1 / 75.7 (76.4), 25.6% CPU picks | 76.1 / 77.1 (76.6), 25.6% CPU picks |

  The divergent legs cannot tell the two binaries apart: inside one binary they spread from 73 to 85 tok/s at B = 4 and from 96 to 118 at B = 8, because the tier keeps adapting, and the sign of the difference changed between sessions.
  With static placement the two agree to within 0.7% (B = 4 61.8 against 62.2, B = 8 76.4 against 76.6), the CPU picks are the same share, and stream 0's tokens are identical on all 4 legs at B = 4 and at B = 8.
  B = 1 and the same-routing B = 8, the clean reads, are at parity.
- Where the B = 8 step goes after Wave 9A (`nsys`, `--streams 8 -n 48`): a divergent step is 75.4 ms, of which GPU0 is idle 28.7 ms (17.8 ms waiting for the deferred CPU experts, 2.0 ms on combine flags, 1.4 ms at the step start, 3.6 ms in gaps between 2,209 launches), and the CPU is busy 86% of it.
  A same-routing step is 45.5 ms and GPU0-bound (82.8% busy).
  Step time at B = 8 divergent follows the CPU's share of the picks, 25.5 ms + 3.37 ms per percent (r^2 0.88), so one leg is good for about 6%, and only the same-routing numbers are a clean read.
- Milestone 9, from Milestone 8 `1478395`.
  Wave 9A against it is A B B A in one binary on the day of Wave 9A, mean of 2 legs per cell; Wave 9B against Wave 9A is the table above, a later day, so the last column is arithmetic over two sessions:

| | M8 `1478395` | Wave 9A | Wave 9A + 9B | 9A + 9B against M8 |
|---|---|---|---|---|
| B = 1 | 32.5 | 33.7 | 33.6 | +3.2% |
| B = 4 divergent | 77.2 | 77.9 | 76.4 (Wave 9A binary, same day: 80.0) | not resolved, leg spread 73 to 85 |
| B = 8 divergent | 105.6 | 108.3 | 105.6 (Wave 9A binary, same day: 109.7) | not resolved, leg spread 96 to 118 |
| B = 8 one prompt on every stream | 164.8 | 176.8 | 180.5 | +9.5% |
| `dsx-server --parallel 8` burst aggregate | 67.1 | 66.8 (69.9 on the day of Wave 9B, `DSX_PACKED_PREFILL=0`) | 76.7 | +14.3% |
| the same burst, maximum time to first token | not recorded | 4.6 s (day of Wave 9B, `DSX_PACKED_PREFILL=0`) | 2.1 s | |

- Status, on 2x RTX 2080 Ti: `cargo test -p dsx --lib --features cuda` 193 of 193 (186, plus 7 for the packed pass's tables and the burst plan), `dsx-core` 95 of 95, `gpu_batch_sample` 2 of 2 (the `readback_latency` probe is `#[ignore]`), `gpu_turing_custom` 13 of 13, `gpu_expert_fast` 7 of 7, `gpu_pcie_offload` 6 of 6, `gpu_packed_prefill` 1 of 1 (6 scenarios).
  Plain `cargo test -p dsx --lib` without `--features cuda` runs 141 and skips `keep_best_tests`.

### Wave 10 (10A + 10B): fewer launches in a B >= 4 step, a repack that yields to decode, finer CPU work units on Maya-XS (`--parallel 8`)

- Wave 10A launches fewer kernels in a batched decode step and keeps the expert replacement from stalling it.
  `DSX_WAVE10_FUSE` (on by default, `=0` restores the separate launches) applies at B >= 4 with Q6 planes, in `kernels/wave10a_kernels.cuh`.
  `hc_part_fin` is `hc_part`, `hc_reduce` and `hc_finish_w` in one launch, twice a layer.
  The f16 copy of an activation that the fused Q6 GEMM reads is made by the launch that writes the activation (`q_a`, `q_b`, `o_b` and the shared expert's down GEMM), and the shared gate and up GEMMs share one copy of x.
  `combine_post_rows` is `combine_experts`, the deferred experts' injection and the layer's closing `hc_post` in one launch.
  That is 12 launches a layer fewer (11 without `DSX_DEFER`, the case the probe below measures), about 515 of the 2,209 launches of the Wave 9A divergent B = 8 `nsys` step, counted from the code and not profiled.
  Every output byte equals the unfused launches' in a host emulation (4,640 checks, 24 injected bugs caught, `nvidia/tools/wave10a_host_emu.sh`) and on the GPU (`gpu_wave10a_fusion`), and `ptxas` reports 0 spills and no stack on every new kernel.
  `DSX_SWAP_LOWPRI` (on by default, `=0` restores both) gives the decode and hc-mix streams the highest stream priority and the side stream the lowest, and `repack_expert` moves the bytes of the Q2_K, IQ3_XXS, IQ2_XXS, IQ1_S, IQ2_XS and IQ2_S types as coalesced 16-bit words (`repack_expert_ref` is the original kernel).
  The host step start also stopped reading the CPU worker's and the PCIe lanes' counters unless `DSX_BATCH_PROF=1`, and queues the page reads of the picks' embedding rows right after the readback (with `DSX_WAVE10_FUSE`).
  Every leg below ran with `DSX_BATCH_PROF=1`, which reads the counters in both variants, so the saving of the counter reads is not in these numbers.
- Wave 10B cuts the CPU lane's work units to the pool.
  The fixed 160 down units of 32 rows are 4.44 rounds on 36 workers (`DSX_POOL_SMT=1`), so the last round leaves 11% of the phase idle.
  `DSX_CPU_W10` (on by default, `=0` keeps the fixed units, `DSX_CPU_UNIT_ROUNDS` sets the units per worker, default 8) halves the gate/up units (64 rows, floor 16) and the down units (32 rows, floor 8) until a phase has that many units per worker.
  Rows are independent and the down phase adds the experts in the same order, so every size gives the same bits; on the 18 workers of the default pool the sizes stay as they were for 6 experts and a dim of 5120, so the gain measured here needs `DSX_POOL_SMT=1`.
  `DSX_GPU1_HOT=1` fills the aux GPUs with the hottest experts before the main GPU.
  It measured nothing (below) and stays off.
- Isolated on an RTX 2080 Ti (`gpu_wave10a_fusion -- --ignored`, 5 rounds after a warm-up round at each `DSX_SWAP_LOWPRI` setting, medians of the 10 runs, the change being the median of the per-run differences; a single 0.5 s run sits inside the GPU's clock ramp and moved the unfused figure by about 40% between two runs):

| | unfused | fused | change |
|---|---|---|---|
| a layer's mixes, pre-norms, `q_a_norm`, `o_a` round, shared SwiGLU and combine, B = 4 (19 launches become 8) | 76.7 us | 65.6 us | -11.1 us a layer, 0.48 ms over 43 layers |
| the same at B = 8 | 94.0 us | 88.1 us | -5.5 us a layer, 0.24 ms over 43 layers |

| a fused B = 8 layer with 3 IQ1_S repacks on the side stream | alone | with the repacks | cost of the repacks (median of the per-run differences) |
|---|---|---|---|
| `DSX_SWAP_LOWPRI=0` | 85.1 us | 208.9 us | +123.8 us |
| `DSX_SWAP_LOWPRI=1` | 85.3 us | 115.2 us | +30.0 us |

- Parity.
  With static placement (`DSX_ADAPT=0`) the tokens of stream 0 are identical at B = 1, 4 and 8 (32 tokens each) with every Wave 10 knob off, with all on and with the shipped defaults, the CPU picks are the same share, and at B = 4 and 8 they equal the Milestone 9 static run's (the first 32 tokens in this check, all 64 on the Step 3 legs below).
- Where the host step start goes (`DSX_BATCH_PROF=1`, median per step, `DSX_POOL_SMT=1`; the 1.4 ms of the Wave 9 `nsys` budget was a divergent B = 8 figure): with every Wave 10 knob off, layer 0 is launched at 1.09 ms in the B = 8 static-placement legs (1.10 and 1.08), of which the history is 0.00 ms, the gather thread and page reads 0.15 ms, the embedding rows of the picks 0.85 ms and the uploads 0.05 ms.
  With the defaults it is 0.47 and 0.76 ms in the two legs (mean 0.61), the embedding rows 0.29 ms, the gather thread and page reads 0.10 ms and the uploads 0.05 ms.
  In the divergent adaptive B = 8 legs it is 0.53 ms against 0.29 ms (embedding rows 0.32 against 0.14 ms), and at B = 4 static 0.48 ms against 0.27 ms (embedding rows 0.28 against 0.10 ms).
  A cold embedding row is an NVMe read, which the prefetch is meant to hide; the split between cold and resident rows was not isolated.
  The `after_pass` of Wave 9A stays at about 0.6 ms with adaptation on.
- Per knob, counterbalanced A B B A in one binary with the other Wave 10 knobs off, tok/s per leg, `DSX_POOL_SMT=1`:

| knob, case | off | on | change |
|---|---|---|---|
| `DSX_CPU_W10`, B = 8 divergent `-n 64`, static placement | 75.62 / 75.61 | 78.33 / 78.30 | +3.6% |
| `DSX_GPU1_HOT`, the same case | 75.42 / 76.87 | 76.43 / 75.47 | -0.3%, noise |
| `DSX_WAVE10_FUSE`, B = 8 one prompt on every stream `-n 32`, static placement | 185.16 / 185.66 | 185.02 / 188.53 | +0.7% |
| `DSX_SWAP_LOWPRI`, B = 8 one prompt on every stream `-n 32`, adaptive | 170.98 / 174.23 | 179.14 / 178.82 | +3.7% |
| `DSX_SWAP_LOWPRI`, B = 8 divergent `-n 64`, adaptive | 86.35 / 88.69 | 88.03 / 88.17 | +0.7%, noise |

  Stream 0's tokens are identical between off and on in the static cases and in the same-routing case.
  `DSX_CPU_W10` was off by default in the branch that was screened and is on in the merge, and `DSX_GPU1_HOT` stays off.
  The isolated B = 8 figure predicts about 0.24 ms of a 43 ms step (0.6%) for `DSX_WAVE10_FUSE`; the +0.7% measured, which also includes the embedding-row prefetch that knob gates, is the same size and inside the legs' spread.
- Counterbalanced on Maya-XS (`IQ1_S`, 8 KV slots, `DSX_IQ1S_REPACK=auto`, `DSX_PCIE_OFFLOAD=0`, `DSX_POOL_SMT=1`, `DSX_BATCH_PROF=1`, the warmed tier restored before and after every leg, a 36-thread DRAM read of at least 50 GB/s before every leg, 90 s cool-downs, order A B B A, one binary):
  A is every Wave 10 knob off (`DSX_WAVE10_FUSE=0 DSX_SWAP_LOWPRI=0 DSX_CPU_W10=0 DSX_GPU1_HOT=0`), which is Milestone 9's behaviour but not its binary, and B is the shipped defaults.
  `bench-batch` legs, aggregate tok/s in run order, mean of 2 legs per variant:

| case | A | B | change |
|---|---|---|---|
| B = 1, `-n 64` | 33.67 / 33.59 (33.63) | 34.11 / 34.02 (34.06) | +1.3% |
| B = 4 divergent, `-n 64` | 76.43 / 73.30 (74.87) | 80.29 / 84.84 (82.56) | +10.3%, not a clean read |
| B = 8 divergent, `-n 64` | 115.18 / 109.89 (112.53) | 113.10 / 108.77 (110.94) | -1.4%, not resolved |
| B = 8 one prompt on every stream, `-n 32` | 170.03 / 175.77 (172.90) | 177.10 / 182.64 (179.87) | +4.0% |
| B = 4 static placement, `-n 64` | 62.71 / 62.77 (62.74) | 64.50 / 62.99 (63.75) | +1.6% |
| B = 8 static placement, `-n 64` | 76.99 / 77.24 (77.11) | 78.78 / 77.58 (78.18) | +1.4% |

  The divergent legs follow the CPU's share of the picks as before: B = 4 had 18.2% CPU picks in A and 15.4% in B, B = 8 14.1% and 15.1%, so those two rows say little about the code.
  With static placement the CPU picks are identical (26.8% and 25.6%), stream 0's 64 tokens equal the Milestone 9 static run's on all legs, and the A legs agree to 0.1% at B = 4 and 0.3% at B = 8, but the B legs spread 2.4% and 1.5%, so +1.6% and +1.4% are inside one B leg's spread.
  The same-routing and static rows are the cleaner reads: +4.0% at B = 8 one prompt on every stream and +1.4% to +1.6% with static placement.
  In the screening above `DSX_SWAP_LOWPRI` alone gave +3.7% in the same-routing case and `DSX_CPU_W10` alone +3.6% in the static B = 8 case, on another session whose all-off baseline was about 2% lower (75.6 against 77.1 tok/s), so how the gain splits between the knobs is not resolved.
- `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 1 cold and 1 warm sequential request, then 8 concurrent Rust requests, `max_tokens` 128, temperature 0), 2 legs per variant:

| | A | B | change |
|---|---|---|---|
| burst aggregate tok/s with prefill and tail | 74.81 / 77.73 (76.3) | 80.76 / 78.36 (79.6) | +4.3% |
| median / maximum time to first token | 2.14 / 2.15 s and 2.23 / 2.23 s | 2.21 / 2.21 s and 2.10 / 2.11 s | equal |
| median decode step at B = 8 | 55.1 / 55.8 ms | 54.0 / 54.8 ms | -1.9% |
| decode steps at B = 8 in the burst | 36 / 38 | 45 / 45 | |
| HTTP 200, answer is a Rust `fn` | 8 of 8, 8 of 8 | 8 of 8, 8 of 8 | |

  The answers differ between legs of the same variant (adaptive placement and batch timing, not isolated), so the first characters are not a parity check here.
- Milestone 10, against every Wave 10 knob off in the same binary (the behaviour of Milestone 9 `e9202c8`, whose own binary was not benched), same day, mean of 2 legs: B = 1 +1.3%, B = 8 one prompt on every stream +4.0%, burst +4.3% (79.6 against 76.3 tok/s, the day of Milestone 9 gave 76.7; the B legs ran 45 steps at B = 8 against 36 to 38 while a step is only 1.9% faster, and the rest was not isolated), B = 4 and 8 divergent not resolved, B = 4 and 8 static placement +1.6% and +1.4%.
  The Wave 10 targets taken from the Wave 9A profile were 2.9 to 5.7 ms of launch chain and 3.4 to 3.7 ms of repack and step start, and they were met in part: the fusion is worth 0.24 to 0.48 ms of a step by the isolated figures, 3 IQ1_S repacks beside a fused B = 8 layer add 30 us instead of 124 us, and at B = 8 static placement the host step start (without `after_pass`) fell from 1.09 to 0.61 ms.
  The 17.8 ms that GPU0 waited for the deferred CPU experts at a divergent B = 8, the largest item of that budget, was not re-measured: no `nsys` timeline was taken after Wave 10.
- Status, on 2x RTX 2080 Ti: `cargo test -p dsx --lib --features cuda` 196 of 196 (193, plus 3), `dsx-core` 95 of 95, `gpu_wave10a_fusion` 2 of 2 and its 2 ignored probes, `gpu_packed_prefill` 1 of 1, `gpu_batch_sample` 2 of 2, `gpu_turing_custom` 13 of 13, `gpu_expert_fast` 7 of 7, `gpu_pcie_offload` 6 of 6.
  The `gpu_*` suites ran before the `DSX_CPU_W10` default flip, which touches `cpu/moe.rs` only; `dsx --lib` and `dsx-core` ran again after it with the same counts.

### Wave 11 (11A + 11B): a packed prefill projects once over all rows, and a pair, a SwiGLU and a head kernel for the B <= 8 Q6 GEMM on Maya-XS (`--parallel 8`)

- Wave 11A: `DSX_PACKED_HOIST` (on by default, `=0` keeps Wave 9B's per-sequence projections).
  In a packed prefill pass the projections that act on each row alone (`q_a`, its norm, `q_b`, `kv` with its norm, RoPE and fp8 round trip, the indexer's queries and weights, and after the attention `o_a` and `o_b`) run once over the flat rows of every sequence, so each weight is read once per pass and not once per sequence.
  The attention proper still runs once per sequence, so no sequence reads another's caches.
  It costs no VRAM, and a pass with `DSX_PREFILL_REUSE_BUFFERS=1` never hoists (Q would share its buffer with the GEMM scratch).
- Wave 11B adds four kernels to `turing_custom.cuh`; on the GPU (`test_q6k_b8_suite_pair_swiglu_head`) the pair and `r32_k512` are bit for bit the `m8` kernels they replace, `r16_k512` is bit for bit `m8_r16`, and 0 of 18,432 and 0 of 8,000 fused SwiGLU outputs differ from `swiglu` (three clamps, three activation modes; the test allows one bf16 step):
  `q6k_gemm_hmma75_m8_r16_pair` runs `q_a` and `kv`, and the shared expert's gate and up, as one launch over one f16 copy of x (`DSX_Q6K_PAIR`, on).
  `q6k_gemm_hmma75_m8_r16_swiglu` runs gate, up and SwiGLU as one launch (`DSX_Q6K_SWIGLU`, off: it measured slower, below).
  `q6k_gemm_hmma75_m8_r32_k512` and `_r16_k512` run the LM head with two 256-weight chunks per pass (`DSX_Q6K_HEAD_OPT`: 1 = r32, the default, bit-identical to the m8_r32 it replaces; 2 = r16, which moves the logits by about 1e-7 and is no faster; 0 = off).
  The pair and swiglu launches take the f16 rows that Wave 10A's pre-norm launches leave in `actq`, so with the pair a layer's `q_a` + `kv` is 1 launch where Milestone 10 had 2 and the shared gate + up is 3 launches with `swiglu_act_f16` and the down GEMM where it had 4.
- Isolated on an RTX 2080 Ti (`test_q6k_b8_suite_pair_swiglu_head`, weights cycled out of the L2, three runs, the last two agree to 1%; B = 1 and 4 give the same ordering: the pair 1.32x, the fused SwiGLU 0.96x to 0.97x, the k512 head 1.56x to 1.58x):

| B = 8, per call | before | after | change |
|---|---|---|---|
| `q_a` + `kv`: conversion + 2 GEMMs against conversion + pair | 35.8 us (210 GB/s) | 26.8 us (281 GB/s) | 1.34x, 0.39 ms over 43 layers |
| shared gate + up + swiglu: 2 conversions + 2 GEMMs + swiglu against the pair + swiglu | 67.2 us | 67.5 us | 1.00x |
| the same against the fused gate + up + SwiGLU launch | 67.2 us | 69.8 us | 0.96x, slower (0.97, 0.96, 0.96 at B = 1, 4, 8), -0.11 ms a step |
| LM head, `m8_r32` against `k512` r32 / r16 | 1547 us (351 GB/s) | 994 / 999 us (546 / 544 GB/s) | 1.56x, 0.55 ms a step |

  So the pair for `q_a` + `kv` and the k512 head are on, the fused SwiGLU is an opt-in, and the pair for gate + up is neutral.
- `packed_hoist_timing` (one packed pass of 8 prompts of 32 tokens, the model loaded once, `DSX_PACKED_HOIST` flipped in the process, legs hoisted / per sequence / per sequence / hoisted after a warm-up pass): 2,786 and 2,793 ms per sequence against 2,262 and 2,259 ms hoisted in two runs, 0.81 of the time (-524 and -534 ms).
  The two paths' logits differ by nrms 0.318, inside the re-chunking floor that the parity test measures on its own prompts of 32 to 40 tokens (0.29 to 0.47); on the two passes of at most 8 rows in the test the two give bit-identical logits (nrms 0), now asserted.
- Parity.
  With static placement (`DSX_ADAPT=0`, 32 tokens) the tokens of stream 0 are identical at B = 1, 4 and 8 on all 7 legs: the Milestone 10 binary `d74bbec`, the Wave 11 binary with every knob off, with the defaults, with only the pair, with only the head, with `DSX_Q6K_HEAD_OPT=2` and with `DSX_Q6K_SWIGLU=1`.
  In the `-n 64` static legs below they equal Wave 10's (sha12 `ffbfe293f500`).
- In situ (`nsys`, B = 8, one prompt on every stream, the last 16 of 48 steps, every Wave 11 knob off against the defaults, nsys on): GPU0 kernel time 36.32 ms a step against 35.70 (-0.62), GPU0 launches 1,730 against 1,650 (-80), the dense Q6 family 15.16 against 14.43 ms, the head 1.46 ms in `q6k_gemm_hmma75_m8_r32` against 1.06 ms in the k512 kernel (-0.40), the `m8_r16` kernels 7.82 ms against 7.48 ms with the pair (-0.34), wall 45.38 against 44.19 ms (-2.6%, one capture each).
- Counterbalanced on Maya-XS (`IQ1_S`, 8 KV slots, `DSX_IQ1S_REPACK=auto`, `DSX_PCIE_OFFLOAD=0`, `DSX_POOL_SMT=1`, `DSX_BATCH_PROF=1`, the warmed tier restored before and after every leg, a 36-thread DRAM read of at least 50 GB/s (55.1 to 55.3) before every leg, 90 s cool-downs, order A B B A, one binary):
  A is every Wave 11 knob off (`DSX_PACKED_HOIST=0 DSX_Q6K_PAIR=0 DSX_Q6K_SWIGLU=0 DSX_Q6K_HEAD_OPT=0`), which is Milestone 10's behaviour but not its binary, and B is the shipped defaults.
  `bench-batch` legs, aggregate tok/s in run order, mean of 2 legs per variant:

| case | A | B | change |
|---|---|---|---|
| B = 1, `-n 64` | 34.67 / 34.28 (34.48) | 34.28 / 34.30 (34.29) | -0.5%, not resolved |
| B = 4 divergent, `-n 64` | 83.68 / 82.30 (82.99) | 83.39 / 84.37 (83.88) | +1.1% |
| B = 8 divergent, `-n 64` | 89.58 / 88.56 (89.07) | 89.85 / 86.99 (88.42) | -0.7%, not resolved |
| B = 8 one prompt on every stream, `-n 32` | 183.17 / 180.18 (181.68) | 182.17 / 180.91 (181.54) | -0.1% |
| B = 4 static placement, `-n 64` | 63.18 / 63.76 (63.47) | 64.26 / 63.82 (64.04) | +0.9% |
| B = 8 static placement, `-n 64` | 77.59 / 77.63 (77.61) | 77.91 / 77.80 (77.85) | +0.3% |

  The divergent legs follow the CPU's share of the picks (B = 8: 19.7 and 20.3% in A, 20.1 and 20.9% in B), and B = 1 adaptive legs differ in their picks too, so those three rows say little about the code.
  The clean reads are the same-routing and static rows: the kernels save 0.6 ms of a 44 ms step by the profile above, which is 1.4% and inside the spread of two legs (the two same-routing A legs differ by 1.7%, the two B legs by 0.7%), so the decode step is neither shown faster nor slower; the gain of Wave 11B is the kernel time and the 80 launches, not a measured tok/s.
- `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 1 cold and 1 warm sequential request, then 8 concurrent Rust requests, `max_tokens` 128, temperature 0), 2 legs per variant:

| | A | B | change |
|---|---|---|---|
| burst aggregate tok/s with prefill and tail | 80.38 / 80.81 (80.6) | 87.57 / 86.21 (86.9) | +7.8% |
| median / maximum time to first token | 2.115 / 2.118 s and 2.107 / 2.111 s | 1.651 / 1.652 s and 1.656 / 1.657 s | -21.7% |
| prefill per request | 1,789 and 1,782 ms | 1,305 and 1,311 ms | -26.7% |
| median decode step at B = 8 | 55.3 / 53.8 ms | 53.6 / 54.9 ms | equal |
| HTTP 200, answer is a Rust `fn` | 8 of 8, 8 of 8 | 8 of 8, 8 of 8 | |

  The answers differ between legs of the same variant (adaptive placement and batch timing), so the first characters are not a parity check here.
  This A/B flips all four knobs together; by `packed_hoist_timing` and the equal decode step the gain is Wave 11A's: the prefill per request fell by 478 ms of 1.79 s and the burst gained 6.3 tok/s.
- Milestone 11 on Maya-XS, `nsys` at `--streams 8 -n 48` (the last 16 of 48 steps, shipped defaults, wall with nsys on):

| per step | divergent | same-routing (`DSX_BENCH_SAME=1`) |
|---|---|---|
| wall | 70.13 ms | 44.19 ms |
| GPU0 kernel time (sum) / union busy | 44.61 / 44.46 ms (63.4%) | 35.70 / 35.37 ms (80.0%) |
| GPU0 idle | 25.67 ms | 8.82 ms |
| GPU1 active | 20.28 ms (28.9%) | 5.96 ms (13.5%) |
| CPU busy (`DSX_BATCH_PROF`, median of the last 16 steps, 15 same-routing) | 58.2 of 69.7 ms (85%), wait 7.1 ms; 260 of 1,920 picks on the CPU (13.5%) | 8.7 of 42.8 ms (20%), wait 31.4 ms; 80 of 1,920 (4.2%) |
| GPU0 launches (Wave 9A profile: 2,209) / `cuLaunchKernel`, all threads | 1,650 / 1,810 | 1,650 / 1,810 |

| GPU0 idle by exact cause, ms a step | divergent | same-routing |
|---|---|---|
| gap before `combine_post_rows` (CPU and GPU1 flags, the deferred experts) | 18.12 | 2.96 |
| copies on the GPU0 timeline (between `repack_expert` launches 2.55 / 1.61, small copies between `rope_pos` and `kv_norm_rope_store_batch` 0.69 / 0.76, the rest staging) | 5.06 | 3.45 |
| step start (picks copy to the first kernel) | 1.38 | 1.46 |
| launch gaps under 200 us | 1.01 | 0.91 |
| other gaps and the tail | 0.10 | 0.05 |

| GPU0 kernel time by family, ms a step | divergent | same-routing |
|---|---|---|
| dense Q6 GEMM (`q6k_gemm_hmma75_*`, `q6k_act_f16_75`) | 14.40 | 14.43 |
| GPU0 MoE experts (`moe_gu_fast`, `moe_down_fast`, `combine_post_rows`) | 14.45 | 5.38 |
| attention (`sparse_attn_*`, indexer, top-k, kv, rope, `gemv_bf16`, fp4 and bf16 stores) | 8.74 | 8.76 |
| `hc_*` mixes | 3.19 | 3.19 |
| routing, `quant_act`, `swiglu_act_f16`, `rms_act_f16`, `round_act_f16` | 1.92 | 1.90 |
| head and Q8 GEMV | 1.32 | 1.33 |
| `repack_expert` | 0.46 | 0.57 |

  Against the Wave 9A profile: wall 75.41 to 70.13 ms divergent and 45.47 to 44.19 ms same-routing, GPU0 launches 2,209 to 1,650, and in the divergent case the dense Q6 family 15.87 to 14.40 ms and the `hc_*` family 4.11 to 3.19 ms.
  The largest GPU0 kernels in the divergent step: `moe_gu_fast` 7.67 ms (40 calls), `q6k_gemm_hmma75_m8_r32` 5.54 (80), `moe_down_fast` 4.93 (40), `sparse_attn_tile75_batch` 4.18 (40), `q6k_gemm_hmma75_m8_r16` 4.01 (88), `q6k_gemm_hmma75_m8_r16_pair` 3.46 (80), `hc_part_fin` 2.08 (80), `sparse_attn_merge_rf_batch` 1.92 (40), `combine_post_rows` 1.85 (40), `q6k_gemm_hmma75_m8_r32_k512` 1.06 (1), `gemv_q8_imma75` 0.97 (2), `gemv_bf16_sk` 0.75 (40), `indexer_score` 0.69 (64), `publish_route` 0.61 (40), `hc_pre_norm_act_rows` 0.58 (80), `hc_post` 0.53 (40), `repack_expert` 0.46 (24), `round_act_f16` 0.32, `swiglu_act_f16` 0.17, `rms_act_f16` 0.15.
  What is left, in the order of the divergent step: the GPU0 wait for the deferred CPU experts and the GPU1 flag before `combine_post_rows` (18.1 ms a divergent step, 3.0 same-routing); the Q6 GEMMs (14.4 ms in both); the host staging on the GPU0 timeline, the step start and the launch gaps (7.5 and 5.8 ms), of which 2.6 and 1.6 ms are copies between `repack_expert` launches and 0.7 and 0.8 ms small copies before `kv_norm_rope_store_batch`; and the attention kernels `sparse_attn_tile75_batch` and its merge (6.1 ms).
- Open: a 2-token prompt packed behind a 3-token chunk that does not end its prompt gets logits that differ from its own run by nrms 0.80 to 1.01, with the hoist on or off (it is bit-identical alone; its own `[2]` against `[1, 1]` floor is 0.76 to 0.91); the cause is not isolated (issue 1 of this repository), and `gpu_packed_prefill` holds prompts of under 8 tokens to a looser bound for it, with layer 0 still strict.
  The test also changed on its first hardware run: the layer-0 slack went from 1e-3 to 5e-3 (one 5-token window measured 1.1e-3), and `gpu_turing_custom` takes one lock so that its 2% timing assert does not run beside the file's other 13 tests.
- Status, on 2x RTX 2080 Ti: `cargo test -p dsx --lib --features cuda` 197 of 197, `dsx-core` 95 of 95 (79 unit, 1 native-quant, 14 server, 1 t16 golden), `gpu_turing_custom` 14 of 14, `gpu_packed_prefill` 1 of 1 and its ignored timing probe, `gpu_wave10a_fusion` 2 of 2, `gpu_batch_sample` 2 of 2, `gpu_expert_fast` 7 of 7, `gpu_pcie_offload` 6 of 6.

### Wave 12A: IQ1_S-only MoE kernels with two row tiles per block on Maya-XS (`--parallel 8`)

- `moe_gu_fast_iq1s` and `moe_down_fast_iq1s` (`nvidia/src/kernels/expert_fast.cuh`) run the unchanged `tile_iq1s` for a layer whose gate and up matrices (`moe_gu_fast_iq1s`) or whose down matrices (`moe_down_fast_iq1s`) are all IQ1_S, so every output bit is the merged kernels' and the VRAM is the same (0 B).
  `experts.rs` picks them per layer and per matrix from two flags kept with the resident slots (cleared when a replacement of another type commits), and only up to `KS` = 5 warps per row (their partial sums must fit the 8 KB table); a matrix with another type keeps the merged `moe_gu_fast` or `moe_down_fast`.
  On Maya-XS gate / up runs the IQ1_S-only kernel in all 40 layers and down in 28 of them (12 keep the merged down kernel; counts from the in-situ profile below).
  `DSX_IQ1S_TILE_V2=0` launches the merged kernels exactly as before, `DSX_IQ1S_RT=2` (the default) puts two 16-row tiles of 2 warps in a block that share one fill of the 8 KB table, and `DSX_IQ1S_RT=1` runs one tile a block.
  The partial sums of the warps go through the dead table behind a barrier, in `ks_sum`'s order.
- Registers (`ptxas`, nvcc 13.5, sm_75, the compiler of every rig build): `moe_gu_fast_iq1s` 96 and `moe_down_fast_iq1s` 86, no spill; the merged `moe_gu_fast` 141 and `moe_down_fast` 96, no spill.
  The commit message of Wave 12A quotes 80 and 96, and 127 and 128 with an 8 B spill, from the container's nvcc 12.6; this build does not reproduce them, so the gain below is measured, not derived from register counts.
- Bit for bit: the host emulator runs both kernel sets as whole blocks (at commit time, not rerun on the rig: 3,086,328 values equal to the merged kernels, 0 failures, 25 injected bugs all fail), and on the GPU `test_iq1s_moe_fast_speed_and_parity` asserts the two sets' outputs equal at B = 1, 4 and 8 in every run (8 runs).
- Isolated on an RTX 2080 Ti (`test_iq1s_moe_fast_speed_and_parity`, 6, 14 and 16 distinct experts of one layer, 8 runs, the two kernel sets alternating inside each run, whole call with its two `quant_act` launches, median, GB/s of expert weights):

| B | merged (`DSX_IQ1S_TILE_V2=0`) | IQ1_S-only, RT = 2 | change | IQ1_S-only, RT = 1 | change |
|---|---|---|---|---|---|
| 1 | 209.8 us (197.7 GB/s) | 194.4 us (213.4 GB/s) | +7.9% | 202.0 us (205.3 GB/s) | +3.9% |
| 4 | 367.0 us (263.6 GB/s) | 346.6 us (279.2 GB/s) | +5.9% | 365.9 us (264.5 GB/s) | +0.3% |
| 8 | 491.9 us (224.9 GB/s) | 471.9 us (234.3 GB/s) | +4.2% | 459.7 us (240.8 GB/s) | +7.0% |

  At B = 8 the legs fall on two speed levels (the merged leg lands at 492 us or between 427 and 471 us; the cause was not measured), so the paired legs inside a run are the read: RT = 2 was faster than the merged leg beside it in 8 of 8 pairs (+4.2% to +4.4% in 6, +9.9% and +15% in 2), RT = 1 in 3 of 8 (-2.2% to +10.8%).
  Per kernel (`nsys`, median over every launch of two runs, GB/s of that kernel's weight bytes):

| B | kernel | merged | RT = 2 | change | RT = 1 | change |
|---|---|---|---|---|---|---|
| 1 | gate / up | 126.2 us (219 GB/s) | 112.7 us (245 GB/s) | +12.0% | 114.4 us (242 GB/s) | +10.3% |
| 1 | down | 73.9 us (187 GB/s) | 69.6 us (199 GB/s) | +6.2% | 78.6 us (176 GB/s) | -6.0% |
| 4 | gate / up | 231.4 us (279 GB/s) | 209.4 us (308 GB/s) | +10.5% | 253.7 us (254 GB/s) | -8.8% |
| 4 | down | 132.3 us (244 GB/s) | 128.4 us (251 GB/s) | +3.0% | 164.8 us (196 GB/s) | -19.8% |
| 8 | gate / up | 296.0 us (249 GB/s) | 260.7 us (283 GB/s) | +13.5% | 299.5 us (246 GB/s) | -1.2% |
| 8 | down | 180.4 us (204 GB/s) | 156.6 us (235 GB/s) | +15.2% | 192.8 us (191 GB/s) | -6.4% |

  `DSX_IQ1S_RT=2` stays the default: RT = 1 is ahead only in the B = 8 whole-call median (+2.6% over RT = 2, under the 3% bar and inside the spread between the two levels), and behind at B = 1 down, at B = 4 and in the faster-level B = 8 legs.
- Parity.
  With static placement (`DSX_ADAPT=0`, 32 tokens) the tokens of stream 0 are identical at B = 1, 4 and 8 on all 5 legs: the Wave 11 binary with its defaults (Wave 11's `s2-par-B`), the Wave 12A binary with `DSX_IQ1S_TILE_V2=0` (twice), with `=1` and with `=1 DSX_IQ1S_RT=1` (sha12 `bcfb81ab0eed` at B = 1, `e9b64aad61a2` at B = 4 and 8).
  In the `-n 64` static legs below they equal Wave 10's and 11's (sha12 `ffbfe293f500`).
- Counterbalanced on Maya-XS (`IQ1_S`, 8 KV slots, `DSX_IQ1S_REPACK=auto`, `DSX_PCIE_OFFLOAD=0`, `DSX_POOL_SMT=1`, `DSX_BATCH_PROF=1`, the warmed tier restored before and after every leg, a 36-thread DRAM read of 55.2 GB/s (gate 50) before every leg; 55.1 to 55.3 before the parity and in-situ legs, 90 s cool-downs, order A B B A, one binary):
  A is `DSX_IQ1S_TILE_V2=0` (the merged kernels, Milestone 11's behaviour), B is the shipped default.
  `bench-batch` legs, aggregate tok/s in run order, mean of 2 legs per variant:

| case | A | B | change |
|---|---|---|---|
| B = 1, `-n 64` | 34.17 / 34.20 (34.19) | 34.96 / 34.43 (34.70) | +1.5%, not resolved |
| B = 4 divergent, `-n 64` | 82.53 / 81.25 (81.89) | 82.65 / 81.01 (81.83) | -0.1% |
| B = 8 divergent, `-n 64` | 100.32 / 83.53 (91.92) | 90.89 / 89.41 (90.15) | -1.9%, not resolved |
| B = 8 one prompt on every stream, `-n 32` | 187.16 / 181.72 (184.44) | 189.35 / 188.15 (188.75) | +2.3% |
| B = 4 static placement, `-n 64` | 63.24 / 62.41 (62.83) | 63.96 / 63.02 (63.49) | +1.1% |
| B = 8 static placement, `-n 64` | 79.04 / 77.93 (78.49) | 79.11 / 79.01 (79.06) | +0.7% |

  The divergent legs follow the CPU's share of the picks and not the variant: at B = 8 the four legs are 100.3 tok/s at 17.1% CPU picks, 90.9 at 20.0%, 89.4 at 20.1% and 83.5 at 22.2%, and the B = 1 legs differ in their picks too (the tokens of stream 0 are not identical), so those three rows say little about the code.
  The clean reads are the same-routing and static rows: +2.3%, +1.1% and +0.7%, in a spread of 3.0% between the two A same-routing legs and 0.6% between the two B legs, so the gain is small and only its direction is consistent.
- `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 1 cold and 1 warm sequential request, then 8 concurrent Rust requests, `max_tokens` 128, temperature 0), 2 legs per variant:

| | A | B | change |
|---|---|---|---|
| burst aggregate tok/s with prefill and tail | 82.36 / 86.09 (84.2) | 86.97 / 86.91 (86.9) | +3.2%, inside A's 4.5% spread |
| median / maximum time to first token | 1.656 / 1.658 s and 1.673 / 1.675 s | 1.652 / 1.655 s and 1.654 / 1.660 s | equal |
| prefill per request | 1,313 and 1,323 ms | 1,325 and 1,313 ms | equal |
| median decode step at B = 8 | 53.4 / 54.5 ms | 51.3 / 53.4 ms | -1.6 ms, inside the spread |
| HTTP 200, answer is a Rust `fn` | 8 of 8, 8 of 8 | 8 of 8, 8 of 8 | |

  The answers differ between legs of the same variant (adaptive placement and batch timing), so the first characters are not a parity check here.
- In situ (`nsys`, B = 8, one prompt on every stream, the last 16 of 48 steps, order V2 0 1 1 0, nsys on): wall 44.66 and 44.49 ms a step against 43.44 and 43.57 (-2.4%), GPU0 kernel time 35.51 and 35.55 ms against 35.52 and 35.47, GPU0 idle 9.52 and 9.27 ms against 8.33 and 8.43, GPU0 launches 1,650 in both.
  The MoE kernels themselves barely move in the step: on GPU0 `moe_gu_fast` 1.98 and 2.02 ms against `moe_gu_fast_iq1s` 2.01 and 2.02, and `moe_down_fast` 1.34 and 1.35 ms against 1.26 (28 layers on the IQ1_S-only kernel at 0.78 ms, 12 on the merged one at 0.48); on GPU1 gate / up 3.10 and 3.08 ms against 3.19 and 3.14, down 2.11 and 2.11 ms against 2.08 and 2.04.
  A same-routing step touches 6 distinct experts per layer where the isolated test draws 16, and GPU0's merged `moe_gu_fast` call takes 50 us in the step against 296 us isolated at B = 8, so the isolated gain does not carry over to this shape.
  The step's wall gain is GPU0 idle (-1.0 ms, of which the gaps of 0.2 ms and over are 6.35 and 6.03 ms against 4.99 and 5.10), and its cause was not isolated.
- Not done: the divergent step in `nsys` and `ncu` on the two kernels (the isolated gain is measured, the in-situ gain is small, and why the in-situ MoE time does not move is not explained).
- Status, on 2x RTX 2080 Ti: `cargo test -p dsx --lib --features cuda` 197 of 197, `dsx-core` 95 of 95 (79 unit, 1 native-quant, 14 server, 1 t16 golden), `gpu_expert_fast` 7 of 7, `gpu_turing_custom` 14 of 14, `gpu_packed_prefill` 1 of 1, `gpu_wave10a_fusion` 2 of 2, `gpu_batch_sample` 2 of 2, `gpu_pcie_offload` 6 of 6.

### Wave 12B + 12C: the k512 Q6 GEMM on every dense matrix of the step, the attention descriptors as a kernel argument and a batched merge kernel on Maya-XS (`--parallel 8`)

- Wave 12B: `DSX_Q6K_K512` (unset or 1 is the default; 0 / `off` / `false` keeps the Milestone 11 launches) runs the k512 Q6 kernel of the same rows per block (`q6k_gemm_hmma75_m8_r16_k512`, `_r32_k512`) on every dense fused Q6 GEMM of a B <= 8 step whose k is a multiple of 512 (`q_a`, `kv`, `sh_gate`, `sh_up`, `o_a`, `o_b`), and the pair launches (`q_a` + `kv`, gate + up) run `q6k_gemm_hmma75_m8_r16_pair_k512` (`nvidia/src/kernels/turing_custom.cuh`, dispatch in `GpuModel::q6k_hmma_plan` and `q6k_pair_kernel` in `nvidia/src/gpumodel.rs`).
  `DSX_Q6K_K512=2` also runs the matrices whose k is 256 mod 512 (`q_b`, `idx_q_b` at k 1280, `sh_down` at k 2304) on the k tail kernels `q6k_gemm_hmma75_m8_{r32,r16}_k512t`; every row keeps the bits of the m8 kernel it replaces, so no logit moves.
  The LM head stays with `DSX_Q6K_HEAD_OPT`, and a forced `DSX_Q6K_HMMA_BN` keeps its m8 kernel.
- Wave 12C: `DSX_WAVE12C` (default 1; 0 is the Wave 11 kernels and the per-layer upload; `merge` and `desc` switch one change each) adds two kernels to `nvidia/src/kernels/batch32_kernels.cuh`:
  `sparse_attn_merge_rf_batch12c` loads the S (m, l) pairs of a (stream, head) once, computes the S weights `expf(m_z - M)` once and issues the dim loads 8 splits ahead, with the sums and the epilogue of `sparse_attn_merge_rf_batch` in its order (same bits).
  `kv_norm_rope_store_batch12c` takes the 40-byte attention descriptors of up to 32 streams as a by-value kernel argument (`BatchAttnPack`, 1,280 B, new `Arg::Raw` in `nvidia/src/gpu.rs`) and block s stores them to the device buffer the tile and merge kernels read, in place of a `cuMemcpyHtoDAsync` before the launch: 40 fewer copy-engine round trips a step on the decode stream.
  `ptxas` sm_75 (nvcc 12.6): the new kernels have 0 spills (merge 61 registers, store 31), and the SASS of the 194 earlier kernels is unchanged.
- Isolated on an RTX 2080 Ti (`test_q6k_k512_all_shapes` and `gpu_wave12c_merge`, 6 runs, medians; weights cycled out of the L2), per call, Milestone 11 kernel against the `DSX_Q6K_K512=1` pick:

| matrix | B = 1 | B = 4 | B = 8 |
|---|---|---|---|
| `kv` | 17.0 to 13.2 us (1.29x) | 17.0 to 13.4 us (1.27x) | 17.7 to 14.2 us (1.25x) |
| `q_a` | 23.0 to 19.6 us (1.17x) | 23.6 to 20.2 us (1.17x) | 24.1 to 21.2 us (1.14x) |
| `sh_gate` / `sh_up` | 29.2 to 22.4 us (1.30x) | 29.6 to 23.2 us (1.28x) | 30.1 to 24.5 us (1.23x) |
| `o_a` (8 groups) | 57.4 to 55.9 us (1.03x) | 59.2 to 57.2 us (1.03x) | 61.8 to 58.7 us (1.05x) |
| `o_b` | 73.3 to 69.2 us (1.06x) | 75.2 to 70.6 us (1.06x) | 78.2 to 72.1 us (1.08x) |
| `q_a` + `kv` pair | 23.9 to 17.1 us (1.40x) | 24.2 to 17.5 us (1.38x) | 24.4 to 18.2 us (1.34x) |
| `sh_gate` + `sh_up` pair | 59.2 to 42.5 us (1.39x) | 60.6 to 43.9 us (1.38x) | 62.0 to 45.0 us (1.38x) |
| `q_b`, `DSX_Q6K_K512=2` (`k512t`) | 68.8 to 97.4 us (0.71x) | 71.8 to 100.8 us (0.71x) | 75.5 to 103.7 us (0.73x) |
| `idx_q_b`, mode 2 (`k512t`) | 21.1 to 29.2 us (0.72x) | 21.4 to 29.9 us (0.71x) | 21.8 to 30.5 us (0.71x) |
| `sh_down`, mode 2 (`k512t`) | 20.7 to 25.4 us (0.82x) | 21.1 to 26.0 us (0.81x) | 21.9 to 26.6 us (0.82x) |

  The dense Q6 GEMMs of one step sum to 14.16 against 12.91 ms at B = 1 (-1.24, 8.8%), 14.57 against 13.26 at B = 4 (-1.27, 8.8%) and 15.11 against 13.73 at B = 8 (-1.40, 9.2%).
  Mode 2 is slower at every B (14.43, 14.78 and 15.22 ms): the `k512t` tail kernels lose 0.71x to 0.82x, so `DSX_Q6K_K512=2` is not the default.
- Isolated on the same card (`gpu_wave12c_merge`, medians of 6 runs):
  `descriptor_cost`, 40 layers: the descriptor upload plus window store alone is 0.55 against 0.20 ms at B = 4 (-0.34 ms) and 0.46 against 0.14 ms at B = 8 (-0.32 ms); with a 1 MB copy on the side stream before every layer it is 4.16 against 0.15 ms at B = 4 (-4.00 ms) and 4.18 against 0.17 ms at B = 8 (-4.03 ms).
  `merge_cost`, 40 layers: the 12C merge is neutral: B = 8 S = 8 22.8 against 23.2 us (0.98x), S = 16 38.5 against 38.7 us (1.00x), S = 40 85.2 against 83.1 us (1.03x); B = 4 S = 8 5.7 against 6.1 us (0.94x).
- Parity.
  With static placement (`DSX_ADAPT=0`, 32 tokens) the tokens of stream 0 are identical at B = 1, 4 and 8 on all 5 legs: `DSX_Q6K_K512=0 DSX_WAVE12C=0` (twice), `=1` with `WAVE12C=0`, `=2` with `WAVE12C=0`, `=0` with `WAVE12C=1`, and the shipped defaults (sha12 `bcfb81ab0eed` at B = 1, `e9b64aad61a2` at B = 4 and 8, the same as Wave 12A's).
  In the `-n 64` static legs below they equal Wave 10's, 11's and 12A's (sha12 `ffbfe293f500`).
- Counterbalanced on Maya-XS (`IQ1_S`, 8 KV slots, `DSX_IQ1S_REPACK=auto`, `DSX_PCIE_OFFLOAD=0`, `DSX_POOL_SMT=1`, `DSX_BATCH_PROF=1`, the warmed tier restored before and after every leg, a 36-thread DRAM read of 55.2 GB/s (gate 50) before every leg, 90 s cool-downs, order A B B A, one binary):
  A is `DSX_Q6K_K512=0 DSX_WAVE12C=0` (Milestone 12A's behaviour), B is the shipped defaults (`DSX_Q6K_K512=1 DSX_WAVE12C=1`).
  `bench-batch` legs, aggregate tok/s in run order, mean of 2 legs per variant:

| case | A | B | change |
|---|---|---|---|
| B = 8 one prompt on every stream, `-n 32` | 182.69 / 182.52 (182.61) | 188.79 / 189.65 (189.22) | +3.6% |
| B = 4 static placement, `-n 64` | 64.79 / 64.01 (64.40) | 64.59 / 65.33 (64.96) | +0.9% |
| B = 8 static placement, `-n 64` | 78.78 / 77.69 (78.23) | 78.73 / 78.82 (78.78) | +0.7% |
| B = 4 divergent, `-n 64` | 85.63 / 84.14 (84.88) | 85.37 / 88.62 (87.00) | +2.5% |
| B = 8 divergent, `-n 64` | 101.41 / 88.97 (95.19) | 89.72 / 88.94 (89.33) | -6.2%, not resolved |

  The B = 8 divergent legs follow the CPU's share of the picks and not the variant (16.6% and 20.2% against 20.1% and 20.4%, three different token streams), so that row says little about the code; the B = 4 divergent legs have identical tokens on all 4 runs.
  On the same-routing legs the four token streams agree except the second A leg, which differs at token 29 (CPU picks 9.6% against 9.4%).
  A quick 2-leg check of `DSX_WAVE12C=desc` against `=1` at B = 8 same-routing (with `DSX_Q6K_K512=1`) gave 190.03 and 189.65 against 189.80 and 189.50 tok/s (-0.1%, inside the noise), so the default stays `1`.
- `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 1 cold and 1 warm sequential request, then 8 concurrent Rust requests, `max_tokens` 128, temperature 0), 2 legs per variant:

| | A | B | change |
|---|---|---|---|
| burst aggregate tok/s with prefill and tail | 86.94 / 83.01 (85.0) | 88.33 / 88.34 (88.3) | +3.9% |
| median / maximum time to first token | 1.649 / 1.653 s and 1.669 / 1.670 s | 1.676 / 1.678 s and 1.667 / 1.668 s | equal |
| prefill per request | 1,323 and 1,324 ms | 1,342 and 1,339 ms | equal |
| median decode step at B = 8 | 52.4 / 52.4 ms | 51.3 / 52.7 ms | inside the spread |
| HTTP 200, answer is a Rust `fn` | 8 of 8, 8 of 8 | 8 of 8, 8 of 8 | |

  The answers differ between legs of the same variant (adaptive placement and batch timing), so the first characters are not a parity check here.
- In situ (`nsys`, B = 8, one prompt on every stream, the last 16 of 48 steps, order A B B A, nsys on): wall 43.80 and 44.61 ms a step against 44.19 and 42.55; GPU0 kernel time 35.39 and 35.31 ms against 34.73 and 34.82 (-0.57 ms); GPU0 idle 8.81 and 9.63 ms against 9.73 and 8.13; GPU0 launches 1,650 and cuLaunchKernel 1,810 in every leg.
  Per kernel per step (A mean against B mean):

| kernel | A | B | change |
|---|---|---|---|
| dense Q6 GEMMs (40 layers and the head) | 14.09 ms | 13.49 ms | -0.60 ms |
| `sh_gate` + `sh_up` pair (40 calls) | 2.47 ms (61.6 us a call) | 2.01 ms (50.2 us) | -0.45 ms, 1.23x |
| `q_a` + `kv` pair (40 calls) | 1.00 ms (24.8 us) | 0.78 ms (19.3 us) | -0.22 ms, 1.29x |
| `o_a` (40 calls, 8192 rows) | 2.51 ms (62.3 us) | 2.49 ms (61.9 us) | -0.02 ms |
| `o_b` (40 calls, 5120 rows) | 3.03 ms (75.4 us a call) | 3.09 ms (76.7 us) | +0.07 ms, no gain in the step |
| `sh_down` (40 calls, 5120 rows) | 0.89 ms (22.2 us a call) | 0.91 ms (22.2 us) | unchanged (mode 1 keeps m8) |
| `q_b` (40 calls, 32768 rows) | 3.04 ms (75.9 us) | 3.04 ms (75.9 us) | unchanged (mode 1 keeps m8) |
| LM head (`k512` r32, 1 call) | 1.058 ms | 1.059 ms | unchanged |
| `sparse_attn_merge_rf_batch` / `_batch12c` (40 calls) | 1.93 ms (48.2 us) | 1.87 ms (46.8 us) | -0.055 ms, 1.03x |
| `kv_norm_rope_store_batch` / `_batch12c` (40 calls) | 0.138 ms (3.5 us) plus 40 x 320 B HtoD | 0.154 ms (3.9 us), no copy | |

  The isolated 1.40 ms of dense GEMM saving does not carry in full: in the step the two pair kernels give -0.67 ms, `o_a` is flat and `o_b` loses about 0.07 ms (its isolated 1.08x did not show).
  Wave 12C's descriptor change removes 40 HtoD copies a step (GPU0 memcpy calls 87.0 against 47.1, `cuMemcpyHtoDAsync` 206 against 166) and the GPU0 gap into `kv_norm_rope_store_batch` falls from 1.19 and 1.00 ms to 0.022 and 0.023 ms (-1.07 ms): those copies queued on the decode stream behind the swap stream's 1 MB DMA, as the isolated `descriptor_cost` with a side-stream copy predicted.
  The gap into `repack_expert` does not move (2.93 and 3.34 against 3.66 and 3.00 ms), and the merge kernel's -0.055 ms matches its neutral isolated timing.
  The wait before `combine_post_rows` moves with the CPU's pick share (6.5% and 6.9% on the A legs against 8.1% and 6.4% on the B legs), so the idle difference between the legs is mostly that.
- Status, on 2x RTX 2080 Ti: `cargo test -p dsx --lib --features cuda` 198 of 198, `dsx-core` 95 of 95 (79 unit, 1 native-quant, 14 server, 1 t16 golden), `gpu_turing_custom` 15 of 15, `gpu_wave12c_merge` 2 of 2, `gpu_expert_fast` 7 of 7, `gpu_packed_prefill` 1 of 1, `gpu_wave10a_fusion` 2 of 2, `gpu_batch_sample` 2 of 2, `gpu_pcie_offload` 6 of 6.

### Wave 13P: a prefill layer's CPU share balances against every streaming link, one window per expert, and an early copy kick on Maya-XS (`--parallel 8`)

- `DSX_PREFILL_OPT` (default 1; `0` restores Milestone 12BC's prefill, including its 512-token CPU-share cap). With it on (`nvidia/src/gpumodel/prefill.rs`):
  - `cpu_share` balances a layer's nonresident experts against every link that streams (the main GPU's link and the streaming aux GPUs' links), not the main GPU's link alone, and stops where the layer's longer side stops shrinking.
  - An IQ1_S expert the 2-bit shadow covers is charged the R2 kernel's cost (`DSX_PRE_CPU_US_R2`, default 250 us per expert-token; `DSX_PRE_CPU_US` still wins when set).
  - `pack_cpu_windows` keeps each expert's tokens in one job window, so the CPU reads an expert once instead of once per 16-row window its tokens fell in.
  - `prefill_kick` queues each GPU's first streamed experts' copies as soon as the layer's split is known, from the pinned arena; order and bits do not change.
  - `DSX_PREFILL_CPU_MAX_N` defaults to 1024 with the switch on and 512 with it off.
- No GPU kernel changed: `iq1s_gemm_hmma75_*` already reads its codebook with LDS (77 / 164 / 220 registers, 0 spills).
- `iq1s_gemm_hmma75_probe` (fused against `dequant_f16_iq8` + cuBLAS; gate/up 2304 x 5120 and down 5120 x 2304): 2.76x / 3.87x at 16 tokens, 2.19x / 3.34x at 32, 1.93x / 2.31x at 64, 1.18x / 1.29x at 128, 0.92x / 1.17x at 256.
- `test_iq1s_gemm_hmma75_accuracy_edges_and_speed`: 17 cases, worst nrms 3.44e-4 against the exact decode (cuBLAS path 2.08-2.35e-4).
- Single-sequence prefill on 2x RTX 2080 Ti (Maya-XS IQ1_S, arena 120 GB, 8 KV slots, in-process off / on / on / off legs after a warm-up each):

| case | off ms (tok/s) | on ms (tok/s) | on/off | logits nrms |
|---|---:|---:|---:|---:|
| 32 x 1 | 481 (66) | 477 (67) | 0.99 | 1.93e-1 |
| 256 x 1 | 1560 (164) | 1067 (240) | 0.68 (1.46x) | 1.08e-1 |
| 512 x 1 | 2262 (226) | 1379 (371) | 0.61 (1.64x) | 7.46e-2 |
| 1024 x 1 | 2451 (418) | 1876 (546) | 0.77 (1.31x) | 7.86e-2 |
| 4096 x 1 | 4119 (994) | 4019 (1019) | 0.98 | 2.23e-2 |
| 8 x 32 packed | 1931 (133) | 1318 (194) | 0.68 (1.47x) | 3.80e-1 |

- Planner sweep (`DSX_PRE_CPU_US_R2`, on/off wall ratio at N = 256 / 512, separate processes): 150 us 0.656 / 0.598; 200 0.657 / 0.596; 250 0.681 / 0.613; 350 0.711 / 0.631; 450 0.740 / 0.654.
  150-200 measured 1.6-3.7% better than 250, below the 5% bar, so the default stays 250.
- `DSX_PREFILL_CPU_MAX_N=1024` at N = 1024: 1876 ms against 2391 ms at cap 512 (1.27x; Milestone 12BC with the switch off and cap 512 measured 2451 ms).
  At N = 4096 the on leg measured 4021 ms against 4051 ms at cap 512 (parity).
  Legacy CPU share at 1024 with cap 1024 measured 3394 ms, so the default cap follows the switch.
- Real CPU wait (`prefill moe . wait CPU experts`) on the on legs was 0 ms at 256 / 512 / 1024 / 4096 against 603 / 972 / 39 / 36 ms with the switch off.
  The planner balanced estimated CPU against links at 560 / 560, 660 / 662, 773 / 776 and 117 / 118 ms at 24.0 GB/s aggregate (two measured 12.0 GB/s links), carrying 13.45, 15.90, 18.63 and 2.83 GB; over the moe time that is 15.0, 14.3 and 13.0 GB/s effective at 256 / 512 / 1024.
  `prefill_moe` at 512 fell 1999 to 1114 ms, the whole wall gain (2262 to 1379 ms).
  `router+shared+aux ship` (packing and the x download) rose 165 to 195 ms; the sub-marks overcount by the shared expert's 44 ms overlap, so the unprofiled per-window pageable `scatter_add` htod tail sits inside the shared expert's own time and shows no host overhead.
- Live `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 8 concurrent Rust prompts, max_tokens 128, A-B-B-A, 90 s cool-downs):

| leg | burst tok/s | tokens / wall s | TTFT median / max s | prefill_ms median / max | B = 8 step median / max ms | HTTP 200 |
|---|---:|---|---|---:|---|---|
| A1 | 87.73 | 664 / 7.57 | 1.679 / 1.680 | 1348 / 1348 | 51.3 / 63.0 | 8/8 Rust `fn` |
| B2 | 87.42 | 635 / 7.26 | 1.440 / 1.443 | 1031 / 1031 | 52.7 / 63.5 | 8/8 Rust `fn` |
| B3 | 91.31 | 663 / 7.26 | 1.415 / 1.418 | 1036 / 1036 | 50.5 / 60.2 | 8/8 Rust `fn` |
| A4 | 88.31 | 668 / 7.56 | 1.686 / 1.689 | 1340 / 1340 | 52.5 / 68.5 | 8/8 Rust `fn` |

  A mean `prefill_ms` 1344 against B 1034 (-23%, 1.30x); TTFT 1.68 against 1.43 s.
  Burst tok/s tracked completion tokens, which varied 635-668 per leg because greedy EOS flipped on the prefill rounding change.
  No leg left a `dsx-server` process or a held GPU.
- Decode sanity (static placement, same-routing, 32 steps): B = 1 36.57 tok/s at 27.3 ms a step on A against 36.37 at 27.5 on B; B = 8 195.74 tok/s at 40.9 ms against 196.27 at 40.8.
  Greedy tokens diverge from the first token because the prompt prefill logits differ by rounding on a 1.5-bit model; no decode kernel changed.
- `gpu_packed_prefill` passes. The layer 14 carry (scores) bound was a floor-sample cliff: the serial floor was 0.0542 with the switch off and 0.0386 with it on while packed against serial measured 0.302 and 0.136; with CPU share off the floor was 0.0114 and the packed difference 0.1193.
  Carry rows now get the not-unrelated bound (0.8) like the logits (the test's module doc records these numbers).
- Status: `cargo test --release -p dsx --features cuda --lib` 205 of 205; `dsx-core` all passed; `prefill_opt_parity` off against off 0.00e0, on against off 9.91e-2; `gpu_packed_prefill` 1 of 1; `test_iq1s_gemm_hmma75_accuracy_edges_and_speed` passed.

### Wave 14A: the batched attention's 32-row split partition and the grouped `hc_part_fin14a`

- `DSX_WAVE14A` (default `1`, read once as `(split, kernel)`): `0` neither (the Wave 13P baseline, the A/B switch), `split` or `kernel` one of the two changes, `1` (or unset) both.
- Attention splits (`nvidia/src/gpumodel/batch.rs`, `batch_attn_splits`): a chunk of streams whose 32-row tile grid (`chunk_streams` x `n_heads / 16` x `ceil(rows / 32)`) still holds two waves of the tile kernel's 3 blocks per SM (2 x 3 x 68 = 408 blocks) runs 32-row splits in place of `attn_splits`' 16-row ones.
  `sparse_attn_tile75_batch` already takes a split count sized for 32-row tiles, so at B = 8 with 640 rows (window 128 + top-512) the partials go from 40 splits / 42.1 MB to 20 splits / 21.1 MB.
  The split boundaries differ from the 16-row partition, so those rows' attention output matches the single-token step to the last bits of the online-softmax sums (nrms 1.35e-6 at 640 rows, 0 at 320 / 256 / 128 rows), not bit for bit; greedy tokens were identical on every run measured.
  With `DSX_ATTN_TILE16=0` both paths already use 32-row splits and nothing changes.
- `hc_part_fin14a` (`nvidia/src/kernels/wave10a_kernels.cuh`, `HCPF_GROUP`): 8 dots per block (4 groups of 8, the last the sum of squares) in place of 1, so each block reads its h slice once for 8 dots; the same partials and bits as `hc_part_fin` (60 launches bit-identical).
  It runs only from B = 4 rows (`hc_part_fin14a_for`): 48 registers, 0 spills at sm_75, 4 x B x 8 blocks.
  Isolated cost (gpu_wave14a `hc_part_fin_cost`): B = 1 13.4 us a call against 9.0, B = 4 15.4 against 15.9, B = 8 20.1 against 25.2.
  In situ nsys at B = 8 (80 calls a step): 2.068 -> 1.722 ms a step (-0.35 ms, 21.5 us a call).
- In situ nsys, B = 8 same-routing adaptive (Maya-XS, 8 KV slots, 48 steps, last 16 = steady state, A B B A, A = `DSX_WAVE14A=0`, B = default 1):

| leg | window ms/step | GPU0 kernel ms/step | GPU0 idle ms | hc_part_fin / 14a ms/step | tile ms/step | merge ms/step |
|---|---:|---:|---:|---|---:|---:|
| A1 | 44.22 | 34.86 | 9.66 | hc_part_fin 2.068 | 4.164 | 1.875 |
| B2 | 43.39 | 34.56 | 9.15 | hc_part_fin14a 1.722 | 4.170 | 1.874 |
| B3 | 44.34 | 34.59 | 10.11 | hc_part_fin14a 1.727 | 4.170 | 1.874 |
| A4 | 44.72 | 34.94 | 10.15 | hc_part_fin 2.075 | 4.172 | 1.874 |

  On the 152-token benchmark prompt (positions 152-199) the attention has 128 window + up to ~200 compressed rows, so the 32-row grid is at most 8 x 4 x 11 = 352 blocks < 408 and split never fires: the tile grids (z in 8..21) and tile/merge times are identical in A and B.
- Long-context check, 4096-token prompt at B = 8 static same-routing (`DSX_ADAPT=0 DSX_BENCH_SAME=1`, 640 rows, A = `DSX_WAVE14A=0`, B = `DSX_WAVE14A=split`):
  nsys shows split firing on the 38 compressed layers: `sparse_attn_tile75_batch` grid 8 x 4 x 40 at 238.3 us against 8 x 4 x 20 at 186.9 us, `sparse_attn_merge_rf_batch12c` 89.2 against 52.0 us = 88.6 us a layer, 3.37 ms a step of GPU0 kernel time; tokens identical (s0 hash a42003c08f0a in all four legs).
  End to end that step is CPU-expert bound (77.3% CPU picks, CPU busy 97% of the 100-117 ms step), so the decode wall did not move (68.52 / 81.04 / 68.29 / 79.30 tok/s A B B A, legs alternating slow/fast with host CPU throughput independent of A/B).
- End-to-end decode A B B A on Maya-XS (8 KV slots, `DSX_IQ1S_REPACK=auto DSX_PCIE_OFFLOAD=0`, 90 s cool-downs, 55.2 GB/s DRAM gate every leg, tier restored before and after every leg; A = `DSX_WAVE14A=0`, B = default 1):
  - B = 8 same-routing static (`DSX_ADAPT=0 DSX_BENCH_SAME=1 --streams 8 -n 32`, tokens identical, CPU picks 10.1% in all legs): A 197.14 / 193.30 (mean 195.22) against B 194.08 / 194.93 (mean 194.50) tok/s, -0.4% (inside the leg spread; the isolated kernel saving is 0.35 ms of a ~41 ms step).
  - B = 8 same-routing adaptive: 195.40 / 196.65 against 198.77 / 193.48 tok/s, +0.1%.
  - B = 4 divergent: 88.77 / 91.98 against 90.47 / 86.91 tok/s, -1.9% (CPU picks differ per leg).
  - B = 8 divergent: 97.74 / 99.37 against 101.65 / 99.75 tok/s, +2.2% (CPU picks 17.4-18.1%).
  - B = 1: 34.26 / 35.20 against 34.33 / 34.30 tok/s, -1.2% (one A leg ran 4.2% CPU picks).
  - Screening (B = 8 static same-routing, 2 legs each): `0` 192.45 / 193.60, `split` 191.60 / 195.82, `kernel` 193.83 / 198.43, `1` 198.23 / 199.13 tok/s; `split` is a no-op on this prompt, and the leg spread is about +-1.5%.
  The 200+ tok/s target was not reached: the static same-routing decode stays at 194-199 tok/s (the Wave 13P decode sanity recorded 196.27).
- Live `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 8 concurrent Rust prompts, max_tokens 128, A B B A):

| leg | burst tok/s | TTFT median s | prefill_ms median | B = 8 step ms median | HTTP 200 |
|---|---:|---:|---:|---:|---|
| A1 | 87.49 | 1.444 | 974 | 51.4 | 8/8 Rust `fn` |
| B2 | 87.79 | 1.418 | 1018 | 52.9 | 8/8 Rust `fn` |
| B3 | 90.93 | 1.421 | 1032 | 51.5 | 8/8 Rust `fn` |
| A4 | 87.63 | 1.428 | 1029 | 52.4 | 8/8 Rust `fn` |

  Means A 87.6 against B 89.4 tok/s (+2.1%), TTFT 1.436 against 1.419 s, B = 8 step 51.9 against 52.2 ms; all legs 8/8 HTTP 200 with coherent Rust `fn`.
- Status: `cargo test --release -p dsx --features cuda --lib` 209 of 209; `dsx-core` 79 unit + 1 native_quant + 14 server + 1 t16 golden; `gpu_wave14a` 3 parity passed + 2 ignored timing passed; `gpu_turing_custom` 15; `gpu_wave10a_fusion` 2; `gpu_wave12c_merge` 2; `gpu_batch_sample` 2; `gpu_expert_fast` 7; `gpu_pcie_offload` 6; `gpu_packed_prefill` 1; all passed.
  Gate check on the rebuilt binary: B = 4 launches `hc_part_fin14a` (1280 calls in 16 steps), B = 1 takes the single-token path (`hc_part` + `hc_reduce_finish`, no `hc_part_fin14a`).

### Wave 14P: prefill_moe ev_dl_done wait, conservative aux shipping, opt2 gating, tuned R2/cap defaults

- `ev_dl_done` race in `prefill_moe` (`nvidia/src/gpumodel/prefill.rs`): `dl_started` records whether the par-stream copy
  was queued; `cpu_job` waits on `ev_dl_done` before reading `x32_host`, and if no CPU job took the copy the layer syncs
  `ev_dl_done` before returning. A later layer no longer overwrites x while the copy is still in flight.
- `aux_maybe` is now conservative: x is shipped when an aux GPU holds any of the layer's experts (even with an empty
  streaming ring) or a streaming aux ring exists and some expert is no GPU's resident one.
- Opt gating: `PrefillBufs::o2()` and `prefill_opt2() && PrefillBufs::opt()` gate allocation and every overlap path on
  `DSX_PREFILL_OPT`, so `DSX_PREFILL_OPT=0` restores the Wave 12BC config (cap 512, legacy planner) and
  `DSX_PREFILL_OPT2=0` restores the Wave 13P/14A defaults (cap 1024, R2 250, no overlap) in-process and by env.
  `nvidia/tools/prefill_opt_host.sh` still compiles (`prefill_opt2()` moved inside the host-planner extraction region);
  7 of 7 planner tests pass.
- `attn.rs` is back to the `9c4f895` state: `DSX_ATTN_FAST` is rejected (1-2% faster in the probe for a 7-10% logits nrms change;
  top-1 identical on every measured shape).

Tuned defaults (Maya-XS, opt2 on, `DSX_PROBE_NS` 256/512/1024/4096, `prefill_opt_probe` on-legs):
- `DSX_PRE_CPU_US_R2=150` (default 250): wins at 256 (1000 vs 1063 ms), 512 (1296 vs 1398), 1024 (1740 vs 1912) and
  packed (1245 vs 1325). R2 125 wins 256/512/packed only; at 4096 R2 200 is 1.2% ahead only (3410 vs 3369 ms).
- `DSX_PREFILL_CPU_MAX_N=4096` (default 1024): at 4096, cap 4096 gives 3410 ms (1201 tok/s) vs 3704 ms (1106 tok/s)
  for cap 2048 (1.086x). Cap 2048 loses at every other size.
- IQ1_S gate/up fused-HMMA dispatch cap at 128 tokens was tested and rejected: 4096 on 3392 ms (vs 3410 baseline) is -0.5%
  inside the spread, the cap changes the GEMM path and is shape-specific; Wave 13P probe interpolates fused ahead up to
  about 216 tokens.

Counterbalanced A-B-B-A (A = `9c4f895`, B = Wave 14P default), on-leg means of the two legs each; each leg's own
on/off ratio in parentheses:

| case | A on ms (tok/s) | B on ms (tok/s) | B vs A | A on/off | B on/off | logits nrms A / B |
|---|---:|---:|---:|---:|---:|---:|
| 32 x 1 | 475.5 (67.3) | 444.0 (72.1) | -6.6% | 0.98 | 0.92 | 1.93e-1 / 1.91e-1 |
| 256 x 1 | 1055.5 (242.5) | 1001.0 (255.7) | -5.2% | 0.67 | 0.64 | 1.08e-1 / 1.10e-1 |
| 512 x 1 | 1347.5 (380.0) | 1296.0 (395.1) | -3.8% | 0.59 | 0.57 | 7.46e-2 / 7.85e-2 |
| 1024 x 1 | 1827.5 (560.3) | 1739.0 (588.8) | -4.8% | 0.76 | 0.72 | 7.86e-2 / 7.71e-2 |
| 4096 x 1 | 3950.0 (1037.0) | 3397.5 (1205.6) | -14.0% | 0.98 | 0.84 | 2.23e-2 / 6.54e-2 |
| 8 x 32 packed | 1298.5 (197.2) | 1240.5 (206.4) | -4.5% | 0.67 | 0.64 | 3.80e-1 / 2.43e-1 |

Notes: B is faster at every size; the gap is largest at 4096 (B uses all 40 visits, 53.8% CPU share, est CPU
848.9 ms vs links 857.3 ms) and smallest at 32. The on/off logits nrms is unchanged (1.93e-1, 1.08e-1, 7.46e-2,
7.86e-2, 2.23e-2, 3.80e-1), so opt2 changes no bit; `prefill_opt_parity` with `DSX_PREFILL_CPU=0` is bit-exact
(off/off 0.00e0, on/off 0.00e0).

Decode sanity (`DSX_ADAPT=0 DSX_BENCH_SAME=1`, 32 steps, static placement): with the planner neutralized
(B binary + `DSX_PRE_CPU_US_R2=250 DSX_PREFILL_CPU_MAX_N=1024`) the s0 tokens are identical to A at B = 1
(sha 57036b801407) and B = 8 (sha b3f163cced3f) with the same speed, so the overlap path changes no bit.
Default B (R2 150) diverges from the first token because the 153-token bench prompt's CPU share differs in the last bits
(as in Wave 13P); decode step time is at parity or slightly faster (B=1 +0.3%, B=8 +2.9%).

Full tables (screening, live server, profiler, rig state) are in `logs/wave14p-hw/RESULTS.md`.

### Wave 15A: the aux expert exchange without copies and the router-overlapped `x` publish

Baseline profile (303e45a, B = 8 same-routing static, nsys): GPU0 does 1626 launches a step and only 7 memcpys
(0.096 ms/step: step-start `h` 655 KB, `tokp`, `pos`, `mix_f(1)`, two Engram row uploads of 196 KB and the 64 B picks
D2H; Wave 12C already removed every per-layer GPU0 HtoD). The remaining copy cost is on GPU1: 160 memcpys/step,
1.189 ms/step, four per layer (`sel`, `wts` and `x` host -> device, `y_aux` device -> host) in `run_aux_plan`,
each with a copy-engine/compute handoff. GPU1's layer runs ~259 us from `publish_route` end to its last copy out
while GPU0 reaches the combine wait ~101 us after publish, so the per-layer GPU0 idle (`sh_down -> combine_post_rows`
6.46 ms/step) is GPU1's tail.

`DSX_WAVE15A` (default `1` = `pub` + `y`; `0` is the A/B baseline; words `x`, `y`, `pub` select individually):

- `pub`: the batched step's `x` [B][5120] f32 copy to the exchange leaves `publish_route` (new `copy_x` argument in
  `dsx.cu`) and runs on GPU0's `par` stream, forked at `moe_fast_rows` entry beside the router `gate_w` GEMV and
  `topk` (hidden under those ~26 us), then raises a new exchange flag `XREADY` (`handoff.rs`, word `NTOK + 12`) on
  the par stream; the main stream waits its event just before `publish_route`, and the aux GPU waits `XREADY` and
  starts its `x` copy there. Under `DSX_DEFER` the copy still waits for the CPU's `XACK` of the previous layer's `x`.
  Batched decode rows 2..=32; longer batches keep the in-kernel copy.
- `y`: `moe_down_fast` and `moe_down_fast_iq1s` (`expert_fast.cuh`) take a new `sys` argument; with `sys = 1`
  (`GpuExperts::run_device_fast_host`, `experts.rs`) they write `out` straight into the exchange's aux slot behind one
  `__threadfence_system()` after a block barrier (the `publish_route` pattern), and the `y_aux` DtoH is skipped.
  Same kernels and bits for a fast (repacked) store, non-T16 layer and at most `MAXT` rows; Dense-TP2 is unchanged.
- `x` (opt-in, off by default): `quant_act` reads `x` straight from the exchange. Wins ~0.3 ms/step alone
  (`scr-x`) but loses once `pub` hides the copy (wait median 104.9 against 96.9 us), so it is not shipped in the
  default. A direct mapped-host `sel`/`wts` read was measured and rejected (GPU1 `moe_gu_fast_iq1s` +23 us/layer
  reading `wts` over PCIe).
- `o_b` (5120 x 8192, r16) returns to `q6k_gemm_hmma75_m8_r16` (`q6k_dense_k512_kernel` keeps m8_r16 for
  `bn == 16 && k >= 8192`): in situ nsys, 40 calls/step over 8 steps, 3.014 ms/step (75.35 us/call) against
  3.078 ms/step (76.95 us/call) for `m8_r16_k512`, strictly faster by 0.064 ms/step.
- CUDA graphs were assessed and not added: of the 8.88 ms/step GPU0 idle, 6.46 ms is stream flag waits, 0.77 ms is
  the host's Engram `RowGather::wait()`, 0.53 ms is inter-step host turnaround and only 1.02 ms/step is the 1585
  launch gaps (~0.64 us each). A full-step graph is blocked by per-step dynamic arguments (40 x 1280 B by-value
  attention descriptors, growing attention split and indexer/top-k grids, `publish_route` `seq`, stream wait/write
  values, par/aux cross-stream events); updating >= 200 nodes per step via `cuGraphExecKernelNodeSetParams` costs
  more than the ~0.64 us gap saved, and pointer-stable sub-graphs cover at most ~0.2 ms/step of gaps.

Counterbalanced A-B-B-A on one binary (`DSX_WAVE15A=0` against default), 90 s cool-downs, tier restored before and
after every leg, DRAM gate 55.1-55.2 GB/s:

| case | A (tok/s) | B (tok/s) | change | notes |
|---|---:|---:|---:|---|
| B = 8 static same-routing, `-n 32` | 198.65 / 197.70 (198.18) | 201.93 / 204.35 (203.14) | +2.5 % | identical s0 `e899cb5a55c0`, CPU picks 7.8 % all legs; 40.40 -> 39.35 ms/step |
| B = 8 same-routing adaptive, `-n 32` | 187.88 / 192.57 (190.22) | 195.52 / 193.55 (194.54) | +2.3 % | identical s0 `611c6c4073d5`; CPU picks 9.9 / 9.9 against 9.9 / 10.1 |
| B = 1 static, `-n 64` | 36.34 / 36.35 | 36.71 / 36.73 | +1.0 % | 27.5 -> 27.2 ms/step, identical s0 `bddc2673fd21` |
| B = 4 divergent adaptive, `-n 64` | 73.08 / 72.97 | 71.11 / 69.90 | confounded | adaptive CPU pick share A 21.7 / 21.6 against B 22.4 / 23.1 % |
| B = 8 divergent adaptive, `-n 64` | 102.11 / 97.24 | 101.14 / 102.04 | confounded | CPU picks A 17.0 / 18.5 against B 17.6 / 16.9 %, same s0 `006e8908c5ad` |
| `dsx-server --parallel 8`, packed | 87.45 / 94.35 (90.9) | 92.82 / 91.76 (92.3) | +1.5 % | 8/8 HTTP 200 coherent Rust `fn` all legs; TTFT 1.40 against 1.44 s; prefill median 988 against 957 ms |

The Wave 14P `b3f163cced3f` token stream (R2 250 / cap 1024, 10.1 % CPU picks, static same-routing, `-n 32`, same
binary toggle): A 196.52 / 196.78 against B 201.52 / 195.90 tok/s (40.7 against 39.7 / 40.8 ms/step). All four legs
decode the identical stream; B reached 201.52 tok/s in the leg with matched CPU worker time (CPU busy 17.72 against
17.74 / 17.63 ms on the A legs) while the 195.90 leg's CPU worker ran 16 % slower (20.48 ms busy, no CPU code
changed), costing ~1.6 ms/step; with CPU busy matched B is +2.5 %, ABBA mean +1.0 %.

Final nsys A-B-B-A (B = 8 static same-routing, 48 steps, last 16 steady, identical 48-token s0 `101338d3bc91`):
A 42.91 against B 41.10 ms/step window (A 42.51 / 43.31, B 41.56 / 40.64), matched-CPU A1/A4 against B2 42.91
against 41.56 (-3.1 %). GPU0 launches unchanged at 1626/step; GPU0 busy 31.97 against 31.49 ms/step (-0.48:
`publish_route` 14.9 us -> 2.5 us); GPU0 memcpy 7 / 0.096 against 47 / 0.623 ms/step (the 40 par-stream `x` DtoH
copies overlap the router on the copy engine); GPU1 memcpy 160 / 1.195 against 120 / 0.669 ms/step; GPU1 kernels
6.82-6.94 against 6.92-7.02 ms/step; GPU0 wait `sh_down -> combine_post_rows` median 141.2 / 142.1 against
115.5 / 119.5 us (-24 us/layer). Peak VRAM 21342-21488 MiB on every run.

Tests on the final tree: `dsx --lib --features cuda` 210, `dsx-core` 79 + 1 + 14 + 1, `gpu_wave15a` 2 (new:
mapped-host MoE exchange bit-identical to device staging at T = 2 and 8; `publish_route` `copy_x = 0` leaves `XCH_X`
and still publishes), `gpu_turing_custom` 15, `gpu_wave14a` 3 + 2 ignored, `gpu_wave10a_fusion` 2 + 2 ignored,
`gpu_wave12c_merge` 2 + 2 ignored, `gpu_batch_sample` 2 + 1 ignored, `gpu_expert_fast` 7, `gpu_pcie_offload` 6,
`gpu_packed_prefill` 1 + 1 ignored; all passed. Full tables and the baseline profile are in
`logs/wave15a-hw/RESULTS.md` and `logs/wave15a-hw/PROFILE.md`.

### Wave 15B: the hottest experts split by room across the GPU stores, and the Engram gather on one thread

Startup placement (`experts.rs::place`) fills stores in `group` order with the hottest experts of the ranking first.
In the static engine (`DSX_ADAPT=0`) the aux store GPU1 is static (group 0) and the main GPU is adaptive (group 1), so
GPU1 took the hottest 3,082 experts and GPU0 the next 1,930 (Maya-XS IQ1_S, tier `be2f34666353`, 5,012 resident); the
route log showed GPU1 answering 5.02 hot expert-layer hits a layer against 0.67 on GPU0 (`sh_down -> combine_post_rows`
6.46 ms/step in the Wave 15A profile: GPU0 waiting for GPU1's flag). The batched step's other two idle gaps were the
Engram `RowGather::wait()` at layers 1 and 2 (`combine_post_rows -> quant_act_q8_75`, 0.77 ms/step) and the inter-step
host turnaround (`sample_f32_batch -> hc_part_fin14a`, 0.53 ms/step).

`DSX_WAVE15B` (default `1` = `balance` + `engram`; `0` is the 2baefc2 baseline; words `balance`, `gpu0first`,
`interleave`, `interleave=<w>`, `engram`):

- `balance` (`interleave`, `w0 = 1.0`): all stores in one group so the ranking splits in proportion to each store's
  room (GPU0 1,930 / GPU1 3,082 gives GPU0 about 38.5 % of the hottest experts; 2.37 hits a layer against 3.32).
  `gpu0first` puts the main GPU first (measured worse: GPU0 4.16 hits/layer, B = 8 static 195.4 tok/s against 203.4);
  `interleave=<w>` scales GPU0's share. The strategy is for batched decode engines only (`Placement::batch_decode`;
  bench-batch `max_b >= 2`, the batching server engine `max_slots > 1`): a single-token engine keeps the 2baefc2
  split, because there the main GPU's serial stream is the longer path (B = 1 static fell 36.64 -> 35.41 tok/s with
  the balanced split, GPU0-bound; `Placement::batch_decode` restores it with identical tokens).
- `engram`: the batched step's `RowGather` does the prefetch and each layer's row copies on its own thread
  (`prefetch_serial` / `layer_serial`: same rows, same slots) and pins to the helper CPUs other than the aux-enqueue
  CPU (`aux[..len-1]`), instead of spawning two scoped threads per phase (7 spawns a step, time-sliced against GPU1's
  40-layer enqueue on the helper CPU).
- The same experts stay resident (interleave dumps GPU0 1,933 + GPU1 3,078 = 5,011 against 1,930 + 3,082 = 5,012:
  unequal expert sizes round the last expert differently; the resident union differs only by `(28, 97)`, never picked
  in the route dump); same kernels and math. Adaptive swaps and tier moves read the store tables as before; the tier
  snapshot is untouched. The store split (and the one boundary expert on the CPU) decides rounding, so B decodes the
  Wave 15A adaptive same-routing stream (`611c6c4073d5`) where A keeps the static one (`e899cb5a55c0`); each arm is
  deterministic across its legs.
- `turn`: profiled (sync wake 20 us, 107 us host code after the sync, 238 us staging, 64 us HtoD API, 57 us first
  launch) and not shipped; no safe overlap cut won beyond the noise.

Screening (B = 8 static same-routing, `-n 32`, single legs): baseline 203.44 tok/s (39.3 ms/step), `gpu0first` 195.36
(41.0), `interleave` 205.08 (39.0), `interleave,engram` 208.37 (38.4, identical tokens to `interleave`). nsys
(B = 8 static same-routing, 48 steps, last 16 steady): baseline 41.66 -> `interleave` 40.23 -> `interleave,engram`
38.70 ms/step; GPU0 busy 31.51 / 33.30 / 33.28, idle 10.15 / 6.93 / 5.42; GPU0 `sh_down -> combine` wait median
116.8 / 6.3 / 5.4 us; the residual wait is the CPU worker's flag; GPU0 `moe_gu` 0.925 -> 2.047 ms/step and
`moe_down` 0.681 -> 0.782; GPU1 `moe_gu` 3.819 -> 2.815 and `moe_down` 2.961 -> 2.280; Engram gap 1.037 / 1.429 /
0.192 ms/step; turnaround 0.526 / 0.543 / 0.542 ms/step.

Counterbalanced A-B-B-A on one binary (`DSX_WAVE15B=0` against default), 90 s cool-downs, tier restored before and
after every leg, DRAM gate 55.1-55.2 GB/s:

| case | A (tok/s) | B (tok/s) | change | notes |
|---|---:|---:|---:|---|
| B = 8 static same-routing, `-n 32` | 201.54 / 205.67 (203.60) | 209.10 / 202.78 (205.94) | +1.1 % | B stream `611c6c4073d5` (adaptive stream), A `e899cb5a55c0`; CPU picks 7.8 against 9.8 %; nsys -7.3 % |
| B = 8 adaptive same-routing, `-n 32` | 192.04 / 195.74 (193.89) | 195.01 / 194.97 (194.99) | +0.6 % | identical s0 `611c6c4073d5`; placement is the same split, the Engram cut |
| B = 4 divergent adaptive, `-n 64` | 73.94 / 72.15 (73.05) | 72.15 / 73.61 (72.88) | -0.2 % | adaptive drift confounds (A legs differ) |
| B = 8 divergent adaptive, `-n 64` | 100.27 / 95.14 (97.70) | 104.33 / 100.31 (102.32) | +4.7 % | identical s0 `006e8908c5ad`, CPU picks 17.8 / 18.7 against 16.5 / 17.4 % |
| B = 1 static, `-n 64` | 36.54 / 36.58 (36.56) | 36.60 / 36.62 (36.61) | +0.1 % | identical s0 `bddc2673fd21`, CPU picks 8.2 % all legs (final tree, batched-only gate) |
| `dsx-server --parallel 8`, packed | 88.19 / 91.93 (90.1) | 89.1 / 87.99 (88.5) | -1.7 % | within +-4 % burst noise; 8/8 HTTP 200 coherent Rust `fn`; TTFT 1.41 against 1.41 s; prefill 1019 against 1024 ms |

Prefill probe (`prefill_opt_probe`, 1024/4096 x 1 seq and 8 x 32 packed): A against B within +0.2-0.4 % (parity).

Final nsys A-B-B-A (B = 8 static same-routing, 48 steps, last 16 steady): A 41.66 / 41.83 against B 38.65 / 38.70
ms/step window (mean 41.75 -> 38.68, -7.3 %); GPU0 idle 10.23 -> 5.36 ms/step, GPU0 busy 31.52 -> 33.32 (`moe_gu`
0.925 -> 2.054, `moe_down` 0.68 -> 1.30), GPU1 `moe_gu` 3.92 -> 2.78, `moe_down` 3.03 -> 2.27, GPU0
`sh_down -> combine` wait 7.49 -> 3.50 ms/step (median 120.6 -> 5.5 us), Engram gap 1.06 -> 0.24 ms/step, turnaround
0.61 -> 0.57 ms/step. Peak VRAM 21342-21370 MiB on every run.

Tests on the final tree: `dsx --lib --features cuda` 212 (new: `wave15b_parse_words`,
`wave15b_place_split_balances_the_hot_ranking`), `dsx-core` 79 + 1 + 14 + 1, `gpu_wave15a` 2, `gpu_wave14a` 3 + 2
ignored, `gpu_turing_custom` 15, `gpu_wave10a_fusion` 2 + 2 ignored, `gpu_wave12c_merge` 2 + 2 ignored,
`gpu_batch_sample` 2 + 1 ignored, `gpu_expert_fast` 7, `gpu_pcie_offload` 6, `gpu_packed_prefill` 1 + 1 ignored;
all passed. Full tables and the root-cause profile are in `logs/wave15b-hw/RESULTS.md` and
`logs/wave15b-hw/PROFILE.md`.

### Wave 16A: the batched indexer score in one launch (`DSX_WAVE16A`)

The batched decode step ran `indexer_score` once a stream and layer: 64 launches a step at B = 8 (12-26 blocks a
launch on 68 SMs, 19-38 % fill, 10.8 us a call, 0.694 ms/step of GPU0 time). `indexer_score_batch` (dsx.cu) scores
every stream of an indexer layer in one launch: grid `(ceil(max_end / 8), streams)`, block 256 (one warp a
position), and the per-stream descriptors (48 bytes each, up to 32 streams) travel as the kernel argument
(`Arg::Raw`, no HtoD copy, 1536 B under the sm_75 4 KB parameter limit). Positions past a stream's `end` exit at
once; the body and sum order are `indexer_score`'s. The host keeps the per-stream pre-work and runs each stream's
topk on its row after the batch. B = 1, `DSX_BATCH_ATTN=0` or rows that do not fit keep the per-stream
`indexer_score`.

`DSX_WAVE16A` (default `1` = `idx`; `0` = the d8e921f baseline; words `idx`, `comb`):

- `idx` (default): the batched indexer score above. Bit-identical per position (`gpu_wave16a`: 26 cases at B = 1,
  4, 8, mixed ends, `n_vis` equal to / below / above / zero against `n`, edge data, IH 16/32/64) and in situ at
  B = 8 static same-routing (identical s0).
- `comb` (opt-in): `combine_post_rows16a` (wave10a_kernels.cuh), four elements a thread with `float4` loads/stores
  and `ld.volatile.global.v4.f32` of the mapped-host exchange slots, the same expressions in the same order; the
  host gate needs `dim % 4 == 0` and 16-byte alignment (else `combine_post_rows` runs). Bit-identical
  (`gpu_wave16a`: 282 cases) and neutral in situ (1.804 -> 1.776 ms/step, -1.5 %; the 327 KB mapped-host read is
  PCIe-bandwidth bound, not request-size bound), not in the default.
- ptxas sm_75: `indexer_score_batch` 47 registers, 0 spills; `combine_post_rows16a` 64 registers, 0 spills.

nsys (B = 8 static same-routing, 48 steps, last 16 steady): `indexer_score` 64 launches 0.694 ms/step (10.84 us)
against `indexer_score_batch` 8 launches 0.148 ms/step (18.50 us), -0.546 ms/step; window 38.155 -> 37.495
ms/step (-1.7 %); GPU0 busy 33.29 -> 32.72, idle 4.86 -> 4.79; GPU0 kernels 1626 -> 1570 a step;
`combine_post_rows` flat 1.805 -> 1.7985 ms/step; GPU1 busy 5.30 -> 5.28 ms/step; bench within the nsys legs
211.28 / 211.80 against 214.18 / 215.33 tok/s (+1.5 %).

Counterbalanced A-B-B-A on one binary (`DSX_WAVE16A=0` against default, 60 s cool-downs, tier `be2f34666353`):
B = 8 static same-routing -0.8 % (196.81 against 195.28 tok/s, noisy 32-step legs; nsys -1.7 %), B = 8 adaptive
same-routing +1.3 % (193.50 against 196.06), B = 8 divergent adaptive +1.8 % (99.72 against 101.50), B = 1
static -0.2 % (36.44 against 36.38); identical s0 bits in the static cases. `dsx --lib --features cuda` 214
passed on that branch; `gpu_wave16a` 5 (parity 26 indexer + 282 combine cases, gate, two isolated cost tests).

### Wave 16B: half-precision attention split partials, the one-wave 32-row split gate and the spill-free tile (`DSX_WAVE16B`)

`DSX_WAVE16B` (default `1`, read once as `(part16, split32, spill)`): `0` none (the d8e921f baseline); `part16`,
`split32`, `spill` one each; `1` (or unset) all three. Scope: `sparse_attn_tile75_batch`,
`sparse_attn_merge_rf_batch12c`, `batch_attn_splits`; with `0` the d8e921f kernels' SASS is byte-identical
(checked against the archived d8e921f SASS).

- `part16` (`batch32_kernels.cuh`): the tile body is `sparse_attn_tile75_batch_body<PART, SPILLFREE>`; PART 1/2
  (`sparse_attn_tile75_batch16` / `...16b`) store the split numerator normalized by the split's l
  (`acc * (1 / l)`, l = 0 -> 0) as hd half / bfloat16 values, m and l still f32: a row is hd * 2 + 8 = 1032 bytes
  against 2056. `sparse_attn_merge_rf_batch12c16` / `...16b` read each dim pair as one half2 / bfloat162 and merge
  with `w = l_z * expf(m_z - M)`: `L += w; a0 += v.x * w; a1 += v.y * w`, the same z order and epilogue as the 12c
  merge. Accuracy: partial numerator nrms 2.085e-4 and merged a / L nrms 2.026e-4 against the f32 path (gate <=
  1e-3); bfloat16 1.669e-3 / 1.618e-3 (over the gate, documented); zero NaN/Inf on edge cases (large logits, zero
  / negative / +-400 rows, all rows invalid with l = 0, S = 1 and 64, garbage past S). The final `o`'s fake-FP8
  rounding amplifies the ~2e-4 shift to ~4e-3 nrms of the quantized output (`e4m3` boundary crossings), so the gate
  is met on the partials and on the merged a / L, not on the fake-FP8-rounded `o`.
- `split32` (`batch.rs`, `batch_attn_splits_gate`): the 32-row split partition from one wave of the tile kernel's
  3 blocks per SM (`3 * sms` = 204; Wave 14A asked for two, 408). At B = 8 the 152-token prompt's rows 221..329
  (grid 224 / 320 blocks) run half the splits (z 14/15/20/21 -> 7/8/10/11); rows 128 stay 16-row (z 8).
  `DSX_WAVE16B_SPLIT_GATE=0` also halves rows 128: same tile time (3.434 against 3.438 ms), no gain. 32-row
  against 16-row: merged a / L nrms <= 2.9e-4.
- `spill`: `sparse_attn_tile75_batch_ns` / `..._16_ns` walk `for (base = z * per; base < min(nrows, z * per +
  per); base += 16)` in place of keeping the pass count live: ptxas sm_75 80 registers, same smem, 0 B spill / 0 B
  stack (8 B before, 2 STL + 2 LDL); partials bit-identical (8 shapes, B 1/4/8, f32 and half partials).
- Combined (`part16+split32+spill`): tile 3.024 + merge 0.490 = 3.514 ms/step against 6.050 ms (-2.54 ms, -42 %);
  GPU0 kernel time 33.25 -> 30.98 ms/step; partial round trip 1449 -> 383 MB/step.

nsys A-B-B-A (B = 8 static same-routing, 48 steps, last 16 steady; A = `DSX_WAVE16B=0`, B = default, same
binary): window 39.14 -> 34.77 ms/step (-11.2 %), GPU0 kernel 33.37 -> 31.00, GPU0 idle 5.79 -> 3.77, tile
4.184 -> 3.026, merge 1.879 -> 0.491, partial round trip 1449 -> 383 MB/step (-73.6 %).

Counterbalanced A-B-B-A end to end (same binary, 90 s cool-downs, tier `be2f34666353`): B = 8 static same-routing
+13.7 % (171.06 / 199.61 against 211.37 / 210.14 tok/s, 43.45 -> 37.95 ms/step, all legs emit the same 32 tokens);
B = 8 adaptive same-routing +7.3 % (205.63 / 190.05 against 210.47 / 214.03); B = 8 divergent fast-mode +0.4 %
(99.24 against 99.62; A1 was a CPU slow-mode leg); B = 1 static -0.1 % (neutral, the single-stream path does not
use the batch attention kernels); long-context 4096-token prompt 70.70 / 72.24 against 62.31 / 64.08 tok/s with
CPU busy ~98 % of the step under background load from other waves (the isolated 640-row S 20 measurement is 235.2
-> 195.3 us a layer, -17 %, and all four legs emitted the same 32 tokens). Greedy accuracy on the model: baseline,
default and part16-only emit the same 32 tokens; on the nsys sequence part16 first differs at token 27 and
combined at token 17. `gpu_wave16b` 5 parity + 1 ignored timing pass.

### Wave 17: CPU work units, `gemv_bf16_sk` row pairs and `gemv_q8_imma75` 128-bit loads (`DSX_WAVE17`)

`DSX_WAVE17`: `0` = the d8e921f behaviour (the baseline), unset / `1` / `all` = the winning subset (`cpu` +
`gate`), else a comma list of `cpu`, `gate`, `eng`. All three are bit-identical to the kernels they replace.

- `cpu` (default): the CPU expert pool's finer work units. `unit_rows` cuts each phase to `UNIT_ROUNDS = 8` units
  per worker; under `cpu` it uses `UNIT_ROUNDS_W17 = 32`, i.e. gate/up 16 rows and down 8 rows at 18..37 workers
  for 1..12 experts (d8e921f leaves 6-expert layers at 64 / 32 rows on 18 workers and 32 / 16 on 36). `cpubench`
  on the Xeon (64 experts, 6-expert or ne-expert calls streamed from RAM through the 2-bit shadow, interleaved,
  best of 6-8): 18 threads, T = 1: ne = 2 38.2 -> 40.9 R2 GB/s (+7 %), ne = 3 39.1 -> 41.6 (+6 %), ne = 6 43.2 ->
  45.9 (+6 %), ne = 12 49.4 -> 50.1 (+1 %); 36 threads, T = 1: ne = 6 46.0 -> 49.5 (+8 %), ne = 12 47.9 -> 51.5
  (+8 %). A second run at load 5.4 reproduced the gains (+16 % ne = 2, +9 % ne = 6, +6 % ne = 12). The d8e921f
  +12-block T0 prefetch on `rows_iq1_s_r2` remains the best mode (46.0 -> 49.2 at 18 threads).
- `gate` (default): `gemv_bf16_sk` / `gemv_bf16_sk1` -> `gemv_bf16_sk_p2` / `gemv_bf16_sk1_p2`, two rows per
  256-thread block with a 128-thread group per row; each row keeps `gemv_sk_plain`'s thread partition and 4-warp
  reduction order (bit-identical) and the two rows share x in L1 on the SM instead of each block re-reading it from
  L2. On the gate_w shape 384 x 5120, T = 8: 23.07 us/call against 24.78 us (+7 %).
- `eng` (opt-in, not in the default): `gemv_q8_imma75` -> `gemv_q8_imma75_u4`, 128-bit weight and xq loads, each
  64 weights 4 imma8816 with half the B lanes masked per 32-weight group and the same f32 accumulation order.
  Bit-identical, but 2-3 % slower on the rig (486.2 -> 497.1 us/call), so `gemv_q8_imma75` stays.

`gpu_wave17` 2 of 2 pass (parity bit for bit, timings above). In situ B = 8 static same-routing `-n 32` A-B-B-A
(A = `DSX_WAVE17=0`, B = default, identical s0 `611c6c4073d5`): A 205.41 / 200.30 (mean 202.86 tok/s, 39.4
ms/step) against B 207.12 / 206.33 (mean 206.73, 38.7 ms/step), +1.9 %. The b8 divergent `-n 64` run was
confounded by background load from other waves and gave no attribution.

### Wave 17P: prefill round 3 (`DSX_WAVE17P`)

- Scope: `prefill.rs` only. One switch, `DSX_WAVE17P` (read once): `0` / `off` = d8e921f; unset / `1` / `all` = the
  verified winner `r2n`; else a comma list of `prefetch`, `bw`, `r2n`, `pack`. 9 planner unit tests
  (`nvidia/tools/prefill_opt_host.sh`); `gpu_packed_prefill` 1 passed (1 ignored); `prefill_opt_parity` with
  `DSX_PREFILL_CPU=0` bit-exact (0.00e0 / 0.00e0) and default nrms 9.83e-2 against off.
- `r2n` (default): the R2 per-token cost the CPU-share planner charges rises with the layer's rows: 150 us to
  1024 rows, linear to 200 us at 4096 (`r2_rows_scale`); below 1024 rows the planner and its output are
  unchanged. A-B-B-A `prefill_opt_probe` on the final binary (A = `DSX_WAVE17P=0`, B = default, 90 s cool-downs,
  tier `be2f34666353`; on-leg means of two legs, ms): 32 446.0 / 447.5, 256 1004.0 / 1005.5, 512 1309.0 / 1318.5,
  1024 1775.0 / 1796.5 (all four with identical logits nrms on A and B: noise), 4096 3473.5 / 3440.0 (-0.96 %,
  legs A [3497, 3450] against B [3433, 3447]; `wait CPU experts` 136 -> 71 ms in the profiled legs), 8 x 32
  packed 1243.0 / 1248.5.
- `prefetch` (opt-in): the router gives a minority of the 384 experts no token (10 of 210 non-resident experts at
  4096 layer 0; 154 of 271 at 1024 layer 21), so `prefill_prefetch`'s expert-order link picks and running ring
  slot count shifted later experts onto the other link and off the slot queued ahead. With the word,
  `prefill_moe` takes the router-independent split and anchors the ring slot to the fixed list position
  (`ExpQueue.slots`, `slots[e] % ring.len()`; `prefill_kick` and the aux queue use the same). Prefetch hit slots at
  4096 (CPU share off, 528 prefetched): GPU0 91 -> 325 of 528, aux 4 -> 332 of 528; at 1024: 44 / 9 -> 277 / 282.
  Wall unchanged and prefetch runs only with the CPU share off (CPU-off is itself ~13 % slower than the default
  share at 4096), so it stays opt-in.
- `bw` (opt-in): the aggregate link bandwidth the planner credits scaled by the measured effective-rate ratio at
  large row counts (24 -> 18.6 GB/s at 4096); same direction as `r2n`, kept out of the default. `pack` skipped:
  the packed pass's remaining per-sequence projections are under 0.7 ms against ~1245 ms wall at 8 x 32.
- Live `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`), A-B-B-A: 8/8 HTTP 200 and coherent Rust `fn` on every
  leg; packed prefill 1019 / 1023 / 1026 / 1034 ms (means 1026.5 / 1024.5, -0.2 %), TTFT median 1.409 / 1.414 /
  1.403 / 1.407 s.

### Rejected (Wave 16C, Wave 16D)

- Wave 16C (`DSX_WAVE16C`, opt-in words `sh`, `qa`, `oa`, `ob`, `qb`, `idxqb`; the default subset is empty): fused
  Q6 GEMM occupancy and wave variants, all bit-identical or nrms <= 3.14e-7 and opt-in. The pair kernel's grid
  sweep (B = 8: 112 / 204 / 288 / 408 blocks -> 310 / 387 / 367 / 414 GB/s) shows it tops out near 410 GB/s even
  at a full 204-block wave (the lm_head's `m8_r32_k512` reaches 513 in situ), so wave quantization alone cannot
  close the gap; r8 halves bytes in flight per block and loses 13-31 %; split-K ties gate + up (52.7 against
  52.4 us) and loses q_a + kv (28.0 against 24.8 us); PIPE = 2 doubles bytes in flight but trades 6 -> 5 blocks/SM
  on o_b and lost +3.2 % in situ (77.90 against 75.47 us/call). `qb` was a tie (+0.1 %). The d8e921f Q6 schedule
  holds; the null-change A-B-B-A control stayed within +-2 % with identical s0 bits.
- Wave 16D (`DSX_WAVE16D`, all opt-in, default none; all bit-identical): `hctp` (`hc_part_fin16d_tp2` / `_tp4`,
  `hc_part_fin14a` over 2/4 tokens a block) is L2-bound and the grid shrinks to 128 / 64 blocks on 68 SMs: 33.5 /
  56.5 us a call against 25.4 at B = 4 and 37.4 / 57.4 against 32.1 at B = 8, +2.16 ms a step in situ (3.88
  against 1.72). `mdown` (`moe_down_fast16d`, two 16-row tiles a block) uses 167 registers against 96 and 6 blocks
  an SM against 7: 47.6 against 43.1 us a call on GPU0 and 66.2 against 61.1 on GPU1, +0.12 ms a step. `mgu`
  (`moe_gu_fast_iq1s16d` / `moe_down_fast_iq1s16d`, IQ1_S over a pre-extracted 16 KB shared table, 12.6 % fewer
  SASS instructions in the xb loop, 0 spills) is latency-bound on weight loads and the table cuts 5 -> 4 blocks
  an SM: 54.4 against 51.4 us for gate / up and 32.7 against 28.1 for down on GPU0, +0.56 ms a step.

### Combined Milestone 16 (main)

Merged as `--no-ff` merges on top of d8e921f (Wave 15B) from the four verified branches
`feat/wave16a-gpu0-kernel-bw` (f8630a3), `feat/wave16b-sparse-attn` (03430d3), `feat/wave17-cpu-small` (a16db61)
and `feat/wave17p-prefill-r3` (da29678); the only overlaps (`batch.rs`, `gpumodel.rs`, `dsx.cu`) auto-merged with
both switches kept. All four switches default on. The rejected branches (Wave 16C aa1609d, Wave 16D 3fdf1d0) are
not merged.

Clean rebuild of the merged tree (`CUDA_ARCHS=75`, fresh target directory, all sources touched): `dsx` sha256
`21646c4253ba27f1d84453e07818895caab6609cd55ae33acfc329b931507d2d`, `dsx-server` sha256
`bb686895c6cf5c3f718f38307e58cbc37d5195b59a7c07e51e137b227fd734c5`; the new symbols `indexer_score_batch`,
`combine_post_rows16a`, `sparse_attn_tile75_batch_ns`, `sparse_attn_merge_rf_batch12c16`, `gemv_bf16_sk_p2` and
`gemv_q8_imma75_u4` are present; the IQ1_S repack covers every CPU expert: 10349/10349 (95.1 GB, 100 % 2 MiB
pages) in `bench-batch` and the server, 10733/10733 (98.7 GB) with the 120 GB probe arena.

Tests on the final merged tree: `dsx --lib --features cuda` 220 passed, 0 failed; `dsx-core` 79 + 1 + 14 + 1
passed; `prefill_opt_host` 9 passed; GPU: `gpu_wave16a` 5, `gpu_wave16b` 5 + 1 ignored timing (+ the cost test 1),
`gpu_wave17` 2, `gpu_wave15a` 2, `gpu_wave14a` 3 + 2 ignored, `gpu_wave12c_merge` 2 + 2 ignored,
`gpu_wave10a_fusion` 2 + 2 ignored, `gpu_batch_sample` 2 + 1 ignored, `gpu_expert_fast` 7, `gpu_pcie_offload` 6,
`gpu_packed_prefill` 1 + 1 ignored, `gpu_turing_custom` 15, `prefill_opt_parity` with `DSX_PREFILL_CPU=0`
bit-exact (off/off 0.00e0, on/off 0.00e0) and default nrms 9.83e-2; all passed.

Combined solo counterbalanced A-B-B-A on one binary (A = `DSX_WAVE16A=0 DSX_WAVE16B=0 DSX_WAVE17=0
DSX_WAVE17P=0`, B = defaults; 90 s cool-downs, DRAM gate 55.2 GB/s and tier `be2f34666353` restored before and
after every leg):

| case | A (tok/s) | B (tok/s) | change | notes |
|---|---:|---:|---:|---|
| B = 8 static same-routing, `-n 32` | 206.66 / 200.71 (203.69) | 212.51 / 219.36 (215.94) | +6.0 % | identical s0 `611c6c4073d5`, CPU picks 9.8 / 9.9 % |
| B = 8 adaptive same-routing, `-n 32` | 193.30 / 192.97 (193.13) | 211.83 / 209.14 (210.49) | +9.0 % | identical s0 `611c6c4073d5`, CPU picks 10.1/9.5 against 10.1/9.8 % |
| B = 8 divergent adaptive, `-n 64` | 100.99 / 98.27 (99.63) | 103.54 / 104.01 (103.78) | +4.2 % | identical s0 `006e8908c5ad`, CPU picks 17.2/18.1 against 17.3/17.6 % |
| B = 4 divergent adaptive, `-n 64` | 72.77 / 72.81 (72.79) | 77.84 / 73.69 (75.77) | +4.1 % | both A and B legs emit `3d334faacc5f` and `d0fb9e1e4fda`; CPU picks 21.5/22.1 against 20.8/21.9 % |
| B = 1 static, `-n 64` | 36.67 / 36.65 (36.66) | 36.75 / 36.73 (36.74) | +0.2 % | identical s0 `bddc2673fd21`, CPU picks 8.2 % all legs (single-token path untouched) |

Prefill probe (`prefill_opt_probe`, 32/256/512/1024/4096 x 1 seq and 8 x 32 packed; on-leg means of two legs,
ms, the test's on side; off/on ratio in parentheses): 4096 3382.5 against 3361.5 (-0.6 %; 0.835 against 0.830),
1024 1748.5 against 1734.5, 512 1325.0 against 1309.5, 256 1035.0 against 1024.0, 32 457.0 against 455.0, 8 x 32
packed 1295.5 against 1278.5. Below 1024 rows the planner's output is unchanged, so those 0.4-1.2 % spreads are
run drift; at 4096 the r2n gain is smaller than the branch's -0.96 % but the same sign.

Live `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 8 concurrent Rust prompts, `max_tokens=128`): 8/8 HTTP
200 and coherent Rust `fn` on every leg; burst tok/s 89.58 / 89.36 (89.47) against 94.35 / 93.95 (94.15), +5.2 %;
TTFT median 1.411 / 1.420 against 1.387 / 1.386 s; packed prefill 1019 / 962 against 1016 / 1017 ms (the A legs
spread 5.6 %).

Final nsys A-B-B-A (B = 8 static same-routing, 48 steps, last 16 steady): window 38.75 / 39.05 against 35.33 /
35.17 ms/step (mean 38.90 -> 35.25, -9.4 %); GPU0 busy 33.35 / 33.32 against 30.22 / 30.22, idle 5.40 / 5.73
against 5.12 / 4.95 ms/step; GPU0 kernels 1626 -> 1570 a step (the indexer batch alone removes 56 launches);
GPU1 busy 5.31 / 5.58 against 5.25 / 5.26 ms/step. Kernels (A -> B, ms/step): `indexer_score` 64 launches 0.692
-> `indexer_score_batch` 8 launches 0.148 (10.82 -> 18.49 us/call, -0.543 ms); tile 4.178 -> 3.063 (-1.11);
merge 1.877 -> 0.601 (-1.28); `combine_post_rows` 1.802 -> 1.808 (flat, `comb` is opt-in); gate_w
`gemv_bf16_sk*` 124 launches 1.055 -> 0.838 (the `_p2` kernels: 0.218 for `sk1_p2`, 0.620 for `sk_p2`);
`moe_gu` 2.056 -> 2.016; `moe_down` 1.307 -> 1.277; `iq1s` repack 10349/10349 CPU experts (95.1 GB, 100 % 2 MiB
pages).

No wave regresses in the combined run. The combined throughput gain in the B = 8 static case (+6.0 %) is smaller
than Wave 16B's own +13.7 % on its branch because the cooled A baseline here is higher (203.69 against 171.06 /
199.61 on the earlier branch run; the branch's A legs spread 15 %) while both arms move together under the same
box conditions; the nsys kernel-time drop (-9.4 %, with tile 4.17 -> 3.06, merge 1.88 -> 0.60, indexer 0.69 ->
0.15 and gate_w 1.05 -> 0.84 ms/step) holds. B = 1 is neutral as expected. Full tables, logs and analysis are in
`logs/m16-hw/RESULTS.md` and `logs/m16-hw/summary.md`.

### Wave 18A: two-row IQ1_S R2 kernel and the single-pass CPU handoff (`DSX_WAVE18A`)

- Scope: the CPU expert path (`cpu/qdot.rs`, `cpu/moe.rs`, `cpu/mod.rs`, `handoff.rs`, `bin/cpubench.rs`). One
  switch, `DSX_WAVE18A` (read once): unset / `1` / `all` = the winning subset `r2t`; `0` / `off` = pre-Wave-18A;
  else a comma list of `r2t`, `merge1`.
- `r2t` (default, bit-identical): `rows_iq1_s_r2` for T = 5..8 runs two rows at a time sharing each token's
  activation loads (the one-row kernel is kept as `rows_iq1_s_r2_one_row` for T <= 4 and `DSX_WAVE18A=0`). In L2,
  one thread: T = 5..8 +10 % to +26 % (R2 GB/s 1.19 -> 1.43 at T = 8; 1.76 -> 2.07 at T = 5). 36-thread pool
  streaming from RAM: within noise on the shared box. E2E B = 8 same-routing A-B-B-A (`-n 32`, `DSX_ADAPT=0
  DSX_BENCH_SAME=1`, s0 `611c6c4073d5`): CPU busy 15.4-15.9 -> 14.4 ms/step (-6..-9 %), effective R2 12.6-13.0
  -> 13.9 GB/s (+7..+9 %), ms/step 36.5 -> 36.1 (-1 %); the step is GPU-bound. B = 8 divergent neutral (the new
  kernel is not entered below T = 5), B = 4 divergent neutral (-0.1 % effective R2), B = 1 static 27.20 -> 27.15
  ms/step (s0 `bddc2673fd21`). nsys B = 8 same-routing: the GPU0 gap before `combine_post_rows` flat (2.31 against
  2.34 ms/step).
- Tests: qdot R2 bit-identical against the one-row kernel, `forward_sets_matches_two_forwards`,
  `wave18a_parse_words`.

### Wave 18B: GPU0 small-grid and per-stream launches (`DSX_WAVE18B`)

- Scope: batched decode (`gpumodel.rs`, `gpumodel/batch.rs`, `topk.rs`, `kernels/wave18b_kernels.cuh`). Words (read
  once): `0` = none (the 200c79c baseline); unset / `1` / `all` = `grid,compb,topkb`; else a comma list of `grid`,
  `compb`, `topkb`. Every replacement is bit-identical to the kernel it replaces.
- `grid`: `hc_post_grid` (grid `(ceil(d/256), B)` in place of `(B, 1)`); `round_act_f16_b512` and
  `swiglu_act_f16_b512` (block 512, float4, same per-element expressions and row max); `q6k_act_f16_75_b1024`
  (block 1024 only for `ldx >= 16384`; smaller rows stay at block 256); `rope_pos_grid` (grid `(rows, pair split)`).
  Isolated: `hc_post` 9.99 -> 2.69 us (-73 %), `round_act_f16` 7.90 -> 4.00 (-49 %), `swiglu_act_f16` 5.34 -> 4.49
  (-16 %), `q6k_act_f16_75` 7.67 -> 7.38 (-3.9 % at ldx 32768), `rope_pos` 4.06 -> 2.24 (-45 %) and 2.90 -> 2.06
  (-29 %).
- `compb`: `gemv_q8r_sk1_batch` runs `comp_kv` / `comp_gate` of every active stream of a compressed source layer in
  one launch per role (grid `(rows, n)`, block 128, up to 8 streams, the `(x, y)` pairs as scalar pointer
  arguments): at B = 8, 56 launches/step -> 7. Isolated 8 x (512 x 5120) `gemv_q8r_sk1` 45.44 -> 25.12 us
  (-45 %).
- `topkb`: `topk_level_batch` runs the single-level topk (and candidate-block) levels of every stream of an indexer
  layer in one launch (grid `(1, n)`, block 1024, per-stream descriptors by value): at B = 8, 72 launches/step -> 9.
  Isolated 8 x n = 8192 156.55 -> 20.78 us (-87 %), blocks 34.85 -> 5.03 (-86 %). Multi-level rows and the
  grid-wide block-max path keep the per-stream launches (`topk::batch_ok`).
- ptxas sm_75: 27 / 27 / 28 / 30 / 28 / 51 / 64 registers, 0 spills for the first six (batch topk 8 B spill against
  `topk_level`'s 32 B). Branch A-B-B-A (`DSX_WAVE18B=0` against default, same binary, 90 s cool-downs): B = 8
  static same +1.8 % (221.82 -> 225.77 tok/s, identical s0 `611c6c4073d5`); B = 8 adaptive same +1.4 % (212.60 ->
  215.53); B = 1 static -0.0 % (single-token path untouched). Final nsys A-B-B-A: window 35.03 -> 34.185 ms/step
  (-2.4 %), GPU0 busy 30.245 -> 29.195 ms/step, kernels 1570 -> 1458 (-112), `gemv_q8r_sk1` 56 -> 7,
  `topk_level` 72 -> 9.
- `gpu_wave18b` 7 parity tests passed; `wave18b_parse_words`.

### Wave 18C: async prefill shipment and packed-pass profiling (`DSX_WAVE18C`)

- Scope: `prefill.rs` (plus the GPU0 placement accounting in `gpumodel.rs`, see Combined Milestone 17). Words (read
  once): `0` / `off` = pre-18C; unset / `1` / `all` = `ship,pack_prof`; else a comma list of `ship`, `pack`,
  `pack_prof`.
- `ship` (default): `prefill_ship_x`'s `to_f16` and DtoH copy run on the par stream from a dedicated `ship16`
  buffer, overlapping the shared expert GEMMs; `ev_x` is recorded on par and a main-stream wait at each layer's end
  stops the next layer overwriting `x`. Copy only, bit-neutral. A-B-B-A `prefill_opt_probe`: 32 441.0 -> 439.5,
  256 1001.0 -> 999.0, 512 1290.0 -> 1292.5, 1024 1746.5 -> 1754.5, 4096 3363.5 -> 3322.0 (-41.5 ms, -1.2 %),
  8 x 32 packed 1237.0 -> 1235.5 ms; prefill-opt-off at 4096 4099.5 -> 4016.5 (-2.0 %). `router+shared+aux ship`
  falls 580 -> 481 ms in the profiled 4096 leg, but the main stream has ~311 ms of slack waiting on the aux GPUs,
  so most of the local saving lands in that wait.
- `pack_prof` (default, with DSX_PROF): packed-pass section marks and a per-pass report. 8 x 32 packed (1255 ms):
  MoE 1056 ms (expert loops 850, router+shared+aux ship 180, wait aux+add 87, wait CPU 33), attention 166 ms
  (hoisted dense projections 138, per-sequence loop 23), Engram 14 ms, head 12 ms, other 6 ms. Host `job.x`
  packing at 4096: 51 ms over 40 layers (xs copy 47), hidden under the shared expert.
- Verification: `prefill_opt_host` 11 passed; `prefill_opt_parity` `DSX_PREFILL_CPU=0` bit-exact `0.00e0 / 0.00e0`;
  `gpu_packed_prefill` 1 passed; `wave18c_parse_words`; live server 8/8 HTTP 200 coherent `fn`, `prefill_ms` 1021 ms
  for 7 concurrent + 375 ms for 1, TTFT median 1.395 s, 91.4 tok/s aggregate.

### Wave 18D: adaptive placement swap-budget ramp (`DSX_WAVE18D`)

- Scope: `gpumodel.rs`. One switch, `DSX_WAVE18D` (read once, default on): `0` / `off` = base budget and stages;
  `DSX_WAVE18D_RAMP` (default 32), `DSX_WAVE18D_LO` (0.02), `DSX_WAVE18D_HI` (0.08). Env-only screen on the base:
  B = 8 divergent 64-step tok/s 96.47 (adapt 8) -> 103.88 (16) -> 108.55 (32) -> 112.74 (64); B = 4 75.02 -> 82.01
  -> 82.05; adapt 64 leaves 96 / 63 MiB free after KV slots (unsafe), so 32 is the cap.
- `adapt_budget()` on batched-decode engines raises the per-step replacement budget to 32 while the CPU answers
  >= 8 % of routed picks since the previous step, decays linearly to `adapt` at <= 2 %, and allocates 32 staging
  buffers per adaptive store. Same-routing batches (> 4 picks per distinct CPU expert read) keep the base budget;
  `DSX_ADAPT=0` allocates no stages; single-token engines are untouched.
- Branch A-B-B-A (`DSX_WAVE18D=0` against default, same binary): B = 8 divergent +9.85 % (99.75 -> 109.58 tok/s,
  ms/step -9.7 %, s0 `006e8908c5ad`); B = 4 divergent +10.86 % (75.90 -> 84.14 tok/s, -11.0 %, placement-sensitive
  s0, coherent text); B = 8 static same +1.08 % (noise, identical s0 `611c6c4073d5`); server `--parallel 8` +1.6 %
  burst tok/s, TTFT 1.403 -> 1.394 s, 8/8 HTTP 200. `after_pass` rises 0.7 -> 1.3-1.4 ms.

### Wave 18E: Engram `engram_kv` on GPU1 (`DSX_WAVE18E`)

- Scope: `gpu.rs`, `gpumodel.rs`, `gpumodel/batch.rs`, `gpumodel/prefill.rs`, `gpumodel/engram_gpu1.rs`. One switch,
  `DSX_WAVE18E` (read once, default on): `0` / `off` keeps the projections on the main GPU. `engram_kv` is Q8_0
  6144 x 25600 (157 MB raw, 160 MiB repacked); only the non-first projection (layer 14 on Maya-XS) is offloaded,
  weights on GPU1 and results returning through a pinned mapped-host slot with read/write flags (4 KiB header +
  two slots). The GEMV runs on GPU1's new lowest-priority `eng` stream with the same kernels and arguments
  (bit-exact). The n-gram table stays on SSD/host.
- Layer 1 is gather-bound (~1.1-1.3 ms `Engram rows waited`), so offloading it cannot hide the GEMV: the
  pre-early-enqueue variant measured layer-1 segment 0.651 ms B against 0.569 ms A, net neutral/negative; only the
  later layer is moved. Prefill with > MAXT rows stays on GPU0's cuBLAS path (chunked cuBLAS on GPU1 is not
  bit-exact, nrms ~9e-6): GPU0 fills `pb.w16` from the pinned raw Q8_0 blocks with `dequant_f16` type 8 in 8 MiB
  chunks plus the identical `gemm_f16` call (0 / 1,843,200 differing bits in `gpu_wave18e`). Small prefill / verify
  (<= MAXT rows) use the decode GEMV on GPU1. The GPU0 expert cap reserves the moved layer's bytes so placement
  and CPU picks are identical between `DSX_WAVE18E=0` and default (GPU0 1933 / GPU1 3078).
- VRAM (CUDA view after setup, peaks nvidia-smi): bench-batch static A 666 / 633 MiB free -> B 818 / 469; server
  `--parallel 8` A 544 / 511 -> B 694 / 345; peaks 21,348 / 21,654 MiB.
- Branch A-B-B-A (same binary, 90 s cool-downs): B = 8 static same +1.6 % (222.96 -> 226.57 tok/s, s0
  `611c6c4073d5`); B = 8 adaptive same -0.1 % (noise); B = 1 static +1.1 % (36.78 -> 37.18, s0 `bddc2673fd21`);
  server `--parallel 8` 89.88 -> 93.94 tok/s (+4.5 %), 8/8 HTTP 200 coherent `fn`. nsys A-B: `gemv_q8_imma75`
  on GPU0 2/step 0.950 -> 1/step 0.466 ms (GPU1 1/step 0.529), GPU0 busy 30.15 -> 29.64, window 35.26 -> 34.80
  ms/step (-1.3 %).
- `gpu_wave18e` 2 tests (decode GEMV bit-exact T = 1/2/3/8/9, flag ordering, both slots, prefill raw-dequant
  parity).

### Rejected (Wave 18A `merge1`, Wave 18C `pack`, Wave 18E layer-1 offload)

- Wave 18A `merge1` (`DSX_WAVE18A=merge1`, opt-in, bit-identical): runs the immediate and deferred (`DSX_DEFER`)
  expert sets in one `CpuMoe` pass (one x quantization, 2 barriers instead of 4, an expert of both sets with
  disjoint tokens read once). It cuts CPU busy 7-15 % (B = 8 per-read ~0.228 -> 0.219 ms) but raises the CPU flag
  only after the deferred set, removing the overlap with the next GPU layer: A-B-B-A ms/step +19.8 % (B = 8
  same-routing) and +15.5 % (B = 8 divergent). Left off by default.
- Wave 18C `pack` (`DSX_WAVE18C=pack`, opt-in): parallel `job.x` row copy over <= 16 host threads; bit-exact but
  slower (xs copy 0.08 s against 0.05 s over 40 layers at 4096), so not in the default.
- Wave 18E layer-1 offload and GPU1 prefill: layer 1 is gather-bound; the GPU1 variant's layer-1 segment was
  0.651 ms against 0.569 ms (neutral/negative) and is not shipped. Chunked cuBLAS on GPU1 differs from GPU0 by
  nrms ~9e-6 (R=512: 1,840,163 of 1,843,200 outputs differ; R=8192: 73,598 differ; only the whole 25,600-row GEMM
  matches and its 314 MB f16 copy does not fit on GPU1), so prefill stays on GPU0.

### Combined Milestone 17 (main)

Merged as `--no-ff` merges on top of 200c79c (Milestone 16) from the five verified branches
`feat/wave18a-cpu-r2` (ecb8ff8), `feat/wave18b-gpu0-small` (8ece8a8), `feat/wave18c-prefill-ship` (c0b4813),
`feat/wave18d-adapt-conv` (ec7037c) and `feat/wave18e-engram-gpu1` (b475ea8). The overlaps (`gpumodel.rs`,
`gpumodel/batch.rs`, `gpumodel/prefill.rs`) auto-merged with both sides kept. All five switches default on (the
verified winning subsets: `r2t`, `grid,compb,topkb`, `ship,pack_prof`, ramp 32, Engram layer 14 on GPU1).

One integration fix was added on top of the merges (473b8ae): Wave 18C allocated its `ship16` staging buffer
inside `PrefillBufs` unconditionally, which lowered GPU0 free VRAM before the expert placement budget and moved one
expert from GPU0 to GPU1 (1933 / 3078 against 1932 / 3079), changing the decode reduction order: the 200c79c greedy
s0 changed from `611c6c4073d5` to `49c898ab0c67` even with `DSX_WAVE18C=0`, and `prefill_opt_parity` moved from
8.23e-2 to 1.04e-1. `ship16` is now allocated only with the `ship` word, its measured device bytes are recorded, and
the GPU0 placement budget adds them back, so `DSX_WAVE18C=0` matches the pre-18C placement and `DSX_WAVE18C=1` keeps
the same placement as `DSX_WAVE18C=0` (s0 `611c6c4073d5` restored in all static-same and adaptive-same legs).

Clean rebuild of the merged tree (`CUDA_ARCHS=75`, fresh target directory, all sources touched): `dsx` sha256
`eb42d91b0e8f871883a70113eb1f19115f603c6945fe913ce804d6f1533981d9`, `dsx-server` sha256
`05f4c347ca867964788b0d9b9881ee9e447250c819cd64168d055a8f890d3457`; the new kernel symbols `hc_post_grid`,
`round_act_f16_b512`, `swiglu_act_f16_b512`, `q6k_act_f16_75_b1024`, `rope_pos_grid`, `gemv_q8r_sk1_batch`,
`topk_level_batch` and `rows_iq1_s_r2_one_row` are present. The IQ1_S repack covers every CPU expert at 100 % 2 MiB
pages: 10349/10349 (95.1 GB) in `bench-batch` and the server at B = 8; 10307/10307 at B = 4 and 10275/10275 at B =
1 (fewer experts on the CPU with fewer KV slots); `prefill_opt_probe` 10725/10725 (98.6 GB; 8 fewer CPU-resident
than M16's 10733 because the merged run's standard flags set `DSX_PCIE_OFFLOAD=0`, freeing the 54.5 MB PCIe lane
reservation M16's probe still held; placement 1613 / 3022 against 1610 / 3017).

Tests on the final merged tree: `dsx --lib --features cuda` 228 passed, 0 failed; `dsx-core` 79 + 1 + 14 + 1 passed;
`prefill_opt_host` 11 passed; GPU: `gpu_wave18b` 7 (+ the ignored `wave18b_cost` 1), `gpu_wave18e` 2, `gpu_wave17` 2,
`gpu_wave16a` 5, `gpu_wave16b` 5 + 1 ignored timing (+ the cost test 1), `gpu_wave15a` 2, `gpu_wave14a` 3 + 2
ignored, `gpu_wave12c_merge` 2 + 2 ignored, `gpu_wave10a_fusion` 2 + 2 ignored, `gpu_batch_sample` 2 + 1 ignored,
`gpu_expert_fast` 7, `gpu_pcie_offload` 6, `gpu_packed_prefill` 1 + 1 ignored, `gpu_turing_custom` 15,
`prefill_opt_parity` with `DSX_PREFILL_CPU=0` bit-exact `0.00e0 / 0.00e0` and default nrms 8.66e-2 (below 9.83e-2;
the M16 test environment without `DSX_PCIE_OFFLOAD=0` gives 8.23e-2); all passed.

Combined solo counterbalanced A-B-B-A on one binary (A = `DSX_WAVE18A=0 DSX_WAVE18B=0 DSX_WAVE18C=0
DSX_WAVE18D=0 DSX_WAVE18E=0`, B = defaults; 90 s cool-downs with GPU idle confirmed, DRAM gate 55.0-55.3 GB/s and
tier `be2f34666353` restored before and after every leg; all 24 bench/probe/server legs clean, no foreign decode
samples; the four nsys legs flag one foreign sample each from the nsys collector itself):

| case | A (tok/s) | B (tok/s) | change | notes |
|---|---:|---:|---:|---|
| B = 8 static same-routing, `-n 32` | 218.04 / 218.96 (218.50) | 230.97 / 230.43 (230.70) | +5.6 % | identical s0 `611c6c4073d5`, CPU picks 9.9 % all legs |
| B = 8 adaptive same-routing, `-n 32` | 208.28 / 209.08 (208.68) | 218.07 / 219.14 (218.60) | +4.8 % | identical s0 `611c6c4073d5`, CPU picks 9.8-10.0 % |
| B = 8 divergent adaptive, `-n 64` | 102.88 / 97.43 (100.16) | 107.99 / 111.09 (109.54) | +9.4 % | identical s0 `006e8908c5ad`; CPU picks 17.5/18.7 against 15.8/15.3 %; ms/step 79.9 -> 73.0; late CPU picks 214.0 -> 202.6; `after_pass` 0.70 -> 1.30 ms |
| B = 4 divergent adaptive, `-n 64` | 79.51 / 76.81 (78.16) | 83.59 / 86.60 (85.09) | +8.9 % | CPU picks 20.4/21.4 against 16.4/14.9 %; ms/step 51.2 -> 47.0; `after_pass` 0.72 -> 1.28 ms; placement-sensitive s0 sets `07b624467014` / `a9e727ebc540` against `797066189187` / `2af932db25d8` (near-tie flips; stream-0 decoded text coherent and on-topic in all four legs; B3 shares 31 of 64 positions with A1, B2 7) |
| B = 1 static, `-n 64` | 36.78 / 36.78 (36.78) | 37.18 / 37.12 (37.15) | +1.0 % | identical s0 `bddc2673fd21`, CPU picks 8.2 % all legs |

Combined VRAM (CUDA view free after setup; peaks are nvidia-smi `memory.used` peaks, total 22000 / 21998 MiB in
CUDA's view and 22528 MiB in nvidia-smi):

| config | A GPU0 / GPU1 free | B GPU0 / GPU1 free | A peaks | B peaks |
|---|---:|---:|---:|---:|
| bench-batch `--streams 8` static (`DSX_ADAPT=0`) | 666 / 633 MiB | 814 / 469 MiB | 21348 / 21366 | 21200 / 21530 |
| bench-batch `--streams 8` adaptive (`same` and `b8`) | 544 / 511 MiB | 498 / 153 MiB | 21470 / 21488 | 21516 / 21846 |
| bench-batch `--streams 4` adaptive | 548 / 513 MiB | 502 / 155 MiB | 21468 / 21486 | 21514 / 21844 |
| server `--parallel 8` (8 KV slots) | 544 / 511 MiB | 498 / 153 MiB | 21472 / 21488 | 21518 / 21846 |

Combined `18D + 18E` on GPU1 leaves 153 MiB free (CUDA view) in adaptive `bench-batch` and the live server, inside
the expected 150-180 MiB range and above the 120 MiB floor (GPUs 0/1 peaks 21,516 / 21,846 MiB of 22,528 by
nvidia-smi). It is 103 MiB below the 256 MiB `LOW_FREE_MIB` informational threshold, so the server logs a WARN for
GPU1; no OOM at `server --parallel 8` (8/8 HTTP 200), so the `DSX_WAVE18D_RAMP` default 32 is kept (not reduced to
24 or 16).

Prefill probe (`prefill_opt_probe`, `DSX_PREFILL_OPT=1`, 32/256/512/1024/4096 x 1 seq and 8 x 32 packed; on-leg
means of two legs, ms; the test's `DSX_PREFILL_OPT` off and on columns; A -> B): 32 off 488.5 -> 498.0, on 458.0 ->
469.5 (+11.5 ms, +2.5 %, noisy 32-token case); 256 off 1554.5 -> 1557.5, on 1032.5 -> 1041.0 (+0.8 %); 512 off
2249.5 -> 2246.0, on 1319.0 -> 1320.5 (+0.1 %); 1024 off 2414.0 -> 2417.5, on 1744.5 -> 1749.0 (+0.3 %); 4096 off
4063.0 -> 4021.5 (-1.0 %), on 3355.0 -> 3302.5 (-52.5 ms, -1.6 %; both B legs faster than both A legs); 8 x 32 packed
off 1959.0 -> 1950.0, on 1291.0 -> 1291.5 (+0.04 %). The logits' nrms are identical between A and B in every case
(4096 9.47e-2 both, 8 x 32 packed 3.45e-1 both).

Live `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 8 concurrent Rust prompts, `max_tokens=128`): 8/8 HTTP 200
and coherent Rust `fn binary_search(...) -> Option<usize>` on every leg; burst tok/s 93.88 / 93.43 (93.66) against
96.67 / 96.49 (96.58), +3.1 %; per-stream median 20.11 / 19.98 against 20.71 / 20.66 tok/s; TTFT median 1.398 /
1.401 against 1.430 / 1.435 s (B ~30 ms higher); packed prefill 1013 / 1027 against 1034 / 1035 ms (one A4 stream
cached at 372 ms; A/B spread 1-2 %).

Final nsys A-B-B-A (B = 8 static same-routing, 48 steps, last 16 steady): window 34.52 / 34.55 against 33.15 /
33.20 ms/step (mean 34.535 -> 33.175, -1.36 ms, -3.9 %); GPU0 busy 30.23 / 30.16 against 28.53 / 28.50, idle 4.28 /
4.38 against 4.63 / 4.69 ms/step; GPU0 kernels 1570 -> 1456 a step; GPU1 busy 5.34 / 5.31 against 5.81 / 5.80
ms/step (engram_kv moved to GPU1). Kernels (A -> B, ms/step): `gemv_q8_imma75` GPU0 2 launches 0.948 -> 1 launch
0.468 (GPU1 1 launch 0.510); `hc_post` 0.531 -> `hc_post_grid` 0.135; `round_act_f16` 0.401 -> `round_act_f16_b512`
0.175; `swiglu_act_f16` 0.169 -> `swiglu_act_f16_b512` 0.141; `q6k_act_f16_75` 0.313 -> `q6k_act_f16_75_b1024` 0.297
(+ 1 old launch 0.002); `rope_pos` 0.221 -> `rope_pos_grid` 0.116; `gemv_q8r_sk1` 0.344 (56 launches) ->
`gemv_q8r_sk1_batch` 0.199 (7); `topk_level` 0.269 (72) -> `topk_level_batch` 0.048 (9); `combine_post_rows` 1.800 ->
1.801, tile 3.078 -> 3.081, merge 0.602 -> 0.602, `gate_w` 0.830 -> 0.796, `moe_gu` 1.982 -> 1.987, `moe_down`
1.260 -> 1.263, `indexer_score_batch` 0.149 -> 0.149; GPU1 aux `moe_gu` 2.749 -> 2.781, aux `moe_down` 2.252 ->
2.260; memcpy GPU0 0.625 -> 0.679, GPU1 0.667 -> 0.762 ms/step. The CPU-flag wait `sh_down` -> `combine_post_rows`
rises 2.47 -> 2.75 ms/step summed (median 5.5 -> 5.7 us; p90 ~124 -> ~141 us), and `publish` -> `combine_post_rows`
9.39 -> 9.65 ms/step: GPU0 now reaches `combine_post_rows` earlier after the Wave 18B launch cuts while the CPU
work is unchanged, so the wait absorbs part of the GPU saving; the CPU stays off the critical path in this
configuration and the step still ends 1.36 ms sooner. Full tables, logs and analysis are in `logs/m17-hw/RESULTS.md`
and `logs/m17-hw/summary.md`.

### Wave 19A: row-pair R2 at T = 2..4 and the mid-pass `merge1` flag (`DSX_WAVE19A`)

- Scope: `cpu/mod.rs`, `cpu/moe.rs`, `cpu/qdot.rs`, `handoff.rs`, `bin/cpubench.rs`. `DSX_WAVE19A` (read once,
  default on = `r2t24,midflag`): `0` / `off` = pre-Wave-19A baseline; words `r2t24`, `midflag`.
- `r2t24` (bit-identical): the row-pair `rows_iq1_s_r2` kernel now runs at T = 2..4 too (Wave 18A `r2t` covers
  T = 5..8; T = 1 stays one-row). `cpubench r2t` best of 4 interleaved rounds, one-row against pair: in cache
  T = 2 1.00-1.05x, T = 3 1.03-1.04x, T = 4 1.09-1.12x; 36-thread pool streaming T = 2 1.04x, T = 3 1.03-1.13x,
  T = 4 1.10-1.13x. Branch in-situ A-B-B-A: B = 8 static same -0.9 %, B = 8 divergent +1.6 %, B = 4 divergent
  +0.8 % (`picks/read` 1.01-1.04: T = 2..4 calls are rare at decode).
- `midflag` (bit-identical): `CpuMoe::forward_sets` runs a split schedule in one pool pass: immediate experts'
  gate/up, barrier, immediate down units (an AcqRel remaining-unit counter; the last unit raises the `CPU` flag
  and writes the CPU+8 stamp from the pool worker), late-only gate/up, barrier, late down. One x quantization,
  cross-set duplicate experts read gate/up once, down per set. `handoff.rs` writes the immediate result straight
  into `y_cpu`; with a PCIe lane result to join (or no CPU work) it keeps the two-pass path.
- Branch A-B-B-A (`DSX_WAVE19A=0` against default, same binary): B = 8 static same -0.2 % (s0 `611c6c4073d5`
  all; Wave 18A `merge1`'s +19.8 % regression is gone), B = 8 divergent +2.9 % (107.48/114.50 -> 112.84/115.58
  tok/s, ms/step 72.15 -> 70.05, s0 `006e8908c5ad` all), B = 4 divergent 0.0 %, B = 1 static -0.2 % (s0
  `bddc2673fd21`). Fixed-placement isolation at B = 8 divergent: +1.2 %. Branch nsys: window 33.15 ms/step both,
  GPU0 busy 28.56 -> 28.52, `sh_down` -> `combine_post_rows` wait 2.636 -> 2.756 ms/step (steady CPU busy
  9.73 -> 9.97 ms).
- Tests: `wave19a_parse_words`, `forward_sets_matches_two_forwards` (classic and midflag, duplicate experts,
  empty immediate set, one raise), `iq1s_r2_kernel_bit_identical_to_reference` at T = 1..8. Report:
  `logs/wave19a-hw/RESULTS.md`.

### Wave 19B: `combine_post_rows` device staging and shared-row `hc_part_fin19b` (`DSX_WAVE19B`)

- Scope: batched decode (`gpu.rs`, `gpumodel.rs`, `gpumodel/batch.rs`, `kernels/wave19b_kernels.cuh`,
  `kernels/turing_custom.cuh`). `DSX_WAVE19B` (read once, default on = `hc,comb`): `0` = d05d3fe baseline;
  words `hc`, `comb`, and opt-in `obhc`.
- `comb` (default, bit-identical): `combine_post_rows` read its mapped-host exchange slots at 10.94 GB/s
  (1.797 ms/step at B = 8, 40 calls, 491,520 B a call, at the rig's 11.9-12.0 GB/s host link and 10.66 GB/s
  mapped-host read ceiling). The slots are now staged into device scratch (`scratch.o`, dead after attention)
  by the copy engine on two lazy lowest-priority `pf` streams as each producer's flag is raised, overlapping the
  layer's shared-expert GEMMs; `combine_post_rows_s` combines the device copy (falls back to `combine_post_rows`
  when the buffer cannot hold the slots). Branch nsys: `combine_post_rows` 1.804 -> `combine_post_rows_s`
  0.214 ms/step, memcpy 47 -> 167 calls/step, HtoD 1.7 -> 21.3 MB/step.
- `hc` (default, bit-identical): `hc_part_fin19b` (R = 4 rows a block, G = 6 dot groups, grid (6, B/4, S),
  64 regs, 0 spills) and `hc_part_fin19b_r2` (R = 2, G = 4) replace `hc_part_fin14a` at B >= 4 (even B; odd B
  keeps `hc_part_fin14a`), sharing each weight row across R rows: `hc_part_fin14a` 1.729 -> 1.139 ms/step.
- `obhc` (opt-in, not default): `q6k_gemm_hmma75_m8_r16_obhc` fuses the attention-half `hc_post` into the `o_b`
  Q6 GEMM epilogue: bit-exact (6 GPU cases) but in situ 3.219 ms against 3.033 + 0.139 = +0.047 ms/step.
- Parity: `gpu_wave19b` 4 tests (124 hc launches, 150 combine cases, 7 pf-staging mapped-host cases, 6 obhc
  cases) bit-identical; `gpu_wave18b` 7, `gpu_wave16b` 5, `gpu_wave14a` 3. Placement preserved by lazy pf
  streams/events and post-placement kernel loading (GPU0 1933 / GPU1 3078; s0 `611c6c4073d5`).
- Branch A-B-B-A (same binary, 90 s cool-downs): B = 8 static same +4.39 % (230.39 -> 240.52 tok/s), B = 8
  adaptive same +2.24 % (220.16 -> 225.10), B = 1 static +0.23 % (s0 `bddc2673fd21`). Branch nsys: window
  33.08 -> 32.37 ms/step (-2.15 %), GPU0 busy 28.58 -> 26.45 ms. Report: `logs/wave19b-hw/RESULTS.md`.

### Wave 19C: prefill MoE expert-loop scheduling (`DSX_WAVE19C`)

- Scope: `gpumodel/prefill.rs`. `DSX_WAVE19C` (read once, default on = `auxilv,linkfix,calib`; `calib` only
  for chunks n >= 128): `0` = pre-19C baseline.
- Diagnosis (`nsys` + `DSX_PROF`): the 4096 x 1 expert loops are PCIe-link bound at 20.1 GB/s aggregate across
  both RTX 2080 Ti links (10.08 + 9.98 GB/s together, not two solo 12 GB/s links), streaming 21.43 GB in 2,935
  experts; host enqueue is 151 ms of 1,283 ms and HMMA compute is far below copy. The aux expert list put
  residents first, filling its 4-slot ring in 2.8 ms and idling the aux link ~23.5 ms/layer; `wait aux + add`
  (315 ms at 4K) is the main GPU's HtoD of the aux f32 sum (2.26 GB) + add. The CPU planner underestimated the
  R2 curve by 1.72x, the T16 curve by 1.36x, and ignored the f32 return tail.
- `auxilv` interleaves streamed experts evenly among aux residents; `linkfix` charges the aux link only the
  f16 x it receives ahead of the experts; `calib` calibrates the CPU-share planner to 20 GB/s aggregate, the
  1.72x / 1.36x CPU curves and the `4*n*d / 8.4 GB/s` return tail.
- Branch A-B-B-A (`prefill_opt_probe`, `DSX_WAVE19C=0` against default): 4096 x 1 3352 -> 3211.5 ms (-4.2 %,
  1222 -> 1276 tok/s), 1024 x 1 -5.7 %, 512 x 1 -2.9 %, 256 x 1 +0.6 % (noise), 8 x 32 packed -0.1 %; 32 x 1
  454 -> 432 ms (-4.8 %). `DSX_PREFILL_CPU=0` parity 0.00e0 / 0.00e0; default parity 8.84e-2; `gpu_packed_prefill`
  1 passed / 1 ignored; live server 8/8 HTTP 200, 93.86 tok/s, TTFT 1.382/1.383 s, all coherent `fn`.
  Report: `logs/wave19c-hw/RESULTS.md`.

### Wave 19S: batched multi-stream speculative verification (`--spec`)

- Ported the parked Wave 5 `batch_spec.rs` (branch `feat/wave19s-batch-spec`, 4f1a764) onto
  Milestone 17, opt-in through `bench-batch --spec off|suffix|dspark|hybrid --spec-k K [--dspark DIR]
  --spec-verify-parity` and `DSX_SPEC_DIAG=1`. Plain `--spec off` behavior is unchanged.
- Exactness fixes: verify rows launch M17's batched attention kernels/partition (`sparse_attn_tile75_batch16[_ns]`
  + `merge_rf_batch12c16`, Wave 14A/16B split rule) as one-stream descriptors; M17's fused dense/MoE path is
  ported into `verify_batch`.
- Latent M17 CPU MoE bug fixed (always on): `split_picks` orders CPU experts by first occurrence across rows,
  and `CpuMoe::forward`'s down phase added each row's contributions in that shared order, so rows after row 0
  depended on the rest of the batch. `ExpertSet` now carries the per `[expert][token]` router rank, and
  `CpuMoe::forward_ranked` (and `forward_sets_ranked` for the Wave 19A merge/midflag path) accumulates each
  row's experts in its own rank order, bit-identical to a one-token call; PCIe offload drops the rank on row
  subsets and falls back to the set order. Plain same-routing and B = 1 s0 hashes are unchanged
  (`611c6c4073d5`, `bddc2673fd21`).
- Branch parity (`--spec-verify-parity`, Q6K_HMMA=0, DEFER unset, ADAPT=0, TIER=0): B = 4 / B = 8 nothink,
  code/rust/chat, SAME=1 and DSpark B = 4 all pass with worst spec-versus-plain logit diff 0.000000; B = 1 tokens
  pass (logits differ up to 1.556 because the multi-row verify uses the approximate IMMA Q8 path; 0.000000 with
  `DSX_IMMA_Q8=0`).
- Branch throughput: DSpark B = 1 K = 4 is the one clear winner, 59.28 tok/s against 37.19 plain (+59.4 %, 60 %
  acceptance, 3.40 tok/step, verify 42.0 ms for 5 rows); DSpark B = 4 loses (48.00 against 86.15); suffix loses
  at every point (-2.4 % to -30.7 %, mean offered K 0.07-0.34). No design here passes 300 tok/s.
  Report: `logs/wave19s-hw/RESULTS.md`.

### Combined Milestone 18 (main)

Merged as `--no-ff` merges on top of d05d3fe (Milestone 17) from the four verified branches
`feat/wave19a-cpu-midpass` (9138ace), `feat/wave19b-gpu0-combine-hc` (78acc67),
`feat/wave19c-prefill-moe` (852fe7c) and `feat/wave19s-batch-spec` (4f1a764). All three wave switches
default on (`DSX_WAVE19A` = `r2t24,midflag`; `DSX_WAVE19B` = `hc,comb`; `DSX_WAVE19C` =
`auxilv,linkfix,calib`); `obhc` stays opt-in; Wave 19S is opt-in `--spec` and its latent CPU MoE
rank-order fix is always on. A = `DSX_WAVE19A=0 DSX_WAVE19B=0 DSX_WAVE19C=0`, B = defaults, one binary.

Integration on top of the merges:
- `cpu/moe.rs` and `handoff.rs` overlaps: Wave 19S's per-row router-rank accumulation is kept inside Wave
  19A's `midflag` `forward_sets` (`CpuMoe::forward_sets_ranked` maps both sets' rank tables onto the union
  experts and accumulates each token's down sums in its own rank order under the classic and the split
  schedules); `handoff.rs` passes the ranks on either path and falls back to the set order where a PCIe
  lane took a subset and cleared them. `batch_spec.rs`'s verify `RowResidual` carries Wave 19B's staging
  scratch.
- One integration fix on top of the merges (2cfb503): Wave 19B's `comb` path made pf lane 1 wait for the
  `CPUD` flag on the last visit unconditionally, but the CPU worker raises `CPUD` only when the pass defers
  (`DSX_DEFER` set and not a verify pass). With `DSX_DEFER` unset (the speculative parity environment) every
  batched decode step deadlocked on the last layer; the wait is now gated on `deferred` (unchanged with
  `DSX_DEFER` set).

Clean rebuild of the merged tree (`CUDA_ARCHS=75`, fresh target, all sources touched): `dsx` sha256
`fee9ec2b10f6e17f70981970795b4ced6a0192247940c5d35a2ed72009b4e2e5`, `dsx-server` sha256
`5f166699b683c2be864d95dc03a6a3acaec38b1b1c05118f7afd6b400df5fd40`; kernel symbols `hc_part_fin19b`,
`hc_part_fin19b_r2`, `combine_post_rows_s` and `q6k_gemm_hmma75_m8_r16_obhc` are present. Placement is
preserved: GPU0 1933 / GPU1 3078 experts (10349/10349 CPU experts repacked, 95.1 GB) in every B = 8 bench
and server leg, with identical free-VRAM lines (server 498 / 153 MiB in A and B).

Tests on the final merged tree: `dsx --lib --features cuda` 248 passed, 0 failed (includes
`forward_sets_ranked_matches_single_token_bits`, `ranked_forward_matches_single_token_bits` and the
`batch_spec` pure tests); `dsx-core` 79 passed; `prefill_opt_host` 14 passed; GPU: `gpu_wave19b` 4 (+1
ignored timing), `gpu_wave18b` 7 (+ignored cost 1), `gpu_wave18e` 2, `gpu_wave17` 2, `gpu_wave16a` 5,
`gpu_wave16b` 5 + 1 ignored (+cost 1), `gpu_wave15a` 2, `gpu_wave14a` 3 + 2 ignored, `gpu_wave12c_merge` 2
+ 2 ignored, `gpu_wave10a_fusion` 2 + 2 ignored, `gpu_batch_sample` 2 + 1 ignored, `gpu_expert_fast` 7,
`gpu_pcie_offload` 6, `gpu_packed_prefill` 1 + 1 ignored, `gpu_turing_custom` 15; `prefill_opt_parity`:
`DSX_PREFILL_CPU=0` bit-exact `0.00e0 / 0.00e0` in A and B; default nrms 8.66e-2 (A) and 8.90e-2 (B),
both <= 9.83e-2.

Speculative verification on the final binary: `DSX_SPEC_DIAG=1 --spec-verify-parity` on nothink, B = 4,
suffix K = 4 passes with worst spec-vs-plain logit diff 0.000000 on both A and B (the B run exercises
`midflag` + `comb`; the `CPUD` fix above was found by this smoke). DSpark B = 1 K = 4 smoke
(code_repetitive, standard flags, `DSX_ADAPT=0 DSX_BENCH_SAME=1`): 49.80 tok/s (against 37.01 plain B = 1,
+34.6 %), 5.0 rows/pass, 41 % acceptance (41/100), 2.64 tok/step, verify 39.2 ms/pass, draft 10.5 ms/pass,
64 coherent Rust tokens ("... refactor the struct to support two-GPU tensor parallelism ... pub struct
LayerState ..."); below the Wave 19S branch's 59.28 tok/s because acceptance was 41 % against 60 %.

Combined solo counterbalanced A-B-B-A on one binary (A = `DSX_WAVE19A=0 DSX_WAVE19B=0 DSX_WAVE19C=0`,
B = defaults; 90 s cool-downs with GPU idle confirmed, DRAM gate 54.2-55.2 GB/s and tier `be2f34666353`
restored before and after every leg; all 32 legs rc=0, the 28 bench/probe/server legs clean and the four
nsys legs flag one foreign sample each from the nsys collector itself):

| case | A (tok/s) | B (tok/s) | change | notes |
|---|---:|---:|---:|---|
| B = 8 static same-routing, `-n 32` | 228.99 / 228.45 (228.72) | 242.84 / 242.38 (242.61) | +6.1 % | A s0 `611c6c4073d5`, B s0 `2ce059ac01a6`; CPU picks 9.9 % vs 7.7 %; GPU0 1933 / GPU1 3078 all |
| B = 8 adaptive same-routing, `-n 32` | 220.22 / 220.18 (220.20) | 228.44 / 224.83 (226.64) | +2.9 % | A s0 `611c6c4073d5`, B s0 `2ce059ac01a6`; CPU picks 9.6-9.9 % vs 8.1 % |
| B = 8 divergent adaptive, `-n 64` | 117.48 / 116.42 (116.95) | 105.41 / 103.66 (104.53) | -10.6 % | A s0 `006e8908c5ad`, B `bf435ca407bb`; CPU picks 14.1-14.3 % vs 16.4-16.7 %, late CPU picks 192-207 vs 218-224; B's token stream is different (see note); same-token 19A+19B leg (`DSX_WAVE19C=0`): 117.61 tok/s, s0 `006e8908c5ad` |
| B = 4 divergent adaptive, `-n 64` | 86.12 / 87.47 (86.80) | 91.73 / 92.58 (92.16) | +6.2 % | CPU picks 15.1-15.6 % vs 12.7-13.0 %; placement-sensitive s0 (A `3d334faacc5f`/`4d212cac45aa`, B `b92dc8ce557a`/`8f5bf974c47d`); stream-0 text coherent and on-topic in all four legs (A reasoning style, B direct Rust `pub struct LayerState`) |
| B = 1 static, `-n 64` | 37.28 / 37.24 (37.26) | 37.02 / 37.00 (37.01) | -0.7 % | A s0 `bddc2673fd21`, B s0 `ae33c7e12d14`; CPU picks 8.2 % vs 8.6 % |

s0 note: A legs reproduce the Milestone 17 greedy hashes (`611c6c4073d5`, `006e8908c5ad`,
`bddc2673fd21`), and 19A+19B with `DSX_WAVE19C=0` reproduce them too (`611c6c4073d5` static same, 236.72
tok/s; `006e8908c5ad` B = 8 divergent, 117.61 tok/s). Wave 19C's calibrated prefill CPU-share planner
changes the prefill f32 sums (default prefill parity nrms 8.66e-2 in A against 8.90e-2 in B; 19C-only
reproduces B's `2ce059ac01a6`), and this code prompt's first post-prefill token is a near-tie, so B
deterministically decodes a different (equally coherent) token stream from token 1 in every B leg. The
different stream shifts routing and CPU-pick share (the b8 CPU picks above), which is why B's divergent
b8 wall time is slower here while the same-token 19A+19B comparison is +0.6 %. Decode kernels, placement
and free VRAM are identical; only the 19C prefill split differs.

VRAM / repack: GPU0 1933 / GPU1 3078 experts in every B = 8 leg (A and B); 10349/10349 CPU experts
repacked (95.1 GB, 100 % 2 MiB pages); bench-batch `--streams 8` free 814 / 469 MiB after setup (CUDA view)
in all st legs; adaptive runs 498-502 / 153-155 MiB; server `--parallel 8`: GPU0 498 MiB / GPU1 153 MiB free
in all four legs (WARN below 256 MiB, no OOM); nvidia-smi peaks 21,194-21,520 / 21,530-21,846 MiB.

Prefill probe (`prefill_opt_probe`, `DSX_PREFILL_OPT=1`, 32/256/512/1024/4096 x 1 seq and 8 x 32 packed;
on-leg means of two legs, ms; the test's off/on columns; A -> B): 32 off 501.0 -> 501.0, on 471.5 -> 465.5
(-1.3 %, -6 ms, noisy); 256 off 1564.0 -> 1570.5, on 1044.0 -> 1054.5 (+1.0 %, +10.5 ms); 512 off 2262.5 ->
2238.0, on 1325.0 -> 1325.5 (+0.04 %); 1024 off 2423.0 -> 2328.0, on 1749.5 -> 1718.5 (-1.8 %, -31 ms);
4096 off 4078.0 -> 3867.0, on 3304.5 -> 3234.5 (-2.1 %, -70 ms; both B legs faster than both A legs);
8 x 32 packed off 1957.5 -> 1953.5, on 1292.0 -> 1321.0 (+2.2 %, +29 ms; all B legs slower than all A legs
on this day, against Wave 19C's branch measurement of -0.1 %, so the packed case did not reproduce the
branch's neutral result in this run).

Live `dsx-server --parallel 8` (`DSX_PACKED_PREFILL=1`, 8 concurrent Rust prompts, `max_tokens=128`): 8/8
HTTP 200 and coherent Rust `fn binary_search(...) -> Option<usize>` on every leg; burst tok/s 91.97 / 96.84
(94.41) against 95.17 / 100.72 (97.95), +3.8 %; per-stream median 21.12 / 20.98 against 21.17 / 21.00
tok/s; TTFT median 1.425 / 1.427 against 1.343 / 1.344 s (B ~80 ms lower); packed prefill 1029-1039
against 963-970 ms (~-6 %).

nsys (B = 8 static same-routing, 48 steps, last 16 steady): A 33.16 / 33.17 against B 34.33 / 34.05 ms/step
(mean 33.165 -> 34.19, +1.0 ms); GPU0 busy 28.55 / 28.52 against 26.28 / 26.27, idle 4.61 / 4.65 against
8.05 / 7.78 ms/step; GPU0 kernels 1456 both; GPU1 busy 5.79 against 5.80 ms/step. Kernels (A -> B,
ms/step): `combine_post_rows` 1.810 -> `combine_post_rows_s` 0.212 (-1.60); `hc_part_fin14a` 1.722 ->
`hc_part_fin19b` 1.121 (-0.60); `q6k_gemm_hmma75_m8_r16` 4.02 both, tile 3.08 vs 3.07, moe_gu 1.99 vs 1.98,
moe_down 1.27 vs 1.24, GPU1 aux flat; memcpy GPU0 47 -> 167 calls/step (0.68 -> 2.51 ms/step, HtoD 1.7 ->
21.3 MB/step). The CPU-flag wait `sh_down` -> combine rises 67.9 -> 124.3 us mean (median 5.8 -> 36.2 us,
p90 ~152 -> ~491 us; +2.3 ms/step summed), and the nsys step is 1.0 ms longer, because B's different token
stream runs more CPU picks (167.5 against 155 CPU picks/step, CPU busy 15.0 against 13.1 ms). Same-token
control with `DSX_WAVE19C=0` (19A+19B on, s0 `dc36660bfa8d` identical to A): window 33.165 -> 32.41
ms/step (-2.3 %), GPU0 busy 28.535 -> 26.35 (-2.19 ms), idle 4.63 -> 6.06, `combine_post_rows_s` 0.212,
`hc_part_fin19b` 1.123, CPU busy 13.06 -> 13.69 ms, CPU picks 155 -> 154, `sh_down` -> combine wait
67.9 -> 95.0 us mean (median 5.8 -> 30.1 us; the pf staging wait now includes the copy): the kernels cut
2.2 ms of GPU busy, the staging wait absorbs ~1.1 ms of it, and the step ends 0.75 ms sooner. Full tables,
logs and analysis are in `logs/m18-hw/RESULTS.md` and `logs/m18-hw/summary.md`.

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

### Speculative verify on the fused Q6 GEMM (`DSX_VERIFY_Q6K_HMMA`, default on)

A verify pass of one stream (`GpuModel::verify`, 1 to 8 tokens; DSpark and suffix speculation both use it) used to run its Q6-plane GEMVs on `gemv_q6g4` / `gemv_q6s8`.
From `DSX_Q6K_HMMA_MIN_M` rows (default 4, so a pass of 4 to 8 tokens) the same fused f16 tensor-core GEMM as the batched decode step now takes them: q_a, q_b, kv, the grouped o_a, o_b, the shared expert's gate, up and down, and the head.
A plain B = 1 step, a pass of 1 to 3 rows, the prefill chunks, and the compressor, indexer and Engram matrices keep their kernels.
`DSX_VERIFY_Q6K_HMMA=0` restores the old verify kernels for an exact A/B, and `DSX_Q6K_HMMA=0` switches the fused GEMM off everywhere.
A pass's f16 rows (524 KB for 8 rows at Maya's widest activation row) fit the 1 MiB `actq` scratch, which only grows if a model needs more.
`dsx spec-draft` and `dsx gen --spec` print how many verify-pass Q6 GEMVs ran fused and how many fell back, and `spec-draft` prints the mean verify, whole-pass and draft milliseconds and the tokens per pass of every variant (`DSX_SPEC_TOKENS=1` also prints the token ids).

Measured on Maya-XS, 128 tokens of a 153-token code prompt, `DSX_DENSE_TP2=0`, `DSX_DEFER=2`, DSpark on GPU1 (`dsx spec-draft --gpu --spec`), DRAM at 55 GB/s, 0 fallbacks in every run:

| verify pass | old kernels (two runs) | fused GEMM (two runs, one in each order) | change |
|---|---|---|---|
| block 3, about 4 rows | 77.7 / 76.6 ms | 67.4 / 68.6 ms | -13% / -10% |
| block 5, about 6 rows | 98.9 / 99.1 ms | 77.5 / 77.8 ms | -22% / -21% |
| block 3 with `DSX_ADAPT=0` (64 tokens, one pair) | 92.1 ms | 82.6 ms | -10% |
| block 5 with `DSX_ADAPT=0` (64 tokens, one pair) | 120.2 ms | 99.8 ms | -17% |

- The repeat spread of a pass's cost was under 2%, so these changes are well outside the noise.
  Passes of 2 or 3 rows (the `conf>1` variant) did not change (55.2 to 57.2 ms), as intended.
- End to end, against the plain decode of the same process (28.9 to 29.2 tok/s with `DSX_DENSE_TP2=0`): block 3 went from 0.89x / 0.91x to 1.10x / 1.04x, and block 5 from 0.70x / 0.77x to 1.04x / 0.99x.
  The accepted tokens per pass were 2.4 to 2.8 and move with the token stream, not with the kernel, so the pass cost is the number to trust: at equal acceptance block 3 gains about 10%.
- It does not beat the plain path yet in absolute terms: the best DSpark run is 32.1 tok/s against 34.2 tok/s for `dsx gen` with `DSX_DENSE_TP2=1` on the same prompt, because a 4-row pass costs two plain steps and the draft another third.
  The pass cost is now the lever that moved, and the acceptance (about 2 of 5 drafts) is the one that did not.
- `DSX_DSPARK_SLOTS` 8 / 16 / 32 (fused GEMM on): 1.83 / 2.31 / 3.28 GB of drafter on GPU1, 2624 / 2559 / 2434 experts resident on GPU1, block 3 at 29.8 / 32.1 / 27.1 tok/s and 2.49 / 2.61 / 2.31 tokens per pass.
  The default 16 stays: 32 costs 125 resident experts and gained nothing, and 8 is within the noise of 16.
- Suffix speculation (`dsx gen --spec 7`) offered one draft per pass on this prompt, so its passes have 2 rows, never reach the fused GEMM (0 fused) and did not change: 30.6 tok/s with the old kernels and 29.8 with the fused ones, against 30.3 and 30.0 for plain decode in the same two processes.
  Suffix and DSpark do not combine: the suffix drafter is inert with `--dspark`.
- Numerics: the GEMM rounds x to f16 (nrms about 3e-4 per GEMM), so a pass of 4 or more rows is not bit-identical to the same tokens run in a pass of fewer rows or one at a time.
  Verify was not bit-identical to plain decode before either (its attention runs batched as in prefill): with `DSX_ADAPT=0`, which makes plain decode repeatable (the `auto` variant of 64 plain steps matched 64 of 64), the old kernels followed plain decode for 26 of 64 tokens at block 3 and 5 and the fused GEMM for 22 of 64, and the 2-row `conf>1` variant followed it for 60 of 64 either way.
  This prompt is full of near-ties (in the suffix runs the top two logits of its first token differ by 0.01), so a perturbation moves where greedy decoding forks, not whether it does.
  The start of the text (500 to 700 characters) read as coherent in all 13 streams decoded: the 5 variants of a DSpark run with the fused kernels, the 5 of one with the old kernels, and the plain and the two suffix runs.
  All of it is the model's reasoning about the Rust refactor, and none of the 128-token runs reached code.
  `DSX_VERIFY_Q6K_HMMA=0` keeps the old numerics for a bit-exact comparison, and `DSX_SPEC_ORACLE` reproduces plain decode only with it off or with passes below 4 rows.

### Probes

`nvidia/src/bin/allreduce-probe.rs` and `nvidia/src/bin/tflops-probe.rs` measure the two-GPU all-reduce latency and the sm_75 tensor-core throughput.

## Verified results

Hardware: 2x RTX 2080 Ti 22 GB (sm_75, about 12 GB/s host link), Xeon E5-2698 v4 (20C/40T), 251 GiB RAM, model on NVMe.
Every number is a single run: no variance was measured.
Adaptive expert placement keeps learning during a session, so early and late runs of the same model differ.

Models: AtomicChat `IQ2_XS-Engram-Q2_K` and Maya-S `IQ2_XXS` (with an Unsloth IQ4_NL Engram table), both DeepSeek-V4.1-Flash-1214.

### Milestone 2 progression (Maya-S IQ2_XXS, ctx 16384)

"Before" is the pre-Wave-1 commit `c38042e`: its recorded bests, and a control binary built from it and run in the same time windows.
"After" is the Milestone 2 build.
The tables below this one are the earlier pre-Milestone 2 measurements, kept for reference.

| Measure | Before | After |
|---|---:|---:|
| 4K prefill (`--chunk 4096`, 1 token out) | 636 to 642 tok/s | **658 tok/s** (6.22 to 6.23 s) |
| B=1 decode (`dsx gen`) | 28.0 to 30.3 tok/s | **34.2 tok/s** (29.3 ms per token) |
| B=4 aggregate (`bench-batch`) | 36.5 to 40.4 tok/s | **56.0 tok/s** (fast mode) |
| B=8 aggregate (`bench-batch`) | 37.7 to 47.6 tok/s | **68.7 tok/s** (fast mode) |
| `dsx-server --parallel 8`, 8 concurrent requests | 28.0 tok/s (Wave 1 build) | **48.9 to 49.0 tok/s** |

- **4K prefill:** the fused `iq2xxs_gemm_hmma75_t16/t32/t64` GEMM is 2.1 to 4.9x faster than dequant plus cuBLAS at 16 to 64 tokens per expert, and 94.8% of expert GEMMs take it (the rest have more than 256 tokens).
  With it off the same build measures 626 tok/s.
- **B=1 decode:** `DSX_DENSE_TP2=1 DSX_POOL_SMT=1 DSX_POOL_JOIN=1 DSX_DEFER=2 DSX_ENGRAM_PERSIST=1`.
  Measured steps within the new build: the SMT pool is +8.6% (29.84 to 32.41 tok/s), and TP2 on top of it is +5.5% (34.18).
  Also in this build and not isolated one by one: the coalesced `q8a_dot`, `rows_iq2_xxs_asm`, `argmax_f32` with a pinned prologue, and the tightened TP2 reserve (51 more experts on GPU1).
  `DSX_EVPROF` now attributes all but 0.02 ms of each token (5.7 ms was unattributed before), which is accounting and not a measured saving.
  Same-window control (TP2=1 on both sides): 33.6 to 33.7 against 29.9 to 30.2 tok/s.
- **B=4 and B=8:** `DSX_DENSE_TP2=0 DSX_POOL_JOIN=1 DSX_ENGRAM_PERSIST=1`.
  The fast-mode means pool runs with `DSX_POOL_SMT` off and on and `DSX_DEFER` 1 and 2.
  The runs with `DSX_POOL_SMT=1 DSX_DEFER=2` alone gave B=4 56.6 and 62.0, and B=8 69.4.
  Also in this build and not isolated: row-batched CPU deferral, `hc_add_post_rows` and the 36-thread pool.
  SMT=1 against SMT=0 in fast mode was +6 to +18%.
- **Server:** all 24 requests over three runs returned HTTP 200 with a coherent Rust answer, and the 8 outputs of a run were identical.

Batch throughput on this box is bimodal, and this is not fixed.
Each `bench-batch` run lands in a fast or a slow mode with about 2x the CPU cost per expert read, and the cause was not found (it is not THP, foreign load, clocks, thermals or the binary).
The B=4 and B=8 figures above are fast-mode means (B=4: n=5, range 51.1 to 62.0. B=8: n=4, range 63.0 to 74.5).
Slow mode gave 30.8 (B=4) and 34.2 (B=8) tok/s, and it was 10 of 14 B=8 runs, so it is the common case today.
The new build still beat the control in all three same-window pairs when both were slow (B=8: +19 to +31%).
The "before" B=4 and B=8 upper values (40.4 and 47.6) are earlier recorded baselines that the control did not reproduce (its best was 36.5 and 37.7).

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
- `cargo test -p dsx --features cuda --lib`: 126 of 126 pass.
- CUDA unit tests on real 2080 Ti hardware: 9 of 9 pass (3 in `gpu_expert_fast`, 6 in `gpu_turing_custom`: `indexer_score_tc75`, `sparse_attn_tile75`, `gemv_q8_imma75` against their reference kernels, an exact-parity check of `verify_route_mask`, the `q8a_dot` GEMV family for exactness, and `iq2xxs_gemm_hmma75` for accuracy at its edge cases).
- Batch parity, Maya-S: stream 0's 16 greedy tokens are identical at B = 1, 2 and 4 on two prompts, and one of them repeated exactly on a second run (`bench-batch`, `DSX_TIER=0 DSX_ADAPT=0 DSX_DENSE_TP2=0 DSX_IMMA_Q8=0`, fixed placement; add `DSX_Q6K_HMMA=0` for a model with Q6 planes, whose fused f16 GEMM rounds x from 4 streams up).
  Before the fix Maya-S diverged at B >= 2: one token ran the `wo_a` Q8_0 groups in `gemv_q8g` and more than one ran a split-K path, which sums in a different order.
  `gemv_rows_ld` now keeps `wo_a` on the `gemv_q8g` arithmetic at any token count.
  Not covered: `DSX_DEFER` set, `DSX_DENSE_TP2=1`, `DSX_IMMA_Q8` on, and `--dspark`.
  On one prompt the batch path and a native `dsx gen` agree for 7 tokens and then differ at a near-tie (both read as fluent text).
- Batch parity, AtomicChat: 16 of 16 at B = 1, 2 and 4 on two prompts on the Wave 1 build. It was not re-run on the Milestone 2 build.
  On the prompt whose first token is EOS (flat logits) the Wave 1 build decoded digits where the control decoded text.
  That was attributed to the fragile prompt and not isolated.
- The fused prefill GEMM is not bit-exact against dequant plus cuBLAS (the summation order differs).
  On a 4K prompt the top 5 next-token ids and their order are identical and the logits shift by up to 0.19.
  KL divergence and other quality metrics were not measured.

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
- `DSX_VERIFY_TAIL` is off by default because it did not win in the measurements above.
- `DSX_DENSE_TP2`, `DSX_POOL_SMT` and `DSX_POOL_JOIN` are also off by default.
  The 34.2 tok/s B=1 result used all three (TP2 off with SMT and JOIN on measured 32.4), and TP2 holds about 400 fewer experts on GPU1 (1938 against 2346), so measure it on your own model.
- `DSX_PREFILL_HMMA` is on by default on sm_75 and is not bit-exact, so set `DSX_PREFILL_HMMA=0` if you need the dequant plus cuBLAS numerics.
- Suffix speculation does nothing under `--parallel` above 1.
- The Maya-S quality figures published by its authors assume Maya's own Engram table, which these runs did not use.
