# Lossless Acceleration of Qwen3.5 Local Inference on SpaceMiT K1: Design and Evaluation of the Final Release

**Final release:** `k1-unified-20261223-rc1` · **Source revision:** `5fddb1f68e58e052562042e34d46a13c02f1c5cf` · **December 23, 2026**

---

## Abstract

We present a complete lossless optimization of local inference for Qwen3.5-2B and Qwen3.5-4B on the SpaceMiT K1 embedded platform. The target device is a MUSE-Pi-Pro board with eight X60 cores, 16 GB of memory, and a 1.6 GHz clock, running an open-source SpaceMiT `llama.cpp` stack. Starting from the official SpaceMiT fork, we redesign the attention, matrix, state-space, memory, and scheduling paths while preserving model outputs, and we add an optional speculative decoding layer based on lightweight multi-token prediction (MTP) and DSpark draft heads.

In matched on-board measurements, the final release reduces end-to-end request time by 1.24× to 3.59× on 2B and by 1.41× to 4.72× on 4B across 512 to 32768 input tokens. Time to first token decreases by 17.96% to 72.27% on 2B and by 21.72% to 78.93% on 4B, while short-shape peak server memory changes by less than 3 MiB. Individual optimization paths are quantified by single-path ablation: disabling wide RVV attention increases request time by 2.03× to 2.67×, disabling IME route 3 adds 7.5% to 8.3%, disabling the final state-convolution path adds 4.4% to 5.7%, and disabling grouped-query key/value sharing adds 2.6% to 2.7% while reducing decode throughput to 0.60×–0.70×. Numerical validation covers 104 route, 95 attention, 432 SSM, and 158 GDN native checks, paired prefill and head checks over hundreds of thousands of values, and state-record equivalence; final-release validation adds 158 GDN cases, two prefill configurations, two head-partition configurations, and four unit tests.

We also study the K1 memory hierarchy. The 4 × 128 KiB TCM is accessible only from cluster-0 cores 0–3, and decode TCM staging is copy-bound (51%–59% of time in copy); disabling TCM lowers decode throughput by 24.6%–30.8%, while tile-size, barrier, and prefetch variants add no further gain. A 16-repeat variance audit resolves an earlier q8_0 KV regression concern as single-run noise, with maximum numerical error at or below `5.201e-6`.

For speculative decoding, the final release supports native-MTP and DSpark-v2 draft heads. Native-MTP reaches validation mean prefix acceptance of 1.7299 on 2B and 1.8182 on 4B and improves decode throughput by 12.4% to 67.0% across seven instruction-following tasks with exact output. DSpark-v2 reaches validation acceptance of 1.1947 on 2B and 1.2937 on 4B but is slower in the current CPU sampling path; its transition network spends 23.3–108.1 ms per draft block, so native-MTP is the preferred draft head and DSpark-v2 remains a verified alternative. Quality evaluation retains the measured results: fixed multi-turn accuracy is 15/24 on 2B and 19/24 on 4B, natural long-context answers are 12/12 correct at short, 16K, and 32K inputs, and long-input repeat stability is 10/10.

**Keywords:** SpaceMiT K1; RISC-V; llama.cpp; RVV; IME; TCM; speculative decoding; MTP; DSpark; local inference

## 1. Introduction

Running a 2B to 4B parameter language model locally on an embedded RISC-V board requires balancing memory bandwidth, matrix throughput, and numerical fidelity. SpaceMiT K1 provides eight X60 vector cores, a matrix extension (IME), and a small on-chip TCM. The official SpaceMiT `llama.cpp` implementation targets general use; its default layouts and launch settings leave much of this hardware unused, and prefill and decode stress different resources. Prefill is dominated by matrix multiplication, attention over the prompt history, and inter-core synchronization, whereas decode processes one token at a time and is limited by weight reads, KV-cache traffic, and partitioning overhead.

This work builds a single final release that accelerates both models while preserving model outputs. Our design follows four principles. First, every main-model optimization is lossless: it changes kernel selection, tensor layout, operand reuse, synchronization, or scheduling, not the mathematical result. Second, each claimed gain is measured on matched on-board requests with identical model, cache type, inputs, and output length. Third, optimizations are evaluated both individually and together, with explicit accounting of variance and negative results. Fourth, speculative decoding is an isolated layer: draft heads can reduce the number of verification passes, but verification still reproduces the exact main-model sequence.

The main contributions of the final release are:

1. A comprehensive set of prefill, decode, attention, state-space, memory, and scheduling optimizations relative to the official SpaceMiT baseline, raising request throughput by up to 4.72× and cutting time to first token by up to 78.93%.
2. A hardware-grounded design for the two-cluster K1 processor, including a native pool of four IME cores and four RVV cores, model-aware dual-cluster matrix partitioning, and TCM-backed decode staging with paired barriers under the actual cluster-0 access constraint.
3. An optional speculative decoding subsystem with trained native-MTP and DSpark-v2 heads, GGUF export, inference code, and K1 paired evaluation.
4. A verification system combining bitwise numerical checks, repeated variance audits, long-context and multi-turn quality evaluation, and explicit documentation of excluded paths.

## 2. Platform, Official Baseline, and Final Release

### 2.1 Hardware and Software Environment

All board measurements run on a MUSE-Pi-Pro with a SpaceMiT K1/X60 processor. The operating system reports 15.528 GiB from the nominal 16 GB configuration, and the recorded CPU frequency is 1,600,000 kHz. The eight cores form two clusters; our TCM experiments show that hardware TCM is attached to cluster 0 and that cluster-1 access to the TCM mapping faults. The software stack uses Linux 6.6.63, GCC 14.2.0 with vendor IME support, SPERT 0.6.2, and `libspine_tcm.so.3.0.1`. The production build is a Release build with IME1 and ZBA enabled, OpenMP and repack disabled, and the CPU backend active.

### 2.2 Official SpaceMiT Baseline

The comparison baseline is the official SpaceMiT `llama.cpp` fork at commit `5ad05d8796cb094ee23a3a0152874f8a2b3060f8`. Two compatibility changes are needed to build and load the delivered reduced MTP draft head on current files: removing an invalid IME2 source entry from CMake, and loading the `d2t` vocabulary map while using the stored draft-head width. Only the CMake list and the tensor loader in `src/models/qwen35.cpp` change; the main output head, graph code, and compute kernels keep their original bytes. The baseline includes only these compatibility edits and no performance modification.

The required model bases are Qwen3.5-2B-Instruct and Qwen3.5-4B-Instruct. The delivered models use Q4_0 weights and Q4_0 embeddings in GGUF format. We also converted both official Qwen checkpoints separately; converted tensors, types, and tokenizer data match the delivered files, while the prompt template differs.

### 2.3 Final Release Identity and Defaults

The final release is built from source revision `5fddb1f68e58e052562042e34d46a13c02f1c5cf` (3,269 tracked files) with GCC 14.2.0, SPERT 0.6.2, and `libspine_tcm.so.3.0.1`. All adopted paths are compiled into the source, so ordinary startup requires no performance flags. Speculative decoding uses explicit draft flags, and recurrent-state snapshot rollback is an optional switch. The matched baseline matrix and single-path ablations in Section 5 use the same optimized kernel stack in a 4-thread, batch-32 evaluation configuration; the final release packages these paths with 8-thread runtime defaults and the integration refinements. The `llama-context.cpp` translation unit is compiled with explicit RVV flags (`-march=rv64gcv_zfh_zvfh_zicbop_zihintpause_zba -mabi=lp64d`) because the CMake default march on this tree lowers DSpark sampling intrinsics to scalar code; all other components use the standard Release configuration.

| Item | Identity |
| --- | --- |
| Source revision | `5fddb1f68e58e052562042e34d46a13c02f1c5cf` |
| Server binary SHA-256 | `f254f174919c0a97ef34366f116705f6d22574cab4c2bfc39928c0d315b5bfbd` |
| CPU backend `libggml-cpu` SHA-256 | `f221906ac5968023221a974ae365e83062a56a8e9ed122734a396bee577c38ce` |
| `libllama` SHA-256 | `caa9521633a9016aa38edc062c3bcf202c7cc295e7adaf089f54524bc51740df` |
| Llama common library SHA-256 | `ee94a77eec23e5163398acb83856b45e451856c673996d86c6b4542403bd81ef` |
| Compiler and runtime | GCC 14.2.0 (IME), SPERT 0.6.2, `libspine_tcm.so.3.0.1` |
| Build options | Release; IME1 on; OpenMP off; ZBA on; CPU backend |

The final runtime configuration is 8 threads (8 batch threads), batch 64, micro-batch 32, context 12288, one slot, flash attention enabled, F16 K/V cache, no GPU layers, and compiled defaults for all adopted optimization paths. The decode partition default is model-aware: 9 for hidden size 2048 (2B) and 8 for hidden size 2560 (4B), with explicit user override available.

## 3. Optimizations relative to the Official Baseline

### 3.1 Attention Path

**Wide RVV tiled attention.** The official implementation leaves the 256-bit RVV tiled attention path behind a restrictive shape threshold. We lower the threshold to `neq1 >= 2` and use the RVV vector path for both models while keeping the F16 key/value cache and main output precision. We also enable grouped GQA wide-RVV prefill by default. Attention stripes reuse each value block across query rows. This is the largest single contributor: disabling wide RVV attention increases request time by 2.03× on 2B and 2.67× on 4B (prefill throughput falls to 0.481× and 0.365×).

**B1-r2 grouped-query attention.** Both models have GQA ratio 4:1 (8 query heads with 2 KV heads on 2B; 16 query heads with 4 KV heads on 4B). The official path walks query heads one by one and reloads the same K/V vectors. B1-r2 groups the four query heads that share a KV head, loops over KV intervals, KV heads, history positions, and query heads inside the group so each K and V load feeds four independent dot products and accumulators, and uses thread-local aligned scratch buffers with a short-history fallback. Disabling it adds 2.6%–2.7% request time; decode throughput drops to 0.698× on 2B and 0.599× on 4B.

**History splitting and attention stripes.** History splitting partitions the KV history into chunks so the attention working set stays in cache; attention stripes reuse each value across query rows. On 16384 and 32768 tokens, prefill improves by 4.42%–16.93% and first-token latency falls by 4.25%–14.72%, with 66 operator cases passing.

**F16 decode attention vector groups and head-column batching.** Short-batch decode attention adds 4-row and 2-row grouped kernels (`vector_group4_half` and `vector_group2_half`), batched head-column reuse, GQA V2 decode attention, and a zero-spill vector partition. Four-row and two-row grouped kernels let the RVV cluster process multiple query rows per K/V load. The short-batch F16 kernel set reduces 4B decode attention time by 45.79%–48.90%; combined with prefill partition 6, the 4B 8192/32 F16 shape gains 8.78% prefill and 16.83% decode while `VmHWM` falls by 366.1 MiB.

**Q8_0 KV cache path.** The K1 build enables a q8_0 KV decode-attention fast kernel by default for compatible configurations; the standard cache type remains F16 in the main comparison. It cuts operator decode time by 54.98% at 4B 32768 tokens, raises end-to-end decode by 27.62% at 4B 8192, and reduces `VmHWM` by 251.6 MB. A 16-repeat audit compares q8_0 with a separate single-day measurement (-1.88% to -17.92% median difference) and with a same-day A/B against a restored inline kernel (−1.51% to −0.19%, all below the smaller interquartile range). Maximum numerical errors are `5.197e-6` against a `2e-3` tolerance for q8_0 and `5.201e-6` against `1e-4` for F16. The path therefore remains enabled.

### 3.2 Matrix and State-Space Path

**IME GEMM route selection.** The official matrix dispatch copies weights through a staging buffer in cases where a direct path is possible. IME route 3 changes the dispatch for supported GEMM shapes to bypass unnecessary staging and copies, while unsupported shapes use the original fallback. Disabling route 3 adds 7.5% to 8.3% request time. When the native pool is active, the default route becomes route 1: decode uses TCM-backed staging and prefill reads weights directly.

**Dual-cluster matrix partitioning (SplitDuo, SplitFour, SplitHead).** The K1 has an IME cluster (cores 0–3) and an RVV cluster (cores 4–7). We partition matrix columns across the two clusters, using asymmetric column shares chosen by measurement. Prefill uses share 6; decode uses share 8 for 4B and share 9 for 2B, selected automatically from the weight hidden size. Verify share is 8, and MTP layers are included in partitioning. The kernel uses a zero-spill vector partition (`vector_part_tile<false/true>`: zero stack spills, zero TLS calls, prefetch 6). FFN decode partitioning raises decode throughput by 5.41% on 2B and 9.89% on 4B; extending partitioning to all decode matrices raises it by 5.83% and 13.45%, with identical output tokens. A prefill check covers 13 row counts and 391,168 values with zero errors.

**Phased barrier.** Inter-core synchronization is expensive for short IME matrix operations. The phased barrier uses bounded spin plus futex sleep/wake only when a matrix multiplication has at least eight rows; decode and short batches keep a pure pause spin without system calls. It raises 4B 8192/32 prefill from 10.90 to 12.40 tok/s (+13.76%) in the first sample and from 12.311 to 13.040 tok/s (+5.92%) in repeated samples, with a 0.30% decode change.

**L1D K chunking and direct short-batch IME1.** The K dimension is processed in 16-column chunks that stay resident in L1D, adding 6.27% prefill at 4B 8192/32. Direct short-batch IME1 covers matrix heights 2, 3, and 4 and skips the TCM weight copy and wait, improving short-batch matrix throughput.

**Short-batch weight-reuse fix.** For 2 to 15 rows, the RVV cluster previously repeated each weight load four times. The fix splits columns across workers and uses row-step-1 grouped kernels (`vector_group<4, 1>` and `vector_group<2, 1>`), removing the duplication for short batches.

**GDN decode fusion and short M4 tails.** GDN decode is fused into a single zero-spill RVV pass, and the K1 M4 tail kernel merges short M=2 and M=3 rows into a four-row computation. The GDN checks pass 26/26 configurations with exact text in 15/15 comparisons. This path supports the 2B and 4B recurrent layers without output change.

**C1 state convolution.** C1 adjusts the state-space convolution path, using a hybrid convolution representation for the supported state layout while preserving state and reset semantics and falling back for unsupported layouts. Disabling C1 adds 5.7% on 2B and 4.4% on 4B request time.

**C2-r2 recurrent state prefill fusion.** C2-r2 keeps two recurrent-state segments in registers during prefill and is enabled in the final default mask. It reduces one-token first-token latency by 4.35%–5.95% in candidate evaluation and improves 2B first-token time in paired probes.

**FUSE_V2 and SYNC_ELIDE.** FUSE_V2 fuses the ADD, RMS_NORM, and MUL sequence and uses RVV normalization, reducing graph node count and memory passes. SYNC_ELIDE removes SPERT barriers between adjacent nodes when neither node uses a shared workspace. In the verified merged graph, the fused path reduces SPERT sync calls from one to zero, and two independent stateless nodes also drop from one sync to zero. The four numerical comparison checks show a maximum absolute difference of `2.38418579e-07`.

### 3.3 Memory Hierarchy, Core Pool, and Data Movement

**Native eight-thread core pool.** The final release enables a native pool with four IME cores and four RVV cores rather than a generic thread pool. Work is dispatched to the two clusters with an atomic completion counter, allowing matrix partitions to synchronize per node without an extra SPERT stream. In zero-flag server startup the pool uses all eight cores with IME mask 15. Compared with route-3 dispatch, the merged default raises 2B 512-token decode by 13.16% and 4B by 1.94% in ABBA tests.

**TCM binding and decode staging.** The native pool binds real `/dev/tcm` memory to cluster-0 slots 0–3, with strict null fallback if the device or permission is absent. Decode at `m=1` stages weights in TCM through paired acquire/release atomic barriers; prefill reads weights directly. The TCM staging path uses a 2× column-tile multiplier. Disabling TCM lowers `tg16` decode throughput by 24.6% on 2B and 30.8% on 4B. Hardware audit shows TCM is reachable only from cluster-0 cores 0–3; cluster-1 access raises `SIGSEGV`, atomic operations on TCM fault, and `/dev/tcm_sync_mem` is absent so the shared barrier falls back to heap. TCM bandwidth is 21.8 GB/s read and 20.4 GB/s write against 8.0 GB/s read and 15.1 GB/s write for DDR; hot copies reach 7.4 GB/s DDR-to-TCM and 10.2 GB/s TCM-to-DDR. In decode, TCM staging spends 51.4%–56.8% (2B) and 54.7%–59.2% (4B) in copy, 30.6%–32.3% and 29.7%–31.1% in GEMM, and 7.4%–11.8% and 6.7%–9.7% in waiting. Tile, barrier, route, glibc-copy, and pair-removal variants stay within run variation; a next-tile prefetch prototype lowers `tg16` to 4.71–4.89 tok/s on 2B and 1.95–2.17 tok/s on 4B and is not adopted.

**Two-row weight reuse, C2 layout, and prefill packing.** Prefill uses two-row weight reuse with the C2 layout and packed prefill execution, reducing repeated weight loads and memory traffic. At 512 tokens, prefill rises by 4.09% on 2B and 9.31% on 4B, and a follow-up probe reaches 5.66% and 9.91%. Packed prefill adds 4.53% prefill on 2B and 3.31% on 4B while cutting server lifetime by 6.36% and 12.33%.

**Compact output head and layer splits.** The output head and selected layer splits use a compact layout that reduces buffer size and memory traffic. Decode throughput rises by 3.98% on 2B and 2.39% on 4B, while peak cgroup memory falls by 7.49% and 8.71%.

### 3.4 Runtime Defaults

The final source fixes the tuned configuration in compiled defaults, removing the need for performance environment variables at startup: 8 threads with 8 batch threads, batch 64 (compiled default batch 32 with micro-batch 32 in generic builds), micro-batch 32, context 12288, one slot, F16 K/V, flash attention, no GPU layers, prefill partition 6, decode partition 8/9 model-aware, verify partition 8, split MTP on, and the native pool/TCM paths. Enabling these defaults raises 4B Chinese 2.658 → 2.938 tok/s (+10.6%), 4B Python 3.954 → 4.515 (+14.2%), and 2B Chinese 5.383 → 6.039 (+12.2%), with all numerical checks passing. A dedicated validation study on 4B and 2B with default, forced-8, and forced-9 arms confirms that the 2B default logs `split-head token_embd.weight 108672` and the 4B default logs `124160`.

### 3.5 Speculative Decoding Subsystem

**Draft-head training.** We train two draft-head families on a Tesla T4 (15,360 MiB). Native-MTP follows the Qwen3.5 one-layer multi-token prediction structure with 15 `mtp.*` tensors and needs no inference-side C++ change. DSpark-v2 is a semi-autoregressive design that reuses the pretrained `token_embd` and `lm_head`, and adds a SwiGLU latent transition network with Top-256 candidate reranking. The six-stage pipeline produces 4B and 2B on-policy data, trains native-MTP for both models, and trains DSpark-v2 for both models. The loss combines `0.9 * L_tv + 0.1 * L_ce + 0.2 * L_conf` with position decay `exp(-k / gamma)`, a three-step KV-consistent rollout, and explicit out-of-vocabulary rejection for the bilingual `d2t` vocabulary.

**Inference and export.** The final release adds DSpark-v2 tensors for the slot embedding, confidence projection, three RMSNorm vectors, and the SwiGLU transition matrices (`trans_fc1`, `trans_gate`, `trans_fc2`). The loader dispatches to DSpark-v2 when `dspark_trans_fc1` exists and keeps the Markov path otherwise. The sampler computes the first draft slot from a full-vocabulary scan mapped to `d2t` indices; later slots score the full vocabulary, take Top-256 candidates, and rerank them with the shared `lm_head`. Vector helpers implement RMSNorm, Q4_0 row dot products, F16 matrix-vector products, and grouped reductions. The export tools build the `d2t` map, patch 15 MTP tensors from `mtp.safetensors` with a 15/15 check, and pack/apply DSpark bundles with F32 slot embedding and confidence tensors, F16 RMSNorm vectors (weight + 1.0), and F16 transition matrices.

**Recurrent-state snapshot rollback.** Speculative decoding on recurrent layers must undo rejected draft tokens. The implementation supports optional recurrent-state snapshots through `SPINE_SPEC_RS=1`: when enabled, the context keeps snapshot state and restores it on rejection instead of replaying the accepted context. The switch is off by default to keep the in-place GDN decode fast path available, and it is enabled during the speculative-decoding evaluation for single-stream latency.

## 4. Evaluation Methodology

### 4.1 Performance Measurement

Performance comparisons use fixed input token lists and 65 output tokens unless stated otherwise, zero prompt-cache reuse, temperature 0, and seed 42. The client records first-token latency, server prefill time, decode time, generated token count, complete text, and peak RSS or `VmHWM`. A fresh server starts before each timed request, and server load time is excluded from request timing. The official baseline and final release use identical model files, cache types, input tokens, and output tokens; each arm uses its own compiled backend and the same compiler and provider runtime libraries, with alternating arm order. Short inputs use three pairs per model and length; long inputs use one pair per model with opposite ordering between models; the capacity study uses two pairs per model at 16384 inputs and one pair per model at 32768 inputs.

Interactive evaluation uses the final runtime configuration, with F16 K/V for direct comparison with the official baseline. Speculative decoding is evaluated on seven instruction-following task types (Chinese text editing, Python quote conversion, month-list generation, and odd-number generation) with draft length 3 and draft probability threshold 0. The adaptive-partition validation uses 4B and 2B on two task types with default, forced-8, and forced-9 arms. The matched baseline matrix and single-path ablations use 4 threads, batch 32, context 12288, one slot, and F16 K/V in the 4-thread evaluation configuration; interactive and draft-head evaluations use 8 threads, batch 64, micro-batch 32, context 12288, and up to 128 output tokens. The end-to-end study contains 40 matched requests (28 main plus 12 capacity); q8_0 auditing uses 120 interleaved calls plus 128 same-day A/B calls; draft-head validation uses 500 samples and seven instruction-following tasks on the 16 GB board.

### 4.2 Numerical Validation

Numerical checks run against the final libraries. The GDN test checks 158 cases and requires bitwise-equal attention and final states with intact fallback, input, and guard behavior. The prefill test checks 391,168 values in both the default configuration and with direct short-batch IME disabled; both runs report zero errors. The head test checks 573,120 values for decode partitions 8 and 9; both report zero errors. Four configuration unit tests cover split-default logic, explicit override, MTP argument construction, and split early-stop rows. The native suite additionally covers 104 route, 95 attention, 432 SSM, and 158 GDN cases with matching numerical dump hashes, and 64 full-vocabulary state records with maximum absolute difference 0.

### 4.3 Quality and Variance Control

Quality evaluation combines fixed multi-turn conversations, natural long-context prompts, long-state recall, repeat stability, and official checkpoint conversion. The fixed multi-turn benchmark contains 48 turns across the two models, each reviewed independently against its functional requirements. Natural long-context evaluation asks one Unicode/code task per model and arm at short, 16K, and 32K contexts. Repeat stability repeats long-input requests and checks exit status and timing spread.

Variance control distinguishes a real regression from a single-run fluctuation. The q8_0 investigation uses 6 groups × 16 interleaved repeats for q8_0 and 6 groups × 4 repeats for F16 (120 calls), plus a same-day A/B against a restored inline kernel using 4 groups × 12 rounds and two 32768-token shapes × 8 rounds (128 calls). Decisions use medians and interquartile ranges rather than a single pair. The phased-barrier gain is verified with repeated samples, and adaptive-partition validation is treated as a functional check of default selection and numerical correctness because single-run differences between identical paths can reach several percent.

## 5. Results

### 5.1 End-to-End Performance against the Official SpaceMiT Baseline

Table 1 gives the matched comparison between the official SpaceMiT baseline and the unified optimized kernel stack on 2B and 4B in the 4-thread evaluation configuration. Each entry is original / final; speedup is original request time divided by final request time.

**Table 1. Matched request performance (official SpaceMiT baseline / optimized kernel stack, 4-thread evaluation configuration).**

| Model | Input tokens | Pairs | TTFT (s) | Request time (s) | Speedup | Decode (tok/s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | 512 | 3 | 23.835 / 19.556 | 43.031 / 34.714 | 1.24× | 3.387 / 4.292 | 2471.97 / 2469.73 |
| 2B | 2048 | 3 | 115.639 / 81.633 | 136.554 / 97.169 | 1.41× | 3.108 / 4.186 | 2472.29 / 2469.96 |
| 2B | 8192 | 1 | 846.321 / 408.162 | 875.359 / 426.221 | 2.05× | 2.239 / 3.600 | 2473.30 / 2471.19 |
| 2B | 16384 | 2 | 2829.646 / 1034.907 | 2868.832 / 1057.226 | 2.71× | 1.659 / 2.914 | 2571.78 / 2569.62 |
| 2B | 32768 | 1 | 10761.012 / 2983.902 | 10822.886 / 3014.282 | 3.59× | 1.051 / 2.141 | 2767.64 / 2766.43 |
| 4B | 512 | 3 | 63.697 / 49.865 | 113.128 / 80.346 | 1.41× | 1.315 / 2.133 | 5342.20 / 5340.58 |
| 4B | 2048 | 3 | 354.441 / 213.497 | 411.793 / 246.579 | 1.67× | 1.133 / 1.965 | 5342.20 / 5340.88 |
| 4B | 8192 | 1 | 3234.172 / 1126.535 | 3323.894 / 1170.324 | 2.84× | 0.724 / 1.485 | 5342.88 / 5342.11 |
| 4B | 16384 | 2 | 11256.195 / 2975.716 | 11388.985 / 3033.905 | 3.75× | 0.490 / 1.117 | 5600.37 / 5600.61 |
| 4B | 32768 | 1 | 42070.823 / 8866.022 | 42294.220 / 8952.505 | 4.72× | 0.291 / 0.752 | 6117.16 / 6117.81 |

The speedup grows with input length because prefill dominates long requests; prefill throughput increases by 21.89%–374.52% across shapes. TTFT reduction ranges from 17.96% to 72.27% on 2B and from 21.72% to 78.93% on 4B. Peak RSS differs by less than 3 MiB on short shapes; the largest measured server RSS is 6117.809 MiB on 4B at 32768 tokens, and the minimum sampled system availability is 11,396.441 MiB. In long-context runs, the 4B chunked continuation matches single-pass output for all 256 tokens at 8192 and 16384.

### 5.2 Optimization Inventory and Individual Contributions

Table 2 lists every optimization in the final release, its mechanism, and its measured contribution. The individual effect is obtained by single-path ablation on the unified build or by paired before/after comparison; the end-to-end result in Table 1 aggregates the combined stack.

**Table 2. Complete optimization inventory relative to the official SpaceMiT baseline.**

| No. | Optimization | Mechanism | Measured effect |
| ---: | --- | --- | --- |
| 1 | Wide RVV tiled attention | 256-bit RVV path; threshold `neq1 >= 2`; grouped GQA prefill | Disabling: request time 2.03× (2B) / 2.67× (4B); prefill throughput 0.481× / 0.365× |
| 2 | B1-r2 grouped-query attention | Four query heads share K/V loads; thread-local scratch; short-history fallback | Disabling: request time +2.7% / +2.6%; decode throughput 0.698× / 0.599× |
| 3 | History split and stripes | KV history chunks; value reuse across query rows | Prefill +4.42%–16.93%; TTFT −4.25%–14.72% at 16384/32768 |
| 4 | F16 decode attention groups and GQA V2 | 4-row/2-row grouped kernels; head-column batching; zero-spill partition | 4B decode attention −45.79%–48.90%; with prefill share 6, 4B 8192/32 prefill +8.78%, decode +16.83%, VmHWM −366.1 MiB |
| 5 | Q8_0 KV cache path | Quantized KV decode attention enabled by default | 4B 32768 operator decode −54.98%; 4B 8192 end-to-end decode +27.62%; VmHWM −251.6 MB; errors ≤ 5.201e-6 |
| 6 | IME route 3 | Dispatch bypasses unnecessary staging/copy for supported shapes; fallback retains original | Disabling: request time +7.5% / +8.3% |
| 7 | C1 state convolution | Hybrid state-convolution layout with state/reset preservation and fallback | Disabling: request time +5.7% / +4.4% |
| 8 | C2-r2 recurrent prefill fusion | Keeps two recurrent-state segments in registers | One-token TTFT −4.35%–5.95% |
| 9 | Dual-cluster matrix partitioning | SplitDuo / SplitFour / SplitHead; prefill share 6; decode share 8 (4B) / 9 (2B); verify 8; split MTP; zero-spill partition | FFN decode +5.41% / +9.89%; all-matrix decode +5.83% / +13.45%; prefill check 391,168 values, 0 errors |
| 10 | Phased barrier | Bounded spin + futex for IME matmul rows ≥ 8; pure pause otherwise | 4B 8192/32 prefill 10.90 → 12.40 (+13.76%); repeat 12.311 → 13.040 (+5.92%) |
| 11 | L1D K chunking and direct short-batch IME1 | 16-column K chunks; direct M4 for heights 2–4 | 4B 8192/32 prefill +6.27%; direct M4 skips TCM copy/wait |
| 12 | Short-batch weight-reuse fix | Column split with RowStep 1 for 2–15 rows | Removes fourfold repeated weight loads in short batches |
| 13 | GDN decode fusion and M4 tails | Single-pass zero-spill RVV; M=2/3 merged into four-row tail | 26/26 configurations pass; 15/15 exact text; 2B 8.11 tok/s, 4B 4.34 tok/s in draft-decoding runs |
| 14 | FUSE_V2 | Fuses ADD + RMS_NORM + MUL with RVV normalization | Graph nodes and memory passes reduced; max numeric difference 2.38418579e-07 |
| 15 | SYNC_ELIDE | Removes SPERT barriers between zero-workspace nodes | Fused graph sync calls 1 → 0; independent stateless nodes 1 → 0 |
| 16 | Native 8-thread pool | Four IME + four RVV cores; atomic done counter; TCM bound to cluster-0 slots 0–3 | Zero-flag startup uses all 8 cores; merged default vs route 3: 2B 512-token decode +13.16%, 4B +1.94% |
| 17 | TCM decode staging and paired barrier | TCM staging at decode m=1 with acquire/release paired barrier; 2× column tile; direct prefill read | Disabling TCM: tg16 −24.6% (2B), −30.8% (4B); prefetch not adopted |
| 18 | Two-row weight reuse, C2 layout, prefill packing | Shared weight loads across two rows; C2 layout; packed prefill | 512-token prefill +4.09% / +9.31% (probe +5.66% / +9.91%); packing +4.53% / +3.31%, server lifetime −6.36% / −12.33% |
| 19 | Compact output head and layer splits | Compact buffer layout for head and selected layers | Decode +3.98% / +2.39%; cgroup peak memory −7.49% / −8.71% |
| 20 | Adaptive runtime defaults | 8 threads; prefill 6; decode 9/8 model-aware; verify 8; split MTP; fixed context/slot/cache | Old-default comparison: 4B Chinese +10.6%, 4B Python +14.2%, 2B Chinese +12.2% |
| 21 | Native-MTP speculative decoding | Qwen3.5 native one-layer MTP head; 15 `mtp.*` tensors; optional draft length 3 | Validation acceptance 1.7299 / 1.8182; decode +12.4%–67.0% on seven tasks, exact output |
| 22 | DSpark-v2 speculative decoding | Semi-autoregressive SwiGLU transition + Top-256 rerank; export and inference path | Validation acceptance 1.1947 / 1.2937; currently slower than native-MTP; verified alternative |
| 23 | Recurrent-state snapshot rollback | Optional `SPINE_SPEC_RS=1` snapshot restore on draft rejection; default off to keep in-place GDN decode fast path; enabled in speculative evaluation | Prevents context replay on rejected drafts in single-stream speculative decoding |

### 5.3 Speculative Decoding Evaluation

Table 3 reports validation mean prefix acceptance for the two draft-head families. Native-MTP uses the final epoch-2 weights; DSpark-v2 uses epoch-1 weights because later epochs reduce validation accuracy on both models. For 4B DSpark-v2, validation values are 1.2937 (epoch 1), 1.2236 (epoch 2), and 1.1093 (epoch 3); for 2B they are 1.1947, 1.1146, and 0.9841.

**Table 3. Validation mean prefix acceptance of draft heads (500 validation samples).**

| Model / head | Validation acceptance | Selected | Selected zh / code / en |
| --- | ---: | --- | --- |
| 2B native-MTP | 1.6502 → 1.6874 → 1.7299 | Epoch 2 | 1.5424 / 1.9964 / 1.6034 |
| 4B native-MTP | 1.7550 → 1.7826 → 1.8182 | Epoch 2 | 1.6422 / 2.0607 / 1.7168 |
| 2B DSpark-v2 | 0.7810 → 1.1947 → 1.1146 → 0.9841 | Epoch 1 | 1.0653 / 1.3807 / 1.1183 |
| 4B DSpark-v2 | 0.8025 → 1.2937 → 1.2236 → 1.1093 | Epoch 1 | 1.1498 / 1.4776 / 1.2471 |

In paired K1 evaluation across seven instruction-following tasks, native-MTP improves decode throughput by 12.4% to 67.0% over direct decoding with exact output, accepting 12–32 draft tokens per task set. Native-MTP is therefore the preferred optional draft head. DSpark-v2 is slower on every task, with decode changes of −27.7% to −11.6% relative to direct decoding. Across 30 trace records, each DSpark-v2 draft block spends 23.286–108.071 ms in the transition step (median 61.85 ms), including 11.697–94.943 ms in the MLP (median 49.74 ms), 6.835–8.060 ms in vocabulary scanning (median 7.35 ms), and 2.299–3.639 ms in Top-256 ranking (median 2.97 ms). Its acceptance is also lower than native-MTP; for one representative task, DSpark-v2 accepts 12 of 36 drafts versus 19 of 21 for native-MTP. The sampler executes the transition network through CPU helper loops rather than a parallel ggml graph, so the MLP median of about 50 ms is the main optimization opportunity. DSpark-v2 remains a verified alternative path.

### 5.4 Correctness, Quality, and Memory

During integration, the kernel paths pass 104 route, 95 attention, 432 SSM, and 158 GDN native cases, with numerical dump hashes matching the reference. Two models produce 64 bitwise-equal full-vocabulary state records covering reset states and prefixes 32/33/64/96 at context 4096. The final-release validation passes 158 GDN cases, two prefill configurations with 391,168 values each and zero errors, two decode partitions with 573,120 values each and zero errors, and four configuration unit tests. The natural-answer check stops naturally and passes 106 functional checks of the Unicode task.

Quality evaluation retains both successes and errors. Fixed multi-turn v2 evaluates 48 turns and reports 15/24 correct answers for 2B and 19/24 for 4B; we report both correct and incorrect answers. Natural long-context answers are 12/12 correct at short, 16K, and 32K inputs. Long-input repeat stability passes 10/10 with exit status 0, and the largest-to-smallest request-time ratio per shape is 1.005–1.017. Long-state tests recall an early access code at 8192 and 16384 inputs for both models; prefix reuse reduces the 2B 8192 request from 412.3 s to 234.0 s and the 16384 request from 1057.2 s to 648.2 s. Official checkpoint conversion preserves tensors, types, and tokenizer data, while the prompt template differs; both official artifacts load on K1 and answer "Paris" in 4.1 s (2B) and 8.4 s (4B).

### 5.5 Excluded Paths and Negative Results

Several candidate directions did not pass their acceptance criteria and remain disabled. A BERT gain head completed 130 requests, failed 56, and produced no result for 6; replay saved only 0.287% while fixed MTP saved 5.194%, so it was not adopted. The IME scalar schedule passes numerical checks but fails all eight performance cells. A PowerVR GPU plus CPU trial is exact but slower than the CPU path. Local `lm_head` hot-64 gating records zero divergence across 3,521 (2B) and 3,490 (4B) comparisons, but the upper-bound gain is only 4.91% on 2B and 3.52% on 4B, so it is not enabled.

## 6. Discussion

### 6.1 Why the Optimizations Work

Data layout and synchronization decisions dominate raw instruction count on K1. Wide RVV attention is the largest single contributor: disabling it increases request time by 2.03×–2.67× because prefill attention is the main cost in long inputs. The IME route, C1 state convolution, and split-FFN schedule each contribute several percent by balancing work across the IME and RVV clusters. B1-r2 mainly helps decode: disabling it drops decode throughput to 0.60×–0.70× while prefill stays almost unchanged. For decode partitioning, share 9 is better for 2B and share 8 for 4B; selecting these values from the model hidden size makes the best setting automatic.

### 6.2 Memory Hierarchy and TCM Tradeoffs

TCM illustrates the difference between a fast resource and an effective optimization. TCM is about 2.7× faster than DDR for reads and the existing staging path gives a large gain over disabling TCM, but copy accounts for more than half of decode time and the traffic feeding that copy is limited by DDR bandwidth. Faster copies or prefetching the next tile shift work without reducing the limiting traffic; the prefetch prototype lowers throughput. The hardware audit also shows that TCM is accessible only from cluster 0, so any design moving TCM work to cluster 1 faults. The current runtime therefore keeps paired-barrier staging on cluster 0, and a further gain requires a different data path rather than a larger TCM buffer.

### 6.3 Speculative Decoding Tradeoffs

Draft-head results separate training quality from inference cost. Native-MTP improves over direct decoding on every task and reaches 3.11–4.12 tok/s on 4B and 6.16–7.80 tok/s on 2B, accepting 12–32 draft tokens per task set. DSpark-v2 has lower validation acceptance than native-MTP at every epoch and is slower in the current K1 implementation: its transition MLP alone takes 11.7–94.9 ms per draft block, while scan and ranking together take about 10 ms. Running that MLP through a graph or across threads is a concrete engineering task with a clear measurement target; until then, native-MTP is the better default.

### 6.4 Variance and Experimental Discipline

Variance management is as important as kernel design. The q8_0 result looked like a regression when compared with a different-day baseline; with 16 interleaved repeats and a same-day A/B against a restored inline kernel, the difference disappears and the median falls within the smaller IQR. Repeated sampling also narrows the phased-barrier gain from 13.76% to 5.92% while keeping it positive. The single-sample spread in the adaptive-partition validation shows that small end-to-end differences require repeated or paired designs before supporting a change. Our methodology therefore evaluates both successful and unsuccessful directions, and requires correctness plus numerical checks before accepting a change.

## 7. Reproducibility and Artifact Identity

The final release uses one source tree and one build for both models. The source revision is `5fddb1f68e58e052562042e34d46a13c02f1c5cf`; compiler and runtime versions, binary hashes, and library hashes are listed in Section 2.3. The released model set includes base weights for 2B and 4B, a native-MTP head for each model, and a DSpark-v2 head for each model, with all conversion and export scripts in the release materials. The paired evaluation protocol uses identical prompts, output length, runtime configuration, and numerical checks for every arm. All timing and accuracy results come from matched measurements on the same 16 GB K1 board; the 8 GB device configuration is not part of this study.

## 8. Conclusion

This work delivers a reproducible lossless acceleration of Qwen3.5-2B and Qwen3.5-4B on SpaceMiT K1. Relative to the official SpaceMiT baseline, the final release reduces request time by 1.24× to 4.72× and time to first token by 17.96% to 78.93%, while preserving weights, cache format, and output. The optimizations span attention, matrix dispatch, dual-cluster partitioning, state-space computation, core pooling, TCM staging, memory layout, runtime defaults, and optional speculative decoding. Native-MTP is the strongest draft head in the current implementation, improving decode throughput by 12.4% to 67.0% with exact output; DSpark-v2 is verified end to end and remains an alternative whose transition network is the main future speedup target.

## Limitations and Future Work

Our study has several limitations that define the agenda for future work. The main matched performance matrix evaluates fixed inputs and 65-token outputs; it does not cover every possible interactive workload. The DSpark-v2 transition network remains the main latency bottleneck, taking 23.286–108.071 ms per draft block. Future work will move it to a parallel ggml graph or multithreaded execution, target 5 ms or less per draft block, and re-evaluate it against native-MTP on the same paired tasks.

A broader long-context quality regression under the final runtime defaults remains future work. The matched table covers 16384 and 32768 input tokens for throughput, and the present quality study confirms 12 natural long-context answers; extending quality evaluation to more tasks and longer inputs is a natural next step. Our multi-turn evaluation also covers 48 fixed turns; broader dialogue testing and code-generation tests with native-MTP draft probability thresholds 0.5 and 0.7 remain open. A warm-start DSpark comparison with parallel `markov_w2` decoding is also an open direction.

On the hardware side, TCM remains useful as staging but is copy-bound, so an interleaved copy-and-GEMM schedule and alternative data paths deserve evaluation. We also plan to extend the native test matrix to all final-release default combinations, map the released MTP weights explicitly to the official Qwen checkpoint revisions, and evaluate an 8 GB device configuration and page-allocation memory paths once the required hardware and implementation are available.
