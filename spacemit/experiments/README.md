# Experiments index

[Requirements.md](../../Requirements.md) is the sole current acceptance reference.
Protocols define their own experiment conditions; they do not change project acceptance.
Use the [result index](../reports/RESULTS.md) and [gap report](../reports/2026-10-13-requirements-gap.md) for current conclusions.

Use the [documentation guide](../DOCS.md) for current work. Use the
[integration guide](../README.md) to apply a packaged patch.
For the consolidated results and the adoption decisions, use the
[submission report](../reports/SUBMISSION-REPORT.md).
The [current release](../release/README.md) pins `a990751`. The historical
[`archive/patches-5ad05d8/apply-patches.sh`](../../archive/patches-5ad05d8/apply-patches.sh) targets `5ad05d8`. Use separate checkouts. Follow
the base and the patch-order instructions of each experiment.

| Experiment | Present interpretation |
| --- | --- |
| [K1 q8_0 KV decode attention retest (r70)](2026-12-23-k1-q8-regression-retest.md) | 16 interleaved repeats pass the error gates. All q8_0 medians are lower than the r53 recorded values (-1.88% to -17.92%). A same-day A/B against the restored r50 inline kernel shows a median difference of -1.51% to -0.19% over six shapes, below the smaller IQR. |
| [K1 split defaults: SPLIT_MTP=1 and SPLIT_VERIFY=8 (r67 / r68b)](2026-12-23-k1-split-defaults.md) | 36/36 and 12/12 cells pass. The new defaults raise 4B zh decode 10.6%, 4B python 14.2%, and 2B zh 12.2% against the old defaults. |
| [K1 leftover audit: repeat variance, static audit, and q8_0 retest (r66c)](2026-12-23-k1-r66c-repeat-variance-audit.md) | 15/15 cells pass (`batch.exit=0`). The phased barrier raises 4B 8192/32 prefill 5.92%. The static audit finds zero TLS calls. The q8_0 retest shows large run variance. |
| [K1 warm-start semi-AR DSpark draft head (r63)](2026-12-22-k1-r63-dspark-warmstart.md) | 32/32 cells pass (`batch.exit=0`). On 4B `odd`, `dspark-K3` reaches 3.83 tok/s (`+4.4%` vs `native-rs3`, `+53.8%` vs `base`). Confidence stop (`0.35`) lifts 4B `zh` `dspark-K4` by `+25.8%` with zero lost accepted tokens. |
| [K1 short-batch weight reuse, phased barrier, and MTP split (r62 / r62b)](2026-12-22-k1-r62-shortbatch-barrier.md) | 23/23 cells pass (`batch.exit=0`). Verify split optimum is `v=8`. `SPINE_K1_SPLIT_MTP=1` gains `+1.8%` to `+5.1%` at `v=10`. Phased barrier (`spin=2000`) lifts 4B `8192/32` prefill from 10.90 to 12.40 tok/s (`+13.76%`). |
| [K1 lossless optimization and speculative decoding roadmap](2026-12-22-k1-roadmap.md) | Records verified `r58split`, `r62b` phased barrier, and `r62` to `r65` kernels. Records Colab `mtp-r2` runs for `native-mtp` and `dspark-v2`, and the remaining K1 tasks. |
| [K1 MTP replay and draft vocabulary](2026-12-22-k1-mtp.md) | Direct decode remains the default. Runs r54 to r57 measure checkpoint replay, token snapshots, `rs1`, low-acceptance fallback, and a 32k Chinese draft map on K1. |
| [K1 F16 decode, vector_group4_half, and prefill share 6](2026-12-22-k1-sprint.md) | Default prefill share rises from 3 to 6 in r53/main-def. F16 4B decode attention drops 45.79% to 48.90%. At 4B 8192/32 F16, prefill rises 8.78%, decode rises 16.83%, and `VmHWM` falls 366.1 MiB. |
| [K1 Q8_0 KV decode attention and default enable](2026-12-21-k1-q8-kv.md) | The K1 build enables `SPINE_K1_FA_Q8_KV` by default in r50. At 4B 32768 tokens, operator decode time falls 54.98% below the old path. At 4B 8192 tokens, model decode rises 27.62% and `VmHWM` falls 251.6 MB. |
| [K1 compact output head and layer splits](2026-12-21-k1-compact.md) | The K1 build enables both compact splits by default in r49. Decode speed rises 3.98% on 2B and 2.39% on 4B, and cgroup peak memory falls 7.49% and 8.71%. |
| [K1 memory reads and request time](2026-12-21-k1-throughput.md) | With 256 input tokens and a batch size of 64, r41 cuts request time by 7.36% on 2B and 5.66% on 4B. Both tests disable context checkpoints. |
| [K1 matrix and attention patches](2026-12-21-k1-kernels.md) | Five patches use r35 as the base. Together they reduce prefill reads in r38 and r39. Mean request time increases on both models. |
| [K1 weight reuse and memory reads](2026-12-21-k1-reads.md) | Four rows share each weight load on the vector cores. At 256 input tokens, reads per input token fall 13.14% on 2B and 17.25% on 4B. |
| [K1 prefill defaults and memory traffic](2026-12-21-k1-board.md) | K1 uses two-row weight reuse and C2 by default in r22. At 512 tokens, prefill rates increase by 4.09% on 2B and 9.31% on 4B. The output projection split stays off. |
| [K1 attention stripes](2026-12-21-k1-attention-stripes.md) | The kernel reuses each value across query rows and heads. See the [board tests](2026-12-21-k1-board.md) for the time per block. |
| [K1 history split attention](2026-12-20-k1-history-split.md) | Verified: the history split is the default. Prefill rises 4.42% to 16.93% at 16384 and 32768 tokens ([r20](../reports/raw/k1-history-20261220-r20/measure/summary.json)). First token time falls 4.25% to 14.72%. The 66 operator cells pass ([r21](../reports/raw/k1-history-20261221-r21-op/measure/summary.json)). |
| [K1 prefill duo and attention probe](2026-12-20-k1-probe.md) | Verified: two-row weight reuse with C2 raises prefill 5.66% on 2B and 9.91% on 4B ([r17](../reports/raw/k1-combo-20261220-r17/measure/summary.json)). History chunking lowers the 32768-token attention block 18.71% on 2B and 12.02% on 4B ([r15](../reports/raw/k1-attn-20261220-r15/measure/summary.json)). Q8 lowers 4B decode 34.76% ([r16](../reports/raw/k1-kv-20261220-r16/measure/summary.json)). |
| [K1 cluster balance](2026-12-19-k1-balance.md) | The 4B model completes prefill fastest at 3/16 in both passes. The 2B model gives mixed results at 4/16. The report also compares two decode splits for wide matrices. |
| [Dual-cluster decode split](2026-12-19-k1-dual-cluster-split.md), [headless scan](2026-12-19-k1-headless-scan.md) | Verified: the FFN decode split raises decode throughput 5.41% on 2B and 9.89% on 4B. All tokens match the baseline. The PowerVR texture dot trial is exact and slower than the CPU path. ([raw receipts](../reports/raw/k1-split-20261219-r1/main/run/summary.json)) |
| [K1 prefill and parallel packing](2026-12-19-k1-prefill.md) | Verified: the patch is now the default. The retest passes 10 short cells and 4 long cells (16k and 32k). Default raises 2B prefill 4.53% and cuts server lifetime 6.36%. 4B gains 3.31% prefill and 12.33% lifetime cut. Worst-case free memory stays above 8192 MiB. ([raw receipts](../reports/raw/k1-prefill-20261219-r7/main/run-short/summary.json)) |
| [Split all decode matrices](2026-12-19-k1-split-all.md) | Verified: extending the decode split to attention and GDN projections raises decode throughput 5.83% on 2B and 13.45% on 4B. All 48 output tokens per request match the baseline. Peak memory stays below the 8 GB budget. ([raw receipts](../reports/raw/k1-split-20261219-r4/main/run/summary.json)) |
| [Finals merge defaults](2026-12-18-finals-merge.md) | Verified: `merged-finals-r1.patch` bakes 8-thread, `NativeHeteroPool` + `/dev/tcm`, and `P6` TCM GEMM staging defaults. Full zero-flag `llama-server` rebuild, 4 bitwise regression tests, QEMU P6 gates, K1 unprivileged `0600` + `sudo -n` ABBA (+13.16% 2B, +1.94% 4B) & 3-arm breakdown ([raw receipts](../reports/raw/k1-finals-merged-20261218-r1/board-verify.json)) pass; PowerVR GPU+CPU evaluated as No-Go. |
| [BERT gain head](2026-11-07-bert-gain.md), [r2](2026-11-07-bert-gain-r2.md), [r3](2026-11-07-bert-gain-r3.md) | [Completed](../reports/2026-11-07-bert-gain-results.md): 130 requests pass, 56 fail, and 6 are incomplete. Test replay saves 0.287%; fixed MTP saves 5.194%. The gate rejects adoption. |
| [Per-path ablation](2026-11-06-ablation.md) | [Completed](../reports/2026-11-07-ablation-results.md): all 10 arms pass. Wide RVV is the largest contributor; B1-r2 mainly helps decode. |
| [Official artifact load](2026-11-06-official-load.md) | [Completed](../reports/2026-11-06-official-load-results.md): both official artifacts load and answer Paris. |
| [Long state correctness](2026-11-06-long-state.md) | [Completed](../reports/2026-11-06-long-state-results.md): 2B passes all shapes. 4B failed on the 16-token budget. |
| [4B long state retest](2026-11-06-long-state-4b.md) | [Completed](../reports/2026-11-06-long-state-results.md): 4B recalls the code at 8192 and 16384 with a 256-token budget. The 8192 chunked run diverges at token 157. |
| [Repeat stability](2026-11-05-repeat-stability.md) | [Completed](../reports/2026-11-06-repeat-stability-results.md): 10 requests pass, exit status 0, and each model and shape holds three final-arm records. |
| [Long-prefill profile](2026-11-03-long-prefill-profile.md) | [Completed](../reports/2026-11-07-long-prefill-profile-results.md): 4 of 4 requests pass. Attention self share rises from 11.3% to 18.0% between 8192 and 16384. |
| [Inference placement](2026-10-31-inference-placement.md) | [Completed](../reports/2026-10-31-inference-placement-results.md): two batches pass 40 of 40 calls. No placement arm beats the default by 3%. |
| [Inference bandwidth handoff](2026-10-31-inference-bandwidth-handoff.md) | Measurement handoff for the placement and bandwidth batches. |
| [Memory bandwidth](2026-10-30-memory-bandwidth.md) | [Completed](../reports/2026-10-31-memory-bandwidth-results.md): 210 read samples pass. |
| [Shared memory bandwidth](2026-10-30-memory-bandwidth-shared.md) | [Completed](../reports/2026-10-31-memory-bandwidth-results.md): two-core shared reads reach 8.28-8.30 GB/s. |
| [Natural long-context answers](2026-10-21-long-context-natural.md) | [Completed](../reports/2026-10-22-long-context-natural-results.md): all 12 requests stop naturally and match independent references. Uses the existing r3 binaries and models. |
| [Fixed multi-turn v2](2026-10-21-fixed-multi-turn-v2.md) | Implements per-turn correctness and format warnings. The [gate audit](../reports/2026-10-21-local-multi-turn-gate-audit.md) preserves the prior failures. |
| [IME scalar schedule](2026-10-13-ime-scalar-schedule-r1-protocol.md) | [Completed screen](../reports/2026-10-13-k1-live-inspect-and-scalar-schedule.md): 288 exact native cases pass. All eight performance cells fail advancement. Model timing does not run. |
| [Finite fragment timing protocol R4](2026-10-12-k1-fragment-timing-r4-protocol.md) | Complete-call point estimates use a shared call loop. Same-family checks do not establish accuracy for new algorithm families. |
| [Fragment source protocol R2](2026-10-12-k1-fragment-source-r2-protocol.md) | Real Q8 payload pairs test the source workflow. Model gaps remain explicit, and all candidates remain available. |
| [K1 code fragment evaluator scope](2026-10-12-k1-code-fragment-evaluator-scope.md) | Current focus: single-thread code fragment costs and gains under declared input and cache conditions. Independent checks of new implementations remain pending. |
| [K1 CPU model plan](2026-10-12-k1-cpu-model-plan.md) | CPU model work covers instruction issue, vectors, IME, memory, multiple cores, and independent checks. The sixth state model has wide bounds and retained gain errors. |
| [Local candidate designs](2026-10-08-local-candidate-designs.md) | Proposed only. Four designs define source changes, numerical requirements, and test gates. No new board result. |
| [Fixed K32 M1 specialization](2026-10-07-ime-m1-k32.md) | [Completed negative screen](../reports/2026-10-07-ime-m1-k32-results.md): exact native and full-output checks pass. 144 operator samples fail advancement. The candidate is disabled and the model stages are skipped. |
| [Decode and FFN packing audit](2026-10-07-decode-packing-audit.md) | [Completed](../reports/2026-10-07-decode-packing-results.md): eight matched cold requests are exact and 86 artifacts are verified. Duplicate packing is only 0.024–0.035% of GEMM worker elapsed. The candidate is declined and the monitor is paused. |
| [Local clean-reference quality](2026-10-06-local-clean-reference.md) | [Completed](../reports/2026-10-06-local-clean-reference-results.md): the exact models, the clean source, and same-seed requests are verified. Usefulness is 1/6 and 5/6, with 11 natural stops and one cap. Existing errors persist. Cross-backend causality is limited. |
| [Hybrid SSM complete answers](2026-10-06-ssm-complete-answers.md) | [Completed results](../reports/2026-10-06-ssm-complete-answer-results.md): the mixed-state checks pass, with 24 natural answers and 12 identical pairs. Time is -2.92%/-2.13% and usefulness is 2/6 and 5/6. The adoption gates fail. |
| [Channels-major SSM convolution + RVV](2026-10-06-ssm-conv-rvv.md) | [Repaired screen completed](../reports/2026-10-06-ssm-conv-repaired-results.md): four arms pass 432 cases each. The 32-token graph shows large gains, but a single-token regression rejects unconditional use. The model checks and the timing are skipped, and there is no adoption. |
| [Measured memory/inference roofline](2026-10-05-k1-roofline.md) | Completed: approximately 7 GB/s and 24 matching requests. The routing gains are confirmed. See the [results](../reports/2026-10-06-k1-roofline-results.md). There is no hardware-limit claim. |
| [Original wide RVV](2026-09-26-wide-rvv-fa.md) | Superseded: its 128-byte-vector dispatcher did not activate on K1. |
| [256-bit RVV](2026-09-26-wide-rvv-vlen256.md) | Built, measured, and integrated. Optional patch 0009 is enabled with `SPINE_FA_WIDE_TILE=1` for the tested F16 KV. |
| [Windowed MTP](2026-09-26-windowed-mtp.md) | Optional patch 0010: the draft-memory savings are measured and the speed observations come from a single pair. The MTP long-code limitation remains. |
| [Context speculative gate](2026-09-26-context-spec-gate.md) | Separate proposal, no measured adoption claim. |
| [Page gathering](2026-09-26-page-gather.md) | Evaluated negatively. It is not a full paged allocation and not an adopted acceleration. |
| [Target-logit trace](2026-09-27-spec-logits-trace.md) | Completed diagnostic. The traced source is removed and the original server is rebuilt. |
| [Perfect-draft probe](2026-09-28-perfect-draft-probe.md) | x86 mechanism evidence. There is no K1 optimization and no implemented tie guard. |
| [Compact K1 layout](2026-09-30-k1-attention-layout.md) | Completed native and model pilot with small effects and no adoption. A staged fast screen follows. |
| [Fast-test method](2026-09-30-fast-test-design.md) | Implemented controller and concurrent timing. The corrected screen completed in 8.45 minutes. The model gains are below the threshold. |
| [Attention infrastructure](2026-10-02-attention-infrastructure.md) | Completed: the direct-V gains do not improve model prefill. The GEMM attribution is also completed. The staging bypass results are in the production GEMM routing experiment. |
| [Production GEMM routing](2026-10-03-gemm-routing.md) | Completed: separate prefill and decode bypass modes qualify on both models. The artifacts are verified, experimental, and opt-in. |
| [Checkpoint MTP usefulness](2026-10-03-mtp-usefulness.md) | Completed: the relative quality gates pass and the total latency falls 8.63%/15.22%. The absolute usefulness fails the shared checks and the prose slows down. Checkpoint MTP remains optional and RS is disabled. |
| [Adaptive checkpoint MTP policy](2026-10-03-adaptive-mtp-policy.md) | Implemented and state-tested in the later isolated candidate. The bounded timing is positive for code, and the useful-code checks fail. There is no default change. |
| [Adaptive MTP implementation](2026-10-04-adaptive-mtp-implementation.md) | The isolated server patch is implemented and both native state gates pass. The quality screen stopped on 2B repetition and on a 4B code failure before the timing. See the separate infrastructure screen. There is no adoption result. |
| [Adaptive MTP infrastructure screen](2026-10-05-adaptive-mtp-infrastructure.md) | Completed: 54 requests and code throughput +50.74%/+53.35%. The quality failures are retained and the candidate is unqualified. See the [results](../reports/2026-10-05-adaptive-mtp-results.md). |

Older queued-run instructions explain historical procedures. Consult the
completed reports before you repeat them. The experimental and rejected
patches remain as evidence. They are not all options in the archived helper.
