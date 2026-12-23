# K1 遗留项复核：重复采样方差、静态审计、perf 与 q8_0 回归（r66c）

**已验证。** 本批次在 `r65-final` 构建上完成三类复核：4B `8192/32` 分阶段屏障与最优配置的重复采样、热点内核的静态反汇编审计、解码注意力算子与 `perf stat` 重测。批次共 `15` 项功能与计时单元全部通过（`batch.exit=0`，`gate_passed=true`），无代码改动。

## 结论与状态

- 已验证（`r66c` `15/15` 通过，`gate_passed=true`）：
  1. 4B `8192/32` 分阶段屏障在 `r65-final` 默认配置下：`spin0` 预填充均值 `12.311 tok/s`（3 次极差 `0.287 tok/s`），`spin2000` 均值 `13.040 tok/s`（极差 `0.076 tok/s`）；预填充提高 `5.92%`，解码提高 `0.30%`。
  2. 最优配置 chat 重复采样：4B `zh` `native-rs3` 均值 `2.898 tok/s`、4B `python` `native-rs3` 均值 `4.368 tok/s`、2B `zh` `native-rs3` 均值 `6.007 tok/s`；9 项输出全部正确。
  3. 静态反汇编审计 14 个目标函数：全部 `tls=0`；`rvv::quantize_a_4row_i8_hp` 与回退路径 `ggml_gdn_decode_step_rvv_generic` 各含 `1` 条向量寄存器栈溢出；其余热路径函数 `spills=0`，其中 `ggml_gdn_decode_step_rvv` 含 `8` 条 `prefetch.r`。
  4. 解码注意力算子复测（4 次/组）：`q8_0 2B 8192` 均值 `3.835 ms`、中位数 `3.236 ms`（记录 r50 `3.166 ms`；中位数 `+2.2%`、均值 `+21.1%`）；`q8_0 2B 16384` 均值 `6.900 ms`、中位数 `6.611 ms`（r50 `6.477 ms`；中位数 `+2.1%`、均值 `+6.5%`）；`4B 8192` 均值 `6.472 ms`、中位数 `6.219 ms`（r50 `7.201 ms`）。`q8_0 2B 8192` 中位数低于 r53 的 `3.361 ms`（`-3.7%`），均值高于 r53（`+14.1%`）。4 次观测噪声大，`r53` 的回归结论需要按 8 次重复与重建的 r50 基线复核。
  5. `perf stat`（`tg16`，`r64` 对比 `r65-final`）：2B 周期 `65.92B → 65.71B`、指令 `14.58B → 14.67B`、墙钟 `9.812 → 9.815 s`；4B 周期 `143.51B → 136.52B`、指令 `31.10B → 28.54B`、墙钟 `17.49 → 16.58 s`。
- 来源说明：`k1-leftover-20261223-r66` 与 `k1-leftover-20261223-r66b` 为准备脚本错误的失败尝试（`batch.exit=1`，均未进入测量单元）。第 1–3 节与总结使用 `k1-leftover-20261223-r66c` 的原始记录；第 4 节的 r50/r53 对比值引自 [r53 报告](2026-12-22-k1-sprint.md) 第 2 节；第 5 节的 r64 对比使用 `k1-cache-20261222-r64` 构建。

## 平台、构建与门禁

- 平台：SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）。
- 构建：`r65-final`（统一主干 `76e6dd1`），`libggml-cpu.so.0.16.0` SHA-256 `940e6b53a423b5aa72b38f7eaadc343a70e15482d6122c8df68e72cb94fcc0db`。
- 执行器：仓库 [worker_r62b.py](../bench/k1-split/worker_r62b.py) 与板端 `board_controller.py`（`k1-prefill-20261219-r7/main`）。故障注入预检按预期返回 `gate_passed=false`（[injection.log](../reports/raw/k1-leftover-20261223-r66c/injection.log)）。正式批次 [summary.json](../reports/raw/k1-leftover-20261223-r66c/measure/summary.json) 为 `passed=15`、`failed=0`、`incomplete=0`、`blocked=0`、`unattempted=0`，`batch.exit=0`。
- 单元配置：[plan.json](../reports/raw/k1-leftover-20261223-r66c/plan.json)；`op/` 脚本与日志见 [static-audit.log](../reports/raw/k1-leftover-20261223-r66c/op/static-audit.log)、[decode-summary.json](../reports/raw/k1-leftover-20261223-r66c/op/decode-summary.json)、[perf-stat.log](../reports/raw/k1-leftover-20261223-r66c/op/perf-stat.log)。

## 1. 4B `8192/32` 重复采样（6 项）

固定配置与 `r65-final` 单元 `02-4B-p8192` 相同：`SPINE_K1_SPLIT_VERIFY=8`、`SPINE_K1_IME_DIRECT_M4=1`、`SPINE_K1_K_CHUNK=16`、`SPINE_SPEC_RS=0`、`SPINE_K1_SPLIT_MTP=0`、`kv_type=f16`、`context=12288`、`n_predict=32`、`threads=8`；仅切换 `SPINE_K1_BARRIER_PREFILL_SPIN`（`0` 或 `2000`）。`r62b` 报告的 `+13.76%` 使用旧构建默认值；`r65-final` 默认含 `SPINE_K1_K_CHUNK=16` 与 `SPINE_K1_IME_DIRECT_M4=1`，因此 `spin0` 预填充基线由 `10.90` 升至 `12.311 tok/s`。

| 臂 | 重复 | Prefill (tok/s) | Decode (tok/s) | 峰值 VmHWM (KiB) |
| --- | ---: | ---: | ---: | ---: |
| `spin0` | 1 | 12.173 | 2.025 | 5,853,404 |
| `spin0` | 2 | 12.301 | 2.003 | 5,854,048 |
| `spin0` | 3 | 12.460 | 2.034 | 5,854,300 |
| `spin2000` | 1 | 13.036 | 2.009 | 5,854,172 |
| `spin2000` | 2 | 13.080 | 2.026 | 5,854,044 |
| `spin2000` | 3 | 13.004 | 2.044 | 5,853,948 |
| `spin0` 均值 | 3 | **12.311** | 2.021 | — |
| `spin2000` 均值 | 3 | **13.040** | 2.027 | — |
| 差异 | — | **+5.92%** | **+0.30%** | — |

## 2. Chat 重复采样（9 项）

配置与 `r65-final` chat 单元相同：`SPINE_K1_BARRIER_PREFILL_SPIN=2000`、`SPINE_K1_SPLIT_VERIFY=8`、`SPINE_K1_IME_DIRECT_M4=1`、`SPINE_K1_K_CHUNK=16`、`SPINE_SPEC_RS=1`、`SPINE_K1_SPLIT_MTP=1`、`context=12288`、`threads=8`；2B 另设 `SPINE_K1_SPLIT_DECODE=9`。

| 模型 | 任务 | 方案 | Decode 3 次 (tok/s) | 均值 | 正确 |
| --- | --- | --- | --- | ---: | ---: |
| 4B | `zh` | `native-rs3` | 2.899 / 2.923 / 2.873 | **2.898** | 3/3 |
| 4B | `python` | `native-rs3`（`d2t-32k`） | 4.331 / 4.332 / 4.441 | **4.368** | 3/3 |
| 2B | `zh` | `native-rs3` | 5.746 / 6.137 / 6.139 | **6.007** | 3/3 |

2B `zh` 的 3 次极差为 `0.393 tok/s`（6.5%）；`r65-final` 单次点测 `6.27 tok/s` 落在该区间内。按表中 3 位小数显示值，4B 两项极差分别为 `0.050` 与 `0.110 tok/s`。

## 3. 静态反汇编审计（14 个符号）

数据来自 [static-audit.json](../reports/raw/k1-leftover-20261223-r66c/op/static-audit.json)。

| 符号 | insns | `__tls_get_addr` | 向量溢出 | `prefetch.r` |
| --- | ---: | ---: | ---: | ---: |
| `quantize_a_4row_i8`（rvv） | 382 | 0 | 0 | 0 |
| `quantize_a_4row_i8k`（rvv） | 692 | 0 | 0 | 0 |
| `quantize_a_4row_i8_hp`（rvv） | 783 | 0 | 1 | 0 |
| `quantize_a_4row_i8`（ime1） | 20 | 0 | 0 | 0 |
| `spine_k1_ssm_conv_cpu` | 484 | 0 | 0 | 0 |
| `ggml_compute_forward_ssm_conv` | 229 | 0 | 0 | 0 |
| `forward_rms_norm_f32`（rvv） | 203 | 0 | 0 | 0 |
| `ggml_compute_forward_rms_norm_mul_fused` | 512 | 0 | 0 | 0 |
| `ggml_compute_forward_add_rms_norm_mul_fused` | 438 | 0 | 0 | 0 |
| `ggml_compute_forward_rms_norm` | 395 | 0 | 0 | 0 |
| `ggml_compute_forward_rope` | 17 | 0 | 0 | 0 |
| `spine_k1_gdn_prefill128` | 44 | 0 | 0 | 0 |
| `ggml_gdn_decode_step_rvv` | 153 | 0 | 0 | 8 |
| `ggml_gdn_decode_step_rvv_generic` | 59 | 0 | 1 | 0 |

## 4. 解码注意力算子复测（8 组配置，各 4 次）

基准为 [r53 报告](2026-12-22-k1-sprint.md) 第 2 节记录的 `r50`/`r53` ABBA 均值（每组 4 次观测）。按相对中位数偏离超过 `10%` 的口径，本批 8 组中有 5 组出现离群观测（例如 `f16 2B 8192` 的 `8.511 ms`、`q8_0 2B 8192` 的 `5.720 ms`、`q8_0 2B 16384` 的 `8.109 ms`），故同时列出中位数与均值。

| 缓存 | 模型 | 历史 | 4 次观测 (ms) | 中位数 (ms) | 均值 (ms) | r50 记录 (ms) | r53 记录 (ms) | 最大误差 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `f16` | 2B | 8192 | 5.466 / 5.519 / 8.511 / 5.509 | 5.514 | 6.251 | 6.428 | 5.142 | `4.608e-06` |
| `f16` | 2B | 16384 | 10.477 / 8.919 / 10.560 / 10.384 | 10.431 | 10.085 | 12.591 | 9.724 | `4.804e-06` |
| `f16` | 4B | 8192 | 11.403 / 11.194 / 11.428 / 11.411 | 11.407 | 11.359 | 20.890 | 10.777 | `5.201e-06` |
| `f16` | 4B | 16384 | 21.602 / 21.865 / 21.949 / 21.859 | 21.862 | 21.819 | 41.582 | 21.248 | `4.750e-06` |
| `q8_0` | 2B | 8192 | 3.148 / 3.292 / 5.720 / 3.179 | 3.236 | 3.835 | 3.166 | 3.361 | `5.197e-06` |
| `q8_0` | 2B | 16384 | 6.320 / 8.109 / 6.902 / 6.269 | 6.611 | 6.900 | 6.477 | 7.426 | `4.856e-06` |
| `q8_0` | 4B | 8192 | 7.323 / 6.265 / 6.173 / 6.128 | 6.219 | 6.472 | 7.201 | 7.122 | `5.171e-06` |
| `q8_0` | 4B | 16384 | 12.573 / 12.399 / 12.547 / 12.439 | 12.493 | 12.490 | 12.316 | 12.301 | `4.933e-06` |

`q8_0 2B 8192` 与 `16384` 的中位数相对 r50 分别为 `+2.2%` 与 `+2.1%`，均值相对 r50 分别为 `+21.1%` 与 `+6.5%`。`q8_0 2B 8192` 的中位数低于 r53 记录值 `3.361 ms`（`-3.7%`），均值 `3.835 ms` 高于 r53（`+14.1%`）；`r53` 记录的 `+6.17%`/`+14.66%` 回归需要按 8 次重复与重建的 r50 基线复核。

## 5. `perf stat`（`tg16`，每项 1 次）

`llama-bench -p 0 -n 16 -t 8 -r 1`，计数器 `cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u`。`r65-final` 列来自 `k1-leftover-20261223-r66/main/build/bin` 与其 `r65-final` 副本（`libggml-cpu.so.0.16.0` 同为 SHA-256 `940e6b53…`）。

| 版本 | 模型 | `cycles:u` | `instructions:u` | IPC | L1D 缺失 | 墙钟 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `r64` | 2B | 65,919,338,983 | 14,582,274,436 | 0.22 | 62,569,791 | 9.812 |
| `r65-final` | 2B | 65,708,076,143 | 14,672,785,804 | 0.22 | 63,131,362 | 9.815 |
| `r64` | 4B | 143,506,751,768 | 31,103,665,921 | 0.22 | 138,403,751 | 17.490 |
| `r65-final` | 4B | 136,524,362,988 | 28,542,177,191 | 0.21 | 139,756,978 | 16.581 |

## 适用范围

- 配置：SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）；`r65-final` 构建与 `r64` 构建（`k1-cache-20261222-r64/main/build/bin`）；模型 `4B-orig-d2t64k.gguf`、`4B-orig-d2t32k.gguf`（`k1-mtp-20261222-r60/models`）与 `2B-orig-d2t64k.gguf`（`k1-mtp-20261222-r61/models`）。
- 样本数：`r66c` 正式批次 `15` 项（6 项 4B `8192/32` 重复采样、9 项 chat 重复采样），`batch.exit=0`；op 含 8 组算子配置各 4 次、`perf stat` 2 模型 × 2 版本各 1 次、静态审计 14 个符号。
- 任务：算子计时每项 4 次观测噪声大，中位数与均值的幅度差异大（相对 r50：中位数 `+2.2%`/`+2.1%`，均值 `+21.1%`/`+6.5%`）；按 8 次重复并用统一口径重测。阻塞：无。解除条件：完成 8 次重复并把结果写回本报告。
- 任务：`r50` 构建目录已从板端清理，算子基准采用 [r53 报告](2026-12-22-k1-sprint.md) 记录数值；若需独立复测 r50，需要重建该构建。阻塞：板端 `k1-q8kv-20261221-r50/main/build/bin` 缺失。解除条件：重建 r50 构建并按 `op/decode_abba.py` 同条件复测。
- 16K/32K 长上下文与 8 GB 控制组矩阵的开放项见 [路线图](2026-12-22-k1-roadmap.md)。
