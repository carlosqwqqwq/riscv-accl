# K1 短批次权重复用、分阶段屏障与 MTP 层分列实验（r62 / r62b）

## 结论与状态

- 已实现并已验证（`r62`、`r62b`）：
  1. 在 `ime.cpp` 中增加 `split_den = 16` 非对称分列（`SPINE_K1_SPLIT_PREFILL` 默认 `6`、`SPINE_K1_SPLIT_DECODE` 默认 `8`、`SPINE_K1_SPLIT_HEAD_DECODE`、`SPINE_K1_SPLIT_VERIFY` 默认等于 prefill），并新增零溢出 `vector_part_tile<true/false>` 与 `vector_group2_half` 汇编路径。
  2. 修复 `rows = 2..15` 短批次下 RVV（RISC-V Vector，向量扩展）簇重复读取权重 4 次的缺陷，改为按列切分并启用 `RowStep = 1` 的 `vector_group<4, 1>` / `vector_group<2, 1>`。
  3. 在 `spacemit_spert_adapter.cpp` 与 `ggml-cpu.c` 中实现分阶段两段式屏障 `spacemit_spert_grid_sync_prefill()`：仅当 `is_ime && node->op == GGML_OP_MUL_MAT && node->ne[1] >= 8` 时启用 `SPINE_K1_BARRIER_PREFILL_SPIN`（默认 `2000`）与 `futex` 休眠唤醒；解码与短批次（`rows < 8`）保留纯 `pause` 自旋，不包含 `seq_cst` 栅栏与 `futex` 系统调用。
  4. 在 `r62b` 中新增 `SPINE_K1_SPLIT_MTP`，支持将 Qwen3.5 MTP（Multi-Token Prediction，多词元预测）层（`blk.24` / `blk.32`）的注意力、前馈、`nextn.eh_proj` 与 `nextn.shared_head_head` 纳入双簇切分。
  5. 新增 `SPINE_K1_IME_DIRECT_M4`（跳过 `gemm_m == 4` Q4_0 的 TCM 权重拷贝与等待）。
- 默认值：`SPINE_K1_IME_DIRECT_M4` 已由 `r64` 默认设为 `1`；`SPINE_K1_SPLIT_MTP=1` 与 `SPINE_K1_SPLIT_VERIFY=8` 已由 K1 主干 `083dc13` 设为默认值（`r67` 测量收益，`r68b` 验证），见 [默认值报告](2026-12-23-k1-split-defaults.md)。
- 任务：将 `r62b` 合并后的 K1 主干（`~/Projects/spacemit-llama-k1-main/source`，提交 `1adefdb`）执行完整 8K/16K/32K 长上下文回归与多轮质量门禁。

## 平台、构建与门禁

- 测试平台：SpacemiT K1 MUSE-Pi-Pro（8 核：`cpus0_3` IME1、`cpus4_7` RVV，16 GB RAM，32-bit LPDDR4X-2666）。
- 汇总补丁：[2026-12-22-k1-r62-r63-shortbatch-barrier-dspark.patch](2026-12-22-k1-r62-r63-shortbatch-barrier-dspark.patch)。
- `r62b` 构建产物：`libggml-cpu.so.0.16.0`（SHA-256：`e527847210fa5b25dcf7ea16fb32f46299504d7dcf371eed9ac8baed71ecc572`）。
- 静态反汇编门禁（`objdump -dC`）：
  - `vector_group4_half`：`spills=0`、`tls=0`、`prefetch.r=5`。
  - `vector_group2_half`：`spills=0`、`tls=0`、`prefetch.r=5`。
  - `vector_part_tile<true>`：`spills=0`、`tls=0`、`prefetch.r=6`。
  - `vector_part_tile<false>`：`spills=0`、`tls=0`、`prefetch.r=6`。
  - 合计 `prefetch.r=22`；`spacemit_spert_grid_sync_prefill` 包含 `SYS_futex`（`98`）、`FUTEX_WAIT_PRIVATE`（`128`）、`FUTEX_WAKE_PRIVATE`（`129`）与 `pause`。
- 数值与屏障门禁：
  - `test-prefill` 在 4 组配置（`v8/m4_0`、`v10/m4_0`、`v12/m4_1`、`d9/v10/m4_0`）下覆盖 13 种行数（`1, 2, 3, 4, 5, 7, 9, 15, 16, 17, 31, 32, 49`），全部为 `checked=391168 errors=0`。
  - `test-barrier` 在 `SPINE_K1_BARRIER_PREFILL_SPIN=2000` 与 `50` 下均输出 `BARRIER_OK sync_rounds=1000 prefill_rounds=1000 threads=8`。
- `r62b` 正式批次结果：`batch.exit=0`，`23/23` 通过（无失败、无中断、无阻塞、无跳过），`gate_passed=true`。

## 实测结果

### 1. 长上下文 `8192/32` F16 分阶段屏障对照（`r62b`）

| 模型与分列 | 屏障参数 | Prefill (tok/s) | Prefill 耗时 (s) | Decode (tok/s) | Decode 耗时 (s) | 变化 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 2B `d=9` | `spin0` | 31.08 | 263.54 | 4.62 | 6.92 | 基线 |
| 2B `d=9` | `spin2000` | 31.45 | 260.48 | 4.62 | 6.93 | Prefill `+1.19%`，Decode `0.00%` |
| 4B `d=8` | `spin0` | 10.90 | 751.78 | 2.02 | 15.85 | 基线 |
| 4B `d=8` | `spin2000` | 12.40 | 660.60 | 2.04 | 15.66 | Prefill `+13.76%`（省 `91.2 s`），Decode `+0.99%` |

### 2. Verify 分流扫描（4B、`rs=3`、`p=6, d=8, spin=2000, m4=0, smtp=0`）

| 任务 | `v=8` (tok/s) | `v=9` (tok/s) | `v=10` (tok/s) | `v=11` (tok/s) | `v=12` (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B `zh`（`d2t-64k`，`12/21`） | 2.57 | 2.41 | 2.43 | 2.40 | 2.28 |
| 4B `python`（`d2t-32k`，`15/15`） | 3.77 | — | 3.61 | — | 3.59 |

结果说明在 `rows=4` 下，`v=8`（50:50）为本组扫描的最优分流点；`v>8` 会让向量簇承担过多列而拖慢总耗时。

### 3. `SPINE_K1_SPLIT_MTP=1` 同配置配对对照（`v=10, m4=0`）

| 任务 | `smtp=0` (tok/s) | `smtp=1` (tok/s) | 相对变化 |
| --- | ---: | ---: | ---: |
| 4B `zh`（`12/21`） | 2.43 | 2.50 | `+2.9%` |
| 4B `python`（`15/15`） | 3.61 | 3.73 | `+3.3%` |
| 4B `months`（`19/21`） | 3.16 | 3.32 | `+5.1%` |
| 2B `zh`（`d=9`，`12/21`） | 5.06 | 5.06 | `0.0%` |
| 2B `python`（`d=9`，`15/18`） | 6.09 | 6.20 | `+1.8%` |

## 适用范围

本报告结论仅适用于上述 SpacemiT K1 平台、模型文件、`r62b` 二进制与单请求（`n_parallel=1`）配置。样本数：`r62b` 正式批次共 `23` 项，各配置为单样本点测；`r62` 批次（`35` 项）因沿用旧版 `worker.py` 断言返回 `batch.exit=1`，已在 `r62b` 更新 [worker.py](../bench/k1-split/worker.py) 并通过 `batch.exit=0` 验收。待办任务：

1. 对 4B `8192/32` 分阶段屏障与 `v=8, m4=1, smtp=1` 补充 3 次重复采样以确认方差。
2. 在统一主干 `~/Projects/spacemit-llama-k1-main/source` 上补跑 16K 与 32K 长上下文验收。
