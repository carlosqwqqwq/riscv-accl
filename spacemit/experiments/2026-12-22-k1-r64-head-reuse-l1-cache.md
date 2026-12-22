# K1 输出头批处理权重复用、L1D K 分块、短批次 IME1 直算与 `p_min` 早停（r64）

## 结论与状态

- 已实现并已验证（全部 100% 数学无损、零额外权重内存、零重训）：
  1. 在 K1 统一源码主干 `~/Projects/spacemit-llama-k1-main/source`（提交 `73926de`，补丁 [2026-12-22-k1-r64-head-reuse-l1-cache.patch](2026-12-22-k1-r64-head-reuse-l1-cache.patch)）中修改 `ggml/src/ggml-cpu/spacemit/ime.cpp`，完成三项改动：
     - **输出头批处理权重复用**：将 `vector_group4_half` 与 `vector_group2_half` 模板化为 `<bool Output>` 并支持 `int accum`，将 `head_columns()` 从逐行 `vector_part<true>` 改为 4 行/2 行批处理，消除 4 行投机验证时 RVV 侧对 `token_embd.weight` 的重复读取（4B 每批省去 `536.4 MB`，2B 在 `d=9` 下每批省去 `482.7 MB`）。
     - **L1D 驻留 K 分块**：为 `vector_group` 增加 `SPINE_K1_K_CHUNK`（默认 `16`，`0` 为关闭），在块内按 `16` 个量化块分段累加，提升 X60 顺序核 `32 KB` L1D 数据缓存命中率。
     - **短批次 IME1 直算扩展**：将 `SPINE_K1_IME_DIRECT_M4` 默认值改为 `1`，并由仅支持 `gemm_m == 4` 扩展至 `gemm_m == 2, 3, 4`（`m=2, 3` 复制第 `0` 行补齐至 4 行量化进线程私有 TCM）。
  2. 在 [worker_r62b.py](../bench/k1-split/worker_r62b.py) 中放开 `mtp_p_min` 参数并修正早停与末批 EOS 交错时的校验逻辑，补齐单元测试 [test_worker_r62b.py](../bench/k1-split/test_worker_r62b.py)。
  3. **Gate 1 与 Gate 2 全部通过**：`objdump -dC` 6/6 函数零栈溢出、零 `__tls_get_addr`；`test-prefill`（5 组）、`test-head`（4 组，共 `2,292,480` 个元素）、`test-barrier`（2 组）全部 `errors=0` / `BARRIER_OK`。
  4. **板端实测全部通过逐词元无损校验**：
     - `r64`（32 项）：A 组（6 项）与 B 组（18 项）共 `24/24` 通过，全部 `19` 个 MTP/DSpark/`p_min` 单元格与各自 `base` 逐词元完全一致（`mismatches=0`）；C 组有 `5` 项因旧版校验器未计入早停交错后的末批 EOS 越界而标记 `mtp_projection`（原始 `r64` 汇总保留为 `27/32`）。使用修复后的 `worker_r62b.py` 离线只读复核全部 `32` 份冻结日志结果为 `32/32 PASSED`。
     - `r64-pmin`（12 项独立复验批次，新目录，含故障注入预检）：`12/12` 通过（`batch.exit=0`，`gate_passed=true`），`8/8` 逐词元完全一致（`mismatches=0`）。

## 构建与门禁收据

- 平台：SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）。
- `r64` 构建收据（复用 `r63` `libllama.so`/`libllama-common.so`/`llama-server`，替换新编 `libggml-cpu.so.0.16.0`）：
  - `libggml-cpu.so.0.16.0`：`2e2edcc1934c8cc7f5b6e4282bfd1333793eea843c54324530e8acf2c62d089f`
  - `libllama.so.0.0.0`：`efdada651566975586fbdff3b09e02e32177950a1db520bddbdcd82441f7eb78`
  - `libllama-common.so.0.0.0`：`ee94a77eec23e5163398acb83856b45e451856c673996d86c6b4542403bd81ef`
- Gate 1（`objdump -dC libggml-cpu.so.0.16.0`）：
  - `vector_group4_half<false>`：`insns=135 tls=0 spills=0 prefetch=5 vfmacc=4 vfnmsac=0`
  - `vector_group4_half<true>`：`insns=139 tls=0 spills=0 prefetch=5 vfmacc=0 vfnmsac=4`
  - `vector_group2_half<false>`：`insns=83 tls=0 spills=0 prefetch=5 vfmacc=2 vfnmsac=0`
  - `vector_group2_half<true>`：`insns=85 tls=0 spills=0 prefetch=5 vfmacc=0 vfnmsac=2`
  - `vector_part_tile<false>`：`insns=55 tls=0 spills=0 prefetch=6 vfmacc=1 vfnmsac=0`
  - `vector_part_tile<true>`：`insns=56 tls=0 spills=0 prefetch=6 vfmacc=0 vfnmsac=1`
- Gate 2：
  - `test-prefill`（默认、`k_chunk=0/m4=1/v=8`、`k_chunk=16/m4=1/v=8`、`k_chunk=16/m4=0/v=8`、`k_chunk=7/m4=1/d=9/v=10`）：5 组均 `K=256 N=2048 checked=391168 errors=0`。
  - `test-head`（`d=8, kc=16`、`d=9, kc=16`、`d=8, kc=7`、`d=9, kc=0`，覆盖 `rows=1..5`）：4 组均 `HEAD K=2048 N=248320 checked=573120 errors=0`。
  - `test-barrier`（`SPINE_K1_BARRIER_PREFILL_SPIN=2000` 与 `50`）：2 组均 `BARRIER_OK sync_rounds=1000 prefill_rounds=1000 threads=8`。

## 1. L1D K 分块配对 A/B（`r64` A 组，6/6 通过）

同二进制配对（`p=6, v=8, m4=1, spin_prefill=2000`，4B `d=8`，2B `d=9`），仅切换 `SPINE_K1_K_CHUNK`：

| 用例 | `k_chunk=0` Prefill (tok/s) | `k_chunk=16` Prefill (tok/s) | Prefill 变化 | 总耗时 (s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B `256/32 f16` | 13.77 | 14.63 | +6.24% | 31.64 → 30.73 | 2.45 → 2.42 |
| 4B `8192/32 f16` | 12.45 | 13.23 | +6.27% | 673.61 → 635.24 | 2.04 → 2.03 |
| 2B `8192/32 f16` | 32.26 | 33.01 | +2.33% | 260.80 → 254.96 | 4.69 → 4.71 |

4B `8192/32` 预填充节省 `38.4 s`，相对仓初基线（`2.53 tok/s`）提升至 `5.23×`。

## 2. 输出头批处理与短批次 IME1 对比（`r64` B 组 vs `r63`，18/18 通过）

| 模型 | 任务 | 方案 | `r64 base` (tok/s) | `r63` MTP (tok/s) | `r64` MTP (tok/s) | 相对 `r63` | 接受数/提出数 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 4B | `zh` | `native-rs3`（`d2t-64k`） | 2.53 | 2.53 | 2.85 | +12.6% | `12/21` |
| 4B | `zh` | `dspark-K4-conf35` | 2.53 | 1.90 | 2.15 | +13.2% | `9/23` |
| 4B | `python` | `native-rs3` | 2.56 | 3.77 | 4.37 | +15.9% | `15/15` |
| 4B | `python` | `dspark-K4-conf35` | 2.56 | 2.70 | 3.10 | +14.8% | `13/18` |
| 4B | `months` | `native-rs3` | 2.54 | 3.28 | 3.60 | +9.8% | `19/21` |
| 4B | `odd` | `native-rs3` | 2.50 | 3.67 | 4.01 | +9.3% | `32/33` |
| 4B | `odd` | `dspark-K3` | 2.50 | 3.83 | 4.23 | +10.4% | `31/33` |
| 2B | `zh` | `native-rs3`（`d2t-64k`） | 5.50 | 4.98 | 6.15 | +23.5% | `12/21` |
| 2B | `python` | `native-rs3`（`lr3e5`） | 5.48 | 6.04 | 7.50 | +24.2% | `15/18` |
| 2B | `python` | `dspark-K3` | 5.48 | 4.87 | 6.10 | +25.3% | `12/24` |
| 2B | `months` | `native-rs3` | 5.38 | 6.32 | 7.88 | +24.7% | `18/21` |

## 3. `native-mtp` `p_min` 早停复验（`r64-pmin`，12/12 通过，`gate_passed=true`）

| 模型 | 任务 | `base` (tok/s) | `p_min=0.5` (tok/s) | `p_min=0.7` (tok/s) | 接受数/提出数（`p_min=0.7`） | 相对 `base`（`p_min=0.7`） |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 4B | `zh`（`d2t-64k`） | 2.58 | 3.18 | 3.55 | `12/12` | +37.6% |
| 4B | `python` | 2.57 | 4.22 | 3.88 | `15/15` | +51.0% |
| 2B | `zh`（`d2t-64k`） | 5.48 | 6.38 | 7.16 | `12/12` | +30.7% |
| 2B | `python`（`lr3e5`） | 5.46 | 7.71 | 7.82 | `15/18` | +43.2% |

## 适用范围

本报告结论仅适用于 SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）、上述模型文件、`r64` 构建（`libggml-cpu.so.0.16.0` 为 `2e2edcc1...`）与单请求短提示词/8K 基准配置。样本数：`r64` 批次共 `32` 项（原始汇总 `27/32` 通过，修复校验器后离线复核 `32/32` 通过），`r64-pmin` 复验批次共 `12` 项（`12/12` 通过，`batch.exit=0`，`gate_passed=true`）。全部聊天单元格逐词元与 `base` 零差异。待办任务：

1. 将 `native-mtp` `d2t-64k` 双语草稿头扩展到更大规模 on-policy 训练数据，并在多轮真实中文对话与长代码生成样本上复测 `p_min=0.5 / 0.7`。阻塞项：无。放行条件：完成训练导出并通过 K1 配对批次（`gate_passed=true` 且逐词元与 `base` 零差异）。
2. 评估按词频重排的两段式 `lm_head` 剪枝以进一步压缩直接解码权重读取量（重点针对 `lm_head` 占比约 `25%` 的 2B）。阻塞项：无。放行条件：给出与 `base` 的贪心分歧率统计或精确 MIPS 上界证明，并完成 K1 配对测速。
3. 将 `dspark-warmstart` 的 `d2t-64k` 导出与 `markov_w2` 4 核并行化补齐，与 `native-rs3` 在同词表下对照。阻塞项：无。放行条件：`markov_w2` 扫描耗时显著低于 `22 ms` 且通过 K1 同词表对照批次（`gate_passed=true`）。
