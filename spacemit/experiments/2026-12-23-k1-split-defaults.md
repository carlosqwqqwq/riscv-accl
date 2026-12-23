# K1 分流默认值落地：`SPLIT_MTP=1` 与 `SPLIT_VERIFY=8`（r67 / r68b）

**已验证。** 本批次先在 `r65-final` 构建上配对测量两个已验证开关的收益（`r67`），再把 `SPINE_K1_SPLIT_MTP=1` 与 `SPINE_K1_SPLIT_VERIFY=8` 设为编译期默认值（K1 主干提交 `083dc13`），并在新构建上验证默认值、环境变量覆盖与数值门禁（`r68b`）。全部输出逐词元正确，无算法改动。

## 结论与状态

- 已验证（`r67` `36/36`，`r68b` `12/12`，`batch.exit=0`，`gate_passed=true`）：
  1. `r67` 四臂配对（每组 3 次重复的均值守恒）：4B `zh` 默认 `2.658` → `v8+mtp1` `2.931 tok/s`（`+10.3%`）；4B `python` `3.954` → `4.413 tok/s`（`+11.6%`）；2B `zh` `5.383` → `5.943 tok/s`（`+10.4%`）。
  2. `r68b` 新构建（`libggml-cpu.so.0.16.0` SHA-256 `76f4143f0efff483f84f5b53cb462b84c75966595cf4f6983a03b924552e8829`）不设 `SPINE_K1_SPLIT_VERIFY` 与 `SPINE_K1_SPLIT_MTP` 时：4B `zh` 均值 `2.938 tok/s`（旧默认 `2.658`，`+10.6%`）、4B `python` `4.515 tok/s`（旧默认 `3.954`，`+14.2%`）、2B `zh` `6.039 tok/s`（旧默认 `5.383`，`+12.2%`）。
  3. 环境变量仍可覆盖新默认：显式设置 `SPINE_K1_SPLIT_VERIFY=6` 与 `SPINE_K1_SPLIT_MTP=0` 时，4B `zh` `2.692`、4B `python` `3.944`、2B `zh` `5.812 tok/s`。
  4. 门禁：`test-gdn` `PASS: 158 cases`；`test-prefill` 默认与 `SPINE_K1_IME_DIRECT_M4=0` 均 `checked=391168 errors=0`；`test-head` `d=8` 与 `d=9` 均 `checked=573120 errors=0`。
  5. 验证器同步：`worker_r62b.py` 的默认值与编译默认一致（`verify=8`、`split_mtp=1`），并新增单元测试 `test_split_defaults_match_build`（`spacemit/bench/k1-split/test_worker_r62b.py`，4 项单测通过）。
- 失败尝试记录：`k1-defaults-20261223-r68` 的 12 项中 9 项默认臂返回 `failure_reason=split_pack`（`failed=9`、`passed=3`），原因是 `worker_r62b.py` 仍按旧默认（`verify=6`、`split_mtp=0`）推导期望的打包记录；同步验证器默认值后在 `k1-defaults-20261223-r68b` 重新运行并通过。

## 平台、构建与门禁

- 平台：SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）。
- `r67` 使用 `r65-final` 构建（`libggml-cpu` SHA-256 `940e6b53a423b5aa72b38f7eaadc343a70e15482d6122c8df68e72cb94fcc0db`），通过环境变量切换四臂。
- `r68b` 使用 K1 主干 `083dc13` 编出的 `libggml-cpu.so.0.16.0`（SHA-256 `76f4143f…`）；`llama-server`、`libllama.so`、`libllama-common.so` 复用 `r65-final` 构建，三者的 `libllama.so` 与 `libllama-common.so` SHA-256 与 `r65-final` 收据一致。收据见 [build-receipt.json](../reports/raw/k1-defaults-20261223-r68b/build-receipt.json)。
- 执行器：[worker_r62b.py](../bench/k1-split/worker_r62b.py) 与板端 `board_controller.py`。`r67` [summary.json](../reports/raw/k1-defaults-20261223-r67/measure/summary.json) 为 `passed=36`、`failed=0`；`r68b` [summary.json](../reports/raw/k1-defaults-20261223-r68b/measure/summary.json) 为 `passed=12`、`failed=0`。
- `r68b` 门禁日志：[gate-gdn.log](../reports/raw/k1-defaults-20261223-r68b/op/gate-gdn.log)、[gate-prefill-default.log](../reports/raw/k1-defaults-20261223-r68b/op/gate-prefill-default.log)、[gate-prefill-m40.log](../reports/raw/k1-defaults-20261223-r68b/op/gate-prefill-m40.log)、[gate-head.log](../reports/raw/k1-defaults-20261223-r68b/op/gate-head.log)。

## 1. `r67` 四臂配对消融（36 项，全部通过）

配置与 `r65-final` chat 单元相同：`SPINE_K1_BARRIER_PREFILL_SPIN=2000`、`SPINE_K1_IME_DIRECT_M4=1`、`SPINE_K1_K_CHUNK=16`、`SPINE_SPEC_RS=1`、`context=12288`、`threads=8`；2B 另设 `SPINE_K1_SPLIT_DECODE=9`。四臂只改变 `SPINE_K1_SPLIT_VERIFY` 与 `SPINE_K1_SPLIT_MTP`：`default` 为均不设置（旧默认 `verify=6`、`mtp=0`），`v8` 只设 `VERIFY=8`，`mtp1` 只设 `MTP=1`，`v8-mtp1` 同时设置。

| 用例 | 臂 | Decode 3 次 (tok/s) | 均值 (tok/s) | 相对 default |
| --- | --- | --- | ---: | ---: |
| 4B `zh` | `default` | 2.768 / 2.639 / 2.565 | 2.658 | — |
| 4B `zh` | `mtp1` | 2.563 / 2.772 / 2.632 | 2.656 | −0.1% |
| 4B `zh` | `v8` | 2.653 / 2.627 / 2.899 | 2.726 | +2.6% |
| 4B `zh` | `v8-mtp1` | 2.867 / 3.024 / 2.900 | **2.931** | **+10.3%** |
| 4B `python` | `default` | 4.007 / 3.880 / 3.974 | 3.954 | — |
| 4B `python` | `mtp1` | 4.017 / 4.089 / 4.093 | 4.066 | +2.8% |
| 4B `python` | `v8` | 4.048 / 4.097 / 4.051 | 4.065 | +2.8% |
| 4B `python` | `v8-mtp1` | 4.491 / 4.426 / 4.323 | **4.413** | **+11.6%** |
| 2B `zh` | `default` | 5.257 / 5.618 / 5.273 | 5.383 | — |
| 2B `zh` | `mtp1` | 5.676 / 5.668 / 5.729 | 5.691 | +5.7% |
| 2B `zh` | `v8` | 5.959 / 5.570 / 5.601 | 5.710 | +6.1% |
| 2B `zh` | `v8-mtp1` | 5.929 / 5.850 / 6.050 | **5.943** | **+10.4%** |

全部 36 项质量校验通过（逐词元正确）。

## 2. `r68b` 默认值落地验证（12 项，全部通过）

新构建中 `split_mtp()` 缺省返回 `true`，`verify_share()` 缺省为 `8`（K1 主干提交 `083dc13`）。`newdefault` 臂不设置上述两个变量；`oldoverride` 臂显式设置 `SPINE_K1_SPLIT_VERIFY=6` 与 `SPINE_K1_SPLIT_MTP=0`。

| 用例 | 臂 | Decode (tok/s) | 均值 (tok/s) | 旧默认（`r67`）均值 | 相对旧默认 |
| --- | --- | --- | ---: | ---: | ---: |
| 4B `zh` | `newdefault`（3 次） | 3.051 / 2.868 / 2.897 | **2.938** | 2.658 | **+10.6%** |
| 4B `zh` | `oldoverride`（1 次） | 2.692 | 2.692 | 2.658 | +1.3% |
| 4B `python` | `newdefault`（3 次） | 4.508 / 4.520 / 4.518 | **4.515** | 3.954 | **+14.2%** |
| 4B `python` | `oldoverride`（1 次） | 3.944 | 3.944 | 3.954 | −0.3% |
| 2B `zh` | `newdefault`（3 次） | 6.112 / 6.127 / 5.878 | **6.039** | 5.383 | **+12.2%** |
| 2B `zh` | `oldoverride`（1 次） | 5.812 | 5.812 | 5.383 | +8.0% |

## 适用范围

- 配置：SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）；`r67` 使用 `r65-final` 构建，`r68b` 使用 K1 主干 `083dc13` 新编 `libggml-cpu.so.0.16.0`（`76f4143f…`）；模型 `4B-orig-d2t64k.gguf`、`4B-orig-d2t32k.gguf`（`k1-mtp-20261222-r60/models`）与 `2B-orig-d2t64k.gguf`（`k1-mtp-20261222-r61/models`）；全部单元为单请求短对话配置（`context=12288`、`threads=8`）。
- 样本数：`r67` `36` 项（3 用例 × 4 臂 × 3 次重复），`r68b` `12` 项（3 用例 × 3 次新默认 + 1 次旧值覆盖），`batch.exit=0`、`gate_passed=true`；门禁 4 项（`test-gdn` 1 项、`test-prefill` 2 项、`test-head` 2 组）。`r68` 失败尝试 9/12 失败（`split_pack`），原始记录保留在 `spacemit/reports/raw/k1-defaults-20261223-r68/`。
- 任务：2B 的最优解码分列为 `d=9`（4B 为 `d=8`），当前仍靠环境变量 `SPINE_K1_SPLIT_DECODE=9` 设置；按模型选择解码分列的默认机制需要单独设计与复测。阻塞：无。解除条件：完成按模型选择逻辑并通过 K1 配对批次（`gate_passed=true`）。
- 任务：本次配对只覆盖短对话（单轮）用例；多轮真实对话与长代码样本的默认值回归见 [路线图](2026-12-22-k1-roadmap.md) 开放任务 4。阻塞：无。解除条件：完成多轮真实中文对话与长代码生成样本对照并通过 K1 配对批次（`gate_passed=true`、逐词元与 `base` 零差异）。
