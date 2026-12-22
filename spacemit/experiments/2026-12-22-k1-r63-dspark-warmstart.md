# K1 热启动半自回归 DSpark 草稿头训练与实测（r63）

## 结论与状态

- 已实现并已验证：
  1. 在 Google Colab L4 完成 7 组草稿头训练（`native-mtp`、`dspark-semi-ar` 从零训练、`dspark-warmstart` 热启动半自回归），全部权重完成 Google Drive 与本地双端校验；Colab 实例已停止。
  2. 实现零依赖 GGUF 打包与写入工具（`lab/mtp-train/apply_dspark_bundle_k1.py`），将 15 个 `blk.{L}.*` MTP 权重原位更新并追加 7 个 DSpark 张量（`dspark_slot_emb`、`dspark_markov_w1`、`dspark_markov_gate.{weight,bias}`、`dspark_markov_w2`、`dspark_conf.{weight,bias}`），14 个 RMSNorm 均值与原 GGUF 对齐到 4 位小数。
  3. 在 K1 `llama.cpp` 运行时（[2026-12-22-k1-r62-r63-shortbatch-barrier-dspark.patch](2026-12-22-k1-r62-r63-shortbatch-barrier-dspark.patch)）中实现单次 `K` 行并行草稿前向、RVV F16 低秩门控 Markov 解码（`__gnu_h2f_ieee=0`、`vfwcvt.f.f.v=3`、`vfmacc.vv=4`）、`SPINE_SPEC_DSPARK_CONF_MIN` 置信度早停与 `SPINE_SPEC_DSPARK=0` 回退。
  4. `r63dspark` 正式批次共 `32` 项全部通过（`batch.exit=0`，`gate_passed=true`）。
- 实测结论：
  - 在接受率接近串行 AR（Auto-Regressive，自回归）的任务上，单次并行 DSpark 确实更快：4B `odd` 上 `dspark-K3` 达到 `3.83 tok/s`（`15.76 s`，`31/33`），高于 `native-rs3` 的 `3.67 tok/s`（`+4.4%`）与 `base` 的 `2.49 tok/s`（`+53.8%`）。
  - 在 `zh`/`python`/`months` 任务上，半自回归接受长度低于串行 `native-rs3`，因此默认推荐继续保留 `native-rs3`（`p=6, d=8(4B)/9(2B), v=8, m4=1, smtp=1, spin=2000`）。
  - 置信度截断 `SPINE_SPEC_DSPARK_CONF_MIN=0.35` 在 `dspark-K4` 上实现零接受损失提速：4B `zh` 从 `1.51` 升至 `1.90 tok/s`（`+25.8%`，接受数同为 `9`）；4B `python` 从 `2.28` 升至 `2.70 tok/s`（`+18.4%`，接受数同为 `13`）。
- 未实现：未将 `markov_w2` 扫描（单线程 `22.2–24.4 ms` / 4 槽）并行化到 4 核。
- 任务：为 4B `dspark-warmstart` 导出 `d2t-64k` 词表头并在中文任务上与 `4B-orig-d2t64k` 同词表对照。

## 构建与门禁收据

- 平台：SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）。
- `r63` 构建收据：
  - `libggml-cpu.so.0.16.0`：`e527847210fa5b25dcf7ea16fb32f46299504d7dcf371eed9ac8baed71ecc572`
  - `libllama.so.0.0.0`：`efdada651566975586fbdff3b09e02e32177950a1db520bddbdcd82441f7eb78`
  - `libllama-common.so.0.0.0`：`9a2eab841cdd595eec6aa95804a58ac19a6b8e9473f377518bd7f5c15412d182`
- Gate 5（`python` 提示词，`K=4`）：
  - `4B-dspark`（`dspark=1`）：精确匹配 `True`，`E_SPEC_COUNT=0`，`13/28`（平均长度 `2.86`），`markov_us=22.9–24.4 ms`。
  - `2B-dspark`（`dspark=1`）：精确匹配 `True`，`E_SPEC_COUNT=0`，`12/32`（平均长度 `2.50`），`markov_us=22.2–24.3 ms`。
  - `4B-fallback`（`dspark=0`）：精确匹配 `True`，`E_SPEC_COUNT=0`，`16/20`（平均长度 `4.20`），`tg=3.22 tok/s`。

## `r63dspark` 实测汇总（32/32 通过）

统一内核参数：`p=6, v=8, m4=1, spin_prefill=2000`；4B 使用 `d=8`，2B 使用 `d=9`。

### 1. 4B 模型（20 项）

| 任务 | 方案 | Prefill (tok/s) | Decode (tok/s) | 总耗时 (s) | 接受率（平均长度） |
| --- | --- | ---: | ---: | ---: | --- |
| `zh` | `base` | 11.66 | 2.58 | 11.99 | — |
| `zh` | `native-rs3`（`d2t-64k`，`smtp=1`） | 10.30 | 2.53 | 12.76 | `12/21`（`2.71`） |
| `zh` | `dspark-K3`（`d2t-32k`，`smtp=1`） | 10.34 | 1.87 | 15.37 | `9/30`（`1.90`） |
| `zh` | `dspark-K4`（`d2t-32k`，`smtp=1`） | 10.33 | 1.51 | 17.83 | `9/40`（`1.90`） |
| `zh` | `dspark-K4-conf35`（`d2t-32k`，`smtp=1`） | 10.43 | 1.90 | 15.20 | `9/23`（`1.90`） |
| `zh` | `dspark-K3-smtp0`（`d2t-32k`，`smtp=0`） | 10.37 | 1.87 | 15.36 | `9/30`（`1.90`） |
| `python` | `base` | 12.64 | 2.51 | 13.34 | — |
| `python` | `native-rs3`（`d2t-32k`，`smtp=1`） | 11.16 | 3.77 | 11.40 | `15/15`（`4.00`） |
| `python` | `dspark-K3`（`d2t-32k`，`smtp=1`） | 11.33 | 2.77 | 13.23 | `13/21`（`2.86`） |
| `python` | `dspark-K4`（`d2t-32k`，`smtp=1`） | 11.15 | 2.28 | 14.86 | `13/28`（`2.86`） |
| `python` | `dspark-K4-conf35`（`d2t-32k`，`smtp=1`） | 11.12 | 2.70 | 13.53 | `13/18`（`2.86`） |
| `python` | `dspark-K3-smtp0`（`d2t-32k`，`smtp=0`） | 11.28 | 2.82 | 13.11 | `13/21`（`2.86`） |
| `months` | `base` | 10.29 | 2.53 | 13.85 | — |
| `months` | `native-rs3`（`d2t-32k`，`smtp=1`） | 9.10 | 3.28 | 12.25 | `19/21`（`3.71`） |
| `months` | `dspark-K3`（`d2t-32k`，`smtp=1`） | 9.28 | 2.68 | 13.81 | `15/27`（`2.67`） |
| `months` | `dspark-K4`（`d2t-32k`，`smtp=1`） | 9.00 | 2.18 | 16.03 | `15/36`（`2.67`） |
| `odd` | `base` | 9.88 | 2.49 | 21.21 | — |
| `odd` | `native-rs3`（`d2t-32k`，`smtp=1`） | 8.85 | 3.67 | 16.31 | `32/33`（`3.91`） |
| `odd` | `dspark-K3`（`d2t-32k`，`smtp=1`） | 8.98 | 3.83 | 15.76 | `31/33`（`3.82`） |
| `odd` | `dspark-K4`（`d2t-32k`，`smtp=1`） | 8.77 | 3.12 | 18.37 | `31/44`（`3.82`） |

### 2. 2B 模型（12 项，`d=9`）

| 任务 | 方案 | Prefill (tok/s) | Decode (tok/s) | 总耗时 (s) | 接受率（平均长度） |
| --- | --- | ---: | ---: | ---: | --- |
| `zh` | `base` | 29.08 | 5.44 | 5.35 | — |
| `zh` | `native-rs3`（`d2t-64k`，`smtp=1`） | 26.40 | 4.98 | 5.86 | `12/21`（`2.71`） |
| `zh` | `dspark-K3`（`d2t-32k`，`smtp=1`） | 26.11 | 3.41 | 7.64 | `8/33`（`1.73`） |
| `zh` | `dspark-K4`（`d2t-32k`，`smtp=1`） | 25.82 | 2.90 | 8.63 | `8/44`（`1.73`） |
| `python` | `base` | 32.20 | 5.47 | 5.77 | — |
| `python` | `native-rs3`（`lr3e5-d2t-32k`，`smtp=1`） | 28.25 | 6.04 | 5.72 | `15/18`（`3.50`） |
| `python` | `dspark-K3`（`d2t-32k`，`smtp=1`） | 28.18 | 4.87 | 6.52 | `12/24`（`2.50`） |
| `python` | `dspark-K4`（`d2t-32k`，`smtp=1`） | 28.19 | 4.09 | 7.30 | `12/32`（`2.50`） |
| `months` | `base` | 25.72 | 5.44 | 6.16 | — |
| `months` | `native-rs3`（`d2t-32k`，`smtp=1`） | 22.90 | 6.32 | 5.76 | `18/21`（`3.57`） |
| `months` | `dspark-K3`（`d2t-32k`，`smtp=1`） | 22.67 | 4.28 | 7.59 | `13/33`（`2.18`） |
| `months` | `dspark-K4`（`d2t-32k`，`smtp=1`） | 22.56 | 3.56 | 8.74 | `13/44`（`2.18`） |

## 适用范围

本报告结论仅适用于上述 SpacemiT K1 平台、模型文件、`r63` 二进制与单请求短提示词（`n_parallel=1`）配置。样本数：`r63dspark` 正式批次共 `32` 项，各配置为单样本点测。K1 已完成磁盘清理（可用空间由 `9.1 GB` 增至 `23 GB`），并已将 `r53..r63` 源码收拢为单一 Git 主干 `~/Projects/spacemit-llama-k1-main/source`（提交 `1adefdb`）。待办任务：

1. 将 `markov_w2`（`32768 x 128` F16）扫描并行化到 4 核以压缩单槽 CPU 耗时。
2. 补测 `dspark-warmstart` 在 `d2t-64k` 词表下的中文任务接受率与解码吞吐。
3. 将 `dspark-warmstart` 与 `native-rs3` 的双模式对照扩展至多段真实对话与代码生成样本。
