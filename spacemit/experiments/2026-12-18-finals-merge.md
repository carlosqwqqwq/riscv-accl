# 决赛候选合并默认值准备

日期：2026-12-18，Asia/Singapore。
基线版本：`k1-final-20261128-r1`。
补丁产物：[merged-finals-r1.patch](finals-candidate-patches/merged-finals-r1.patch)。
候选设计见[决赛预分析与候选补丁报告](2026-12-14-finals-candidates.md)。

## 合并内容

已实现：`merged-finals-r1.patch` 在 `combined-finals-r1` 基础上固化下一版默认开关。

| 项目 | 默认值 | 说明 |
| --- | ---: | --- |
| 线程数 | 8 | `SPINE_K1_DEFAULT_THREADS`；`-t` 与 `-tb` 默认使用 8 线程 |
| `SPINE_K1_FUSE_V2` | 1 | `ADD+RMS_NORM+MUL` 融合与 RVV 归一化 |
| `SPINE_K1_SYNC_ELIDE` | 1 | 零工作区节点之间的 SPERT 栅栏消除 |
| `SPINE_K1_FA_GQA_V2` | 1 | 解码注意力 GQA V2 |
| `SPINE_K1_NATIVE_POOL` | 1 | 4 个 IME 核与 4 个 RVV 核的原生八线程池（含 `done_remaining` 原子完成计数） |
| `SPINE_K1_NATIVE_TCM` | 1 | 为原生池 Cluster 0 槽位 `0..3` 绑定真实 `/dev/tcm`（无权限/无设备时严格返回 `nullptr`） |
| `SPINE_K1_GEMM_ROUTE` | 1 | 原生池开启时默认路由 1（decode 走 TCM 暂存，prefill 走直读）；`SPINE_K1_NATIVE_POOL=0` 时保持 3 |
| `SPINE_K1_TCM_FAST_BARRIER` | 1 | `ime.cpp` TCM 暂存成对 `acq_rel` 原子屏障 `k1_tcm_pair_wait` |
| `SPINE_K1_TCM_TILE_MULT` | 2 | `ime.cpp` TCM 暂存 `2x` 列块倍增（`tcm_tile_cols = 2 * NB_COLS`） |
| 键值缓存 | F16 | 保持既有默认值 |
| 批大小／微批大小 | 32／32 | 保持既有默认值 |
| 上下文 | 12288 | 保持既有默认值 |

上述开关的环境变量显式设为 `0`（或显式指定 `SPINE_K1_GEMM_ROUTE` / `SPINE_K1_TCM_TILE_MULT`）时可覆盖默认值。
`SPINE_K1_PERSIST_STREAM`、`SPINE_K1_FAST_BARRIER` 与 `SPINE_K1_FA_Q8_KV` 的默认值为关闭，由环境变量单独开启。

## 离线核验

已验证：`verify_local.py --merged-defaults` 通过以下检查。

- 95 组 attention 测试在候选开关关闭时逐位通过。
- P1、P2、P3、P4、P5 与 P6 的数值检查、200 次连续 launch 压测、`/dev/tcm` 空指针防护、成对原子屏障压测、`tcm_tile_cols` 列块覆盖测试及故障注入检查全部通过（`p5_tcm_null_ok: true`、`p6_pair_barrier_ok: true`、`p6_tiling_ok: true`）。
- `spine-k1-defaults.h` 的九项固化宏核对通过。
- 合并默认值图在 8 线程下使用原生池，SPERT 流请求数为 0，IME 掩码为 15。
- 合并默认值把融合子图的 SPERT 同步次数从 1 降到 0，两个独立无状态节点的同步次数也从 1 降到 0。
- 合并默认值四项数值对照的最大绝对差为 2.38418579e-07。

核验命令：

```sh
python3 spacemit/bench/finals-candidates/prepare.py
python3 spacemit/bench/finals-candidates/verify_local.py lab/finals-candidates-20261218-tcm
python3 spacemit/bench/finals-candidates/verify_local.py lab/finals-merge-20261218-tcm --patch spacemit/experiments/finals-candidate-patches/merged-finals-r1.patch --merged-defaults
```

核验记录位于 `lab/finals-candidates-20261218-tcm/verification.json` 与 `lab/finals-merge-20261218-tcm/verification.json`。

## K1 板端构建与实测（`k1-finals-merged-20261218-r1`）

在 `192.168.1.212` 新建目录 `/home/moyamryia/Projects/riscv-accl-bench-2026-09-27/k1-finals-merged-20261218-r1`，以 `gcc-14` / `g++-14` 完整重编 `merged-finals-r1.patch`（含 `libggml-cpu.so.0.16.0`、`libllama-common.so.0.0.0`、`libllama-server-impl.so` 与 `llama-server`，使零参数启动即可生效 `SPINE_K1_DEFAULT_THREADS=8`；`/dev/tcm` 始终保持 `0600 root:root`，可选免 `sudo` udev 示例见 [99-spacemit-tcm.rules.example](../bench/finals-candidates/99-spacemit-tcm.rules.example)）：

- **4 项默认关逐位回归**：`test-route`、`test-attention`、`test-ssm`、`test-gdn` 在显式关闭候选开关时与 `k1-final-20261128-r1` 逐位一致（`matches_r1: true`）。
- **零参数 / 零环境变量 `llama-server` 冒烟（`/dev/tcm` `0600`，不传 `-t`/`-tb`）**：日志确认 `K1_EFFECTIVE_DEFAULTS threads=8 batch_threads=8 batch=32 ubatch=32 context=12288 slots=1 flash=1 gpu=0 key=f16 value=f16 mask=3` 与 `K1_GEMM_ROUTE mode=1 phase=single eligible=1 bypass=0 buffer_size=0`。
- **普通用户无权限（`/dev/tcm` `0600`，零环境变量，`2B p512`，`n_predict=64`）**：`prompt=23.440 tok/s`，`decode=3.481 tok/s`，`recall_ok=true`，无挂死或回归。
- **`sudo -n` ABBA 对照（零环境变量 `merged_default` vs `SPINE_K1_GEMM_ROUTE=3`，`n_predict=64`）**：
  - `2B p512`（ABBA 2+2）：`route_3` `decode=3.451 tok/s`（`prompt=23.325`）→ `merged_default` **`decode=3.905 tok/s`**（`prompt=23.304`，**+13.16%** / `1.132x`，`recall_ok=2/2`），`buffer_size=131072`。
  - `4B p512`（AB 1+1）：`route_3` `decode=1.702 tok/s`（`prompt=9.647`）→ `merged_default` **`decode=1.735 tok/s`**（`prompt=9.609`，**+1.94%** / `1.019x`，`recall_ok=1/1`），`buffer_size=131072`。
- **`sudo -n` 三臂归因对照（`2B` / `4B p512`，拆解 `Q8_0` 与 `Q4_0` TCM 贡献）**：
  - `2B p512`：`base_no_tcm` (`SPINE_K1_NATIVE_TCM=0, ROUTE=3`) `3.437 tok/s` / `route3_q8_tcm` (`ROUTE=3` + TCM) `3.257 tok/s` → `merged_default` **`3.887 tok/s`**（较无 TCM **+13.09%**，较 `route3_q8_tcm` **+19.33%**，`recall_ok=1/1`）。
  - `4B p512`：`base_no_tcm` `1.705 tok/s` / `route3_q8_tcm` `1.696 tok/s` → `merged_default` **`1.735 tok/s`**（较无 TCM **+1.75%**，较 `route3_q8_tcm` **+2.32%**，`recall_ok=1/1`）。
- **环境说明**：本轮实机开启 HDMI 桌面合成，实测空闲 DDR 带宽 `ddrbw_probe` 为 `476–545 MiB/s`（`busy_ratio ~ 0.084–0.103`），高于 2026-12-15 无头环境（`1–4 MiB/s`），因此绝对 tok/s 基线略有下降但同条件 ABBA/三臂对比有效。

归档原始收据：[build-receipt.json](../reports/raw/k1-finals-merged-20261218-r1/build-receipt.json)、[regression-tests.json](../reports/raw/k1-finals-merged-20261218-r1/regression-tests.json)、[board-verify.json](../reports/raw/k1-finals-merged-20261218-r1/board-verify.json)。

## 同日 PowerVR GPU+CPU 协同评估结论（No-Go）

同日在 `192.168.1.212` 对 PowerVR BXE-2-32 MC1（实测锁频 `614.4 MHz`）进行了实测摸底：纯 FP32 FMA 峰值 `13.25 GFLOPS`、FP16 `f16vec4` FMA 峰值 `4.51 GFLOPS`，手写 FP16 Prefill Flash Attention（`ub=32, D=256, GQA=4`）仅 `0.85 GFLOPS`（`n_kv=1024` 耗时 `317.5 ms`），且与 CPU 共享同一条 32-bit LPDDR4X 总线。GPU 算力与带宽回报远不足以覆盖协同切分与归并开销，决定 **No-Go，不合入 `riscv-accl`**。

## 适用范围

配置：x86_64 宿主机，`lab/toolchain/toolchain/riscv` GCC 16.1.0，QEMU 11.1.1（`rv64,v=true,vlen=256,elen=64,zfh=true,zvfh=true`），SPERT POSIX 线程桩；以及 SpacemiT K1 实机 `192.168.1.212`（GCC 14，8 核，完整重编 `libggml-cpu.so.0.16.0` + `libllama-common.so.0.0.0` + `libllama-server-impl.so` + `llama-server`）。
样本：95 组 attention 测试，28 项 P3 解码形状，20 项 P4 解码形状，21 项 P4 预填充形状，5 组 P5/TCM 压测与空指针检查，P6 成对原子屏障 200 次并发压测与列块切分测试，5 项故障注入，1 组合并默认值图；板端 4 项逐位回归、1 组零参数冒烟、1 组普通用户 `0600` 验证、6 组 `sudo -n` ABBA/AB 对照与 6 组 `sudo -n` 三臂归因对照。
