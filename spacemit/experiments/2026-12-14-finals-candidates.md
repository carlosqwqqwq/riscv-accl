# 决赛预分析、工具链评估与候选补丁准备

日期：2026-12-14，Asia/Singapore。
基线版本：`k1-final-20261128-r1`。
本轮先完成离线静态分析、5 组优化补丁编写、RISC-V 交叉编译与 QEMU 数值及门禁核验。K1 开发板复线后，在板端完成 5 批配对实测：`batch-r2`、`batch-r3-4b`、`batch-r5-confirm`、`batch-r6-long-2b` 与 `batch-r7-long-4b`。原始收据保存在 [reports/raw/k1-finals-20261214-r1](../reports/raw/k1-finals-20261214-r1)。

## 编译器与工具链分析

生产构建继续使用 Bianbu GCC 14.2.0，维持当前构建链路而不切换至 Clang。依据如下：

1. 热点分布约束上限：在[长输入热点结果](../reports/2026-11-07-long-prefill-profile-results.md)中，超过 75% 的用户态 CPU 时间集中于手写内联汇编（`ime1_kernels.cpp` 的 `vmadot`／`vle`／`vnclip`）、预编译厂商闭源库 `libspert.so.0.6.2`（其中 `spert::detail::sync_impl` 占 20.04%～20.05%）以及显式 RVV 内联函数。在[交叉编译与指令标定清单](../reports/2026-10-11-cross-compile-calibration-inventory.md)中，开启 `-mtune=spacemit-x60` 仅使热点动态指令数变化 0.0005%～0.0124%，向量指令与访存字节数为 0 变化。
2. 扩展语法与 ABI 兼容边界：[FindSMTIME.cmake](../../final-release/runtime/source/ggml/src/ggml-cpu/cmake/FindSMTIME.cmake#L5-L12) 仅在厂商下游 musl/OHOS Clang 分支中附加 `_xsmtvdotii`；本机上游 LLVM 在[调度试跑报告](../reports/2026-10-11-server-mca-trial.md)中使用 `smt.vmadot` 助记符并拒绝裸写 `vmadot`。此外，[spacemit_spert_adapter.cpp](../../final-release/runtime/source/ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp#L38) 直接链接 GCC 编译产出的 C++ 符号 `spert::detail::ctx_shared_buffer()`。
3. 工程分工：LLVM 22 的 `spacemit-x60` 调度模型继续用于纯 RVV 内核的静态双发射流水线评估，生产构建与内核优化集中在 `libggml-cpu.so`。

## 评分维度与现行瓶颈分析

对照[根本要求与评分口径](../../Requirements.md)中的四项性能与创新分值，结合 `k1-final-20261128-r1` 的实测瓶颈定位如下优化点：

1. Prefill 性能（权重 20%）：`r1` 修复了 4B 分叉并使 16k 预填充下降 12.5%～21.5%，但[长输入热点结果](../reports/2026-11-07-long-prefill-profile-results.md)显示全图节点间 `spert::detail::sync_impl` 占 20.04%～20.05%，且 [ops.cpp](../../final-release/runtime/source/ggml/src/ggml-cpu/ops.cpp#L3835-L3855) 中的 `ggml_compute_forward_rms_norm_mul_fused` 与 `ggml_compute_forward_l2_norm_f32` 在 `-fno-tree-vectorize` 下以标量循环执行。
2. 跨图运行时开销：单槽服务下，[spacemit_spert_adapter.cpp](../../final-release/runtime/source/ggml/src/ggml-cpu/spacemit/spacemit_spert_adapter.cpp#L88-L102) 在每次 `ggml_graph_compute` 时均向共享内存仲裁器申请并释放 `stream`。
3. Decode 性能（权重 20%）：[spine-k1-local-attention.h](../../final-release/runtime/source/ggml/src/ggml-cpu/spine-k1-local-attention.h#L82-L176) 中的 `B1-r2` 使用 `LMUL=1` 带 `_tu` 依赖的 16 轮点积，并以 FP16 缓冲逐次缩放及回写；此外，2B 模型（`nek2 = 2 < nth = 4`）在 `64 <= nek1 < 512` 区间因 `use_split_kv_path` 门限为 512 而回退到通用路径。
4. 长上下文性能与工程创新（权重 25%）：`r1` 宽 RVV 预填充与 `B1-r2` 解码仅支持 `F16` KV；为支持 16k/32k/64k 更长输入并压低单簇 6.9 GB/s 带宽压力，需要让两条 RVV 注意力高速路径直接读取 `Q8_0` KV 缓存。

## 候选补丁设计与环境变量

所有补丁均以环境变量控制开关（默认关闭，保持 `r1` 基线），并可单独或合并打入 `final-release/runtime/source/`。

| 补丁 | 环境变量 | 修改文件 | 核心改动 |
| --- | --- | --- | --- |
| `P1-rvv-fused-norms-and-sync-elision` | `SPINE_K1_FUSE_V2=1`、`SPINE_K1_SYNC_ELIDE=1` | `ops.h`、`ops.cpp`、`ggml-cpu.c` | RVV 化 `rms_norm` 与 `l2_norm`，新增 `ADD+RMS_NORM+MUL` 三元融合；在全图调度中依据 Bernstein 读写区间不相交条件与零工作区白名单消除冗余 `spacemit_spert_grid_sync()` |
| `P2-spert-persistent-stream` | `SPINE_K1_PERSIST_STREAM=1` | `spacemit_spert_adapter.cpp` | 在互斥锁保护的静态 RAII 句柄中跨图复用匹配 `core_ids` 的 SPERT `stream`，仅在核配置变化或进程退出时释放 |
| `P3-b1r2-rvv-decode-gqa-v2` | `SPINE_K1_FA_GQA_V2=1` | `spine-k1-local-attention.h`、`ops.cpp` | `LMUL=2` 提升 `vl` 消除 `_tu` 假依赖（8 轮完成 256 维点积）；改为 FP32 向量累加器并跨 4 查询头共享 `V` 的 `F16 -> F32` 拓宽；将 2B（`nek2 < nth`）切分 KV 门限降至 `nek1 >= 64` |
| `P4-wide-rvv-q8-kv-attention` | `SPINE_K1_FA_Q8_KV=1` | `ime.cpp`、`rvv_kernels.cpp`、`spine-k1-local-attention.h`、`ops.cpp` | 预填充 `wide_gqa` 新增 RVV `Q8_0 -> F16` 分条解量化与转置；解码 `B1` 新增单次读取 `block_q8_0` 的 4 头共享向量点积与累加 |
| `P5-k1-hetero-native-runtime` | `SPINE_K1_NATIVE_POOL=1`、`SPINE_K1_FAST_BARRIER=1` | `ggml-cpu.c`、`ops.cpp`、`rvv_kernels.cpp`、`spacemit_spert_adapter.h`、`spacemit_spert_adapter.cpp`、`spine-k1-local-attention.h` | 原生 4 个 IME 核加 4 个 RVV 核的异构八线程池；快速栅栏；`nth == 8` 下的 `F16` 与 `Q8_0` 注意力核 |
| `combined-finals-r1` | 上述全部 | 以上 8 个文件 | 合并 P1–P5 供单次构建与板端 ABBA 消融 |

补丁与清单保存在 [finals-candidate-patches](finals-candidate-patches/README.md)，生成与校验工具保存在 [finals-candidates](../../spacemit/bench/finals-candidates/README.md)。

## 本机交叉编译与模拟器核验结果

使用 `riscv64-unknown-linux-gnu-g++` 16.1.0（`-march=rv64gcv_zfh_zvfh_zba_zicbop -mabi=lp64d -O3 -ffp-contract=off`）编译 `combined-finals-r1.patch` 源码树，并配合 POSIX 线程 SPERT 桩在 `qemu-riscv64` 11.1.1（`vlen=256, elen=64, zfh=true, zvfh=true`，4 线程）完成全套检查：

1. 补丁清单与往返应用：`prepare.py` 生成 P1–P5 与 `combined-finals-r1.patch` 共 6 份补丁及 `index.json`；`combined-finals-r1.patch` 在 `final-release/runtime/source/` 副本上通过 `patch -p1` 干净应用与 SHA-256 校验（`5abaf71e3d94317a1ed3f606ed9db9005db2c9aed4023750a017aa472303ac3c`，含 8 个文件）；`ime.cpp` 在 `-DRISCV64_SPACEMIT_IME1` 下通过 `-fsyntax-only` 编译检查。
2. 基线兼容性回归：全部新环境变量关闭时，[test-attention.cpp](../../final-release/runtime/package/tests/test-attention.cpp) 95 组测试通过，输出与片段转储与 `r1` 逐位一致。
3. P1 融合与栅栏消除：在包含 `ADD->RMS_NORM->MUL`、独立 `l2_norm`／`silu` 分支与 RAW 依赖 `ADD` 的混合子图上，SPERT 同步调用次数由 `5` 次降至 `1` 次（仅保留 RAW 依赖栅栏），相对 `use_ref = true` 独立参考最大绝对误差为 `4.76837158e-07`。
4. P2 流复用：连续 16 次 4 核图计算中，`spine_require_stream_with_config` 与 `spine_release_stream` 由 `16 / 16` 降至 `1 / 0`；切换至 2 核图计算时正确触发 `release = 1` 与 `require = 2`，输出最大绝对差为 `0`。
5. P3 2B／4B `F16` 解码 V2：覆盖 28 个形状（`heads = {8, 16}`、`nk = {1, 33, 64, 128, 256, 512, 2048}`、有无掩码），相对独立参考最大绝对误差为 `0.000830128789`；`SPINE_K1_TRACE=1` 确认 2B `nk = 128` 命中 `K1_FA path=B1 heads=8 kv_heads=2 history=128 chunk=0:32` 四线程切分路径。
6. P4 `Q8_0` KV 预填充与解码：预填充 21 个形状（含 `neq1 = {2, 4, 17, 32, 64}`、掩码、`sinks` 与 `softcap = 4.0`）相对同张量 `use_ref = true` 参考最大绝对误差为 `0.00183916092`；解码 20 个形状（`heads = {8, 16}`、`nk = {1, 33, 128, 512, 2048}`）最大绝对误差为 `0.000634120777`。
7. P5 异构八核池：8 线程原生池（IME 使用掩码 `15`，即 4 个 IME 核）下 SPERT 请求数为 `0`，快速栅栏下 SPERT 同步数为 `0`，相对 `use_ref = true` 独立参考最大绝对误差为 `0.00030175969`。
8. 负向故障注入：对 P1、P2、P3、P4 注入数值扰动或异常计数条件，对 P5 注入含非法线程位的 IME 掩码；5 项门禁均按预期返回失败（`all_neg_injections_rejected = true`）。

## 板端配对测试协议

板端为 MUSE-Pi-Pro（SpacemiT K1，内核 `6.6.63 #2.2.9.2`，内存 15 GB）。测试使用 GCC 14.2.0 编译 `combined-finals-r1.patch` 源码树得到的 `build/bin/llama-server`；每个单元核对 `libggml-cpu.so.0.16.0` 的 SHA-256 为 `484f9187ef0d6fb07128337e9be5a7794df27f5697e63507cc3ee689fd343653`。

服务参数固定为 `-ngl 0 -np 1 -fa on -b 64 -ub 32 -tb 4 -c 12288`；`-ctk`／`-ctv` 为 `f16` 或 `q8_0`；每阵生成 `n_predict = 64`；请求使用 `chatml_nothink = true`。基线臂为 4 线程且不开环境变量；组合臂为 8 线程并开启对应环境变量。每批在开始前冻结计划、截止时间与重试次数，重试次数为 0，按 ABBA 顺序在同一块板、同一模型、同一提示上配对。所有速度数字取自各批 `summary.json` 的中位数。

质量门禁：每阵检查答案召回关键字；召回失败记 `quality_failure_recall`，不计入速度中位数。批次门禁 `gate_passed` 表示全部计划单元为 `passed` 且计数之和等于计划总数。采用门槛：预填充或解码至少 3% 净加速，且另一指标退化不超过 1%。

## 板端实测：批次与账目

| 批次 | 阵数 | 通过 | 失败 | 说明 |
| --- | --- | --- | --- | --- |
| `batch-r2` | 44 | 32 | 12 | 12 败全部为 4B 阵，失败原因 `quality_failure_recall`：裸 `/completion` 请求下模型以 `<think>` 起手。该批 4B 速度不进结论 |
| `batch-r3-4b` | 14 | 14 | 0 | 4B p512／p2048；改用 `chatml_nothink` 后 14 阵全过，`gate_passed = true` |
| `batch-r5-confirm` | 36 | 36 | 0 | 2B p2048 与 4B p512，每臂 6 个样本复核 |
| `batch-r6-long-2b` | 16 | 16 | 0 | 2B p8192，每臂 4 个样本 |
| `batch-r7-long-4b` | 8 | 8 | 0 | 4B p8192，每臂 2 个样本；`deadline_s = 6000` |

`summary.json` 的 SHA-256：

| 批次 | SHA-256 |
| --- | --- |
| `batch-r2` | `2f0105bb73c356439330350f8306fe3672f876d52e212f0899b774d671fd0c4b` |
| `batch-r3-4b` | `c9b88df5de999362f8d00bee61de4b5f912f8555c2371a11096e89affc184fd8` |
| `batch-r5-confirm` | `5fbe8612029d19c7bef8b486f315e4a6c75da8ce1407c63117fdd3d3ea5d8ff9` |
| `batch-r6-long-2b` | `d2607bcd3f695024289833abdfa6721a7a459add310d5688be27c8dc50eebef4` |
| `batch-r7-long-4b` | `7989e25e7bb3a9b44bdcc288b05764e19787b238e70242ad13ea2dc7f4df5548` |

## 板端实测：F16 路径

组合臂 `combo_f16_8c`（`SPINE_K1_FUSE_V2=1`、`SPINE_K1_SYNC_ELIDE=1`、`SPINE_K1_FA_GQA_V2=1`、`SPINE_K1_NATIVE_POOL=1`，8 线程）对基线臂 `base_r1_f16`（4 线程、全关）。单位：词元／秒。

| 配置 | 批次 | 样本 | 基线 预填充／解码 | 组合 预填充／解码 | 加速比 预填充／解码 |
| --- | --- | --- | --- | --- | --- |
| 2B p512 | `batch-r2` | 2／2 | 26.261／4.318 | 29.248／4.396 | 1.1137／1.0179 |
| 2B p2048 | `batch-r5-confirm` | 6／6 | 25.784／4.207 | 29.042／4.330 | 1.1263／1.0293 |
| 2B p8192 | `batch-r6-long-2b` | 4／4 | 21.706／3.550 | 25.763／3.849 | 1.1869／1.0842 |
| 4B p512 | `batch-r5-confirm` | 6／6 | 10.431／2.162 | 11.372／2.157 | 1.0901／0.9979 |
| 4B p2048 | `batch-r3-4b` | 2／2 | 10.058／1.979 | 11.333／2.037 | 1.1268／1.0292 |
| 4B p8192 | `batch-r7-long-4b` | 2／2 | 8.418／1.477 | 9.889／1.636 | 1.1748／1.1079 |

4B p8192 的预填充耗时中位数由 `base_r1_f16` 的 973.2 s 降到 `combo_f16_8c` 的 828.4 s；首词元时延同向下降。

## 板端实测：Q8_0 KV 路径

组合臂 `combo_q8_8c`（F16 组合再加 `SPINE_K1_FA_Q8_KV=1`，`-ctk q8_0 -ctv q8_0`）对旧通用 `Q8_0` 路径 `base_r1_q8_generic`（4 线程、全关）。单位：词元／秒。

| 配置 | 批次 | 样本 | 旧通用 预填充／解码 | 组合 预填充／解码 | 加速比 预填充／解码 |
| --- | --- | --- | --- | --- | --- |
| 2B p2048 | `batch-r5-confirm` | 6／6 | 15.848／3.633 | 28.805／4.400 | 1.8176／1.2111 |
| 2B p8192 | `batch-r6-long-2b` | 4／4 | 6.902／2.324 | 25.085／3.795 | 3.6344／1.6334 |
| 4B p2048 | `batch-r3-4b` | 2／2 | 5.833／1.670 | 11.121／2.111 | 1.9064／1.2643 |
| 4B p8192 | `batch-r7-long-4b` | 2／2 | 2.363／0.910 | 9.922／1.761 | 4.1988／1.9352 |

4B p8192 的预填充耗时中位数由旧通用路径的 3466.8 s 降到组合臂的 825.6 s。

## 板端实测：单补丁消融

`batch-r2` 的 2B p512（每臂 2 个样本，`batch-r2/summary.json` 的 `2b_p512` 组，单位：词元／秒）：

| 臂 | 线程 | 环境变量 | 预填充 | 解码 | 加速比 预填充／解码 |
| --- | --- | --- | --- | --- | --- |
| `base_r1` | 4 | 无 | 26.261 | 4.318 | 1.0000／1.0000 |
| `p1_fuse_elide` | 4 | `SPINE_K1_FUSE_V2=1`、`SPINE_K1_SYNC_ELIDE=1` | 26.524 | 4.374 | 1.0100／1.0129 |
| `p2_persist` | 4 | `SPINE_K1_PERSIST_STREAM=1` | 26.212 | 4.385 | 0.9981／1.0155 |
| `p3_gqa_v2` | 4 | `SPINE_K1_FA_GQA_V2=1` | 26.184 | 4.337 | 0.9971／1.0042 |
| `p5_fast_barrier` | 4 | `SPINE_K1_FAST_BARRIER=1` | 26.192 | 4.348 | 0.9973／1.0069 |
| `p5_native_4c` | 4 | `SPINE_K1_NATIVE_POOL=1` | 26.249 | 4.360 | 0.9995／1.0096 |
| `p5_hetero_8c` | 8 | `SPINE_K1_NATIVE_POOL=1` | 28.935 | 4.298 | 1.1018／0.9954 |
| `combo_f16_8c` | 8 | P1、P3、P5 开 | 29.248 | 4.396 | 1.1137／1.0179 |

`batch-r2` 的 2B p2048 `Q8_0` 组（每臂 2 个样本）：`base_r1_f16` 为 25.515／4.141；`base_r1_q8_generic` 为 15.769／3.551；`p4_q8_4c`（`SPINE_K1_FA_Q8_KV=1`、`SPINE_K1_FA_GQA_V2=1`）为 25.403／4.161；`combo_q8_8c` 为 28.408／4.192。

## 板端实测：TCM 解码暂存（batch-r9-tcm）

板端批次 `batch-r9-tcm` 在 2B、4 线程、`F16` KV 上对比 `SPINE_K1_GEMM_ROUTE` 的三档取值。测试期间临时放宽 `/dev/tcm` 权限，测后恢复 600。服务日志确认每档的 `bypass` 状态：`route_1` 只在解码期 `bypass=0`，`route_2` 只在预填充期 `bypass=0`，`route_3` 两端 `bypass=1`；暂存块为每核 131072 字节（128 KiB）真 TCM。

| 配置 | 臂 | 样本 | 预填充 | 解码 | 对 `route_3` 比值 预填充／解码 |
| --- | --- | --- | --- | --- | --- |
| 2B p512 | `route_3` | 2 | 26.239 | 4.326 | 1.0000／1.0000 |
| 2B p512 | `route_1` | 2 | 26.217 | **5.014** | 0.9992／**1.1589** |
| 2B p512 | `route_2` | 2 | 24.889 | 4.371 | 0.9486／1.0104 |
| 2B p2048 | `route_3` | 2 | 25.519 | 4.125 | 1.0000／1.0000 |
| 2B p2048 | `route_1` | 2 | 25.484 | **4.723** | 0.9987／**1.1449** |
| 2B p2048 | `route_2` | 2 | 24.096 | 4.138 | 0.9442／1.0031 |

结论：`route_1` 使解码提高 14.5%～15.9%，预填充变化在 0.3% 以内，达到采用门槛；`route_2` 使预填充下降约 5%，不采用。`batch-r9-tcm` 的 `summary.json` SHA-256 为 `6c51deea5e3f334383ca887f4d1e7fb2aeca00e45ba5747f783bfa2e47a27c71`，12 阵全过，`gate_passed = true`。

### 叠加复核：8 线程组合臂加 route_1（batch-r10-tcm-combo）

板端批次 `batch-r10-tcm-combo` 在 `combo_f16_8c` 配置（8 线程）上对比 `route_3` 与 `route_1`，12 阵全过，`gate_passed = true`，`summary.json` SHA-256 为 `359889d9eabdfd01a805e0971e4c1cf7b61d48f365ae524f711bad02c8f7bdd1`。

| 配置 | `combo_route_3` 预填充／解码 | `combo_route_1` 预填充／解码 | 比值 预填充／解码 |
| --- | --- | --- | --- |
| 2B p512 | 28.905／4.170 | 28.839／3.711 | 0.9977／0.8897 |
| 2B p2048 | 28.599／4.244 | 28.659／3.613 | 1.0021／0.8514 |
| 4B p512 | 11.380／2.110 | 11.314／1.503 | 0.9943／0.7122 |

结论：8 线程组合臂下 `route_1` 使解码下降到 0.71～0.89，预填充不变。`route_1` 只对 4 线程非原生池基线有正收益，不与 `combo_f16_8c` 同开。

### 解码期 DDR 带宽（batch-r8-ddr）

板端批次 `batch-r8-ddr` 含 3 阵（2B p2048，全部通过），用 `/dev/ddr_bw` 以 100 ms 间隔采样 3019 次。逐 master 字节计数需乘 16 才与 `throughput` 积分一致（与驱动 `bw_fixed = 16` 同源）。

| 臂 | 预填充 | 解码 | 解码期吞吐 | 每词元 DDR 流量 |
| --- | --- | --- | --- | --- |
| `base_r1_f16` | 25.508 | 4.130 | 4644 MiB/s | 约 1.094 GiB |
| `combo_f16_8c` | 28.554 | 4.231 | 4910 MiB/s | 约 1.133 GiB |
| `combo_q8_8c` | 28.426 | 4.057 | 4478 MiB/s | 约 1.074 GiB |

读流量占 97% 以上，CPU 是唯一主要 master。p=2048 下 `Q8_0` KV 只降约 1.8% 每词元流量，因为权重流量占绝对多数。

### 4 线程基线的 4B 复核（batch-r11-tcm-4b）

板端批次 `batch-r11-tcm-4b` 在 4B、p512、4 线程、`F16` KV 上对比 `route_3` 与 `route_1`，4 阵全过，`gate_passed = true`，`summary.json` SHA-256 为 `1d96be4c4dc6c15a831905edaa2ba9589a97b2d2fc719eb3b9eb66d230cb84ff`。

| 臂 | 样本 | 预填充 | 解码 | 对 `route_3` 比值 预填充／解码 |
| --- | --- | --- | --- | --- |
| `route_3` | 2 | 10.404 | 2.150 | 1.0000／1.0000 |
| `route_1` | 2 | 10.438 | **2.238** | 1.0033／**1.0409** |

结论：4B 4 线程基线下 `route_1` 解码提高 4.1%，预填充提高 0.3%，达到门槛。4 线程基线的两个模型都受益。

## 板端实测：16k 与 32k 长上下文（batch-r12-long-16k-32k）

板端批次 `batch-r12-long-16k-32k` 在 2B、`F16` KV 上测 p=16384 与 p=32768 两档，每档 `base_r1_f16` 与 `combo_f16_8c` 各 1 个样本。4 阵全过、召回通过、`gate_passed = true`，`summary.json` SHA-256 为 `7e0f343ecbdd416d5f214f4d034a3ca4b064b6b0b7b2db80a4d3836d4a208a0b`。

| 配置 | 臂 | 样本 | 预填充 | 解码 | 预填充耗时 | 加速比 预填充／解码 |
| --- | --- | --- | --- | --- | --- | --- |
| 2B p16384 | `base_r1_f16` | 1 | 18.007 | 2.814 | 909.9 s | 1.0000／1.0000 |
| 2B p16384 | `combo_f16_8c` | 1 | 21.921 | 3.116 | 747.4 s | 1.2174／1.1075 |
| 2B p32768 | `base_r1_f16` | 1 | 13.166 | 2.074 | 2488.8 s | 1.0000／1.0000 |
| 2B p32768 | `combo_f16_8c` | 1 | 17.003 | 2.513 | 1927.2 s | 1.2914／1.2116 |

p32768 上组合臂把预填充耗时从 2488.8 s 降到 1927.2 s（省 561.6 s）；提示从 8192 增至 32768 时基线预填充由 21.706 降到 13.166 tok/s，组合臂由 25.763 降到 17.003 tok/s。

## 归因与采用建议

1. 短输入的预填充增益主要来自 P5 的 4+4 异构八核：2B p512 上 P1、P2、P3 与 P5 的单臂（4 线程）变化在 0.9971～1.0155 之间，`p5_hetero_8c` 单开为 1.1018，组合臂为 1.1137。
2. P4 的收益集中在 `Q8_0` KV：4B p8192 上组合臂对旧通用路径为 4.1988／1.9352，且快于 `F16` 基线。
3. 组合臂在 4B p512 的解码为 0.9979，在 1% 退化容忍度以内，其余各配置的预填充与解码均为正增益。
4. 长上下文增益随长度扩大：p=16384 时组合臂为 1.2174／1.1075，p=32768 时为 1.2914／1.2116。
5. 采用建议：合并 P1–P5 的 `combined-finals-r1` 作为下一版生产默认值，保持 `SPINE_K1_GEMM_ROUTE=3`（默认）。`route_1` 只在 4 线程、关闭原生池的旧配置上对解码有 14.5%～15.9% 的增益；在 8 线程组合臂上解码变为 0.71～0.89，因此不与组合臂同开；4B 4 线程基线的解码增益为 4.1%。2 样本臂观察到的解码退化（`batch-r2` 2B p2048 的 0.9738、`batch-r3-4b` 4B p512 的 0.9796）在 6 样本 `batch-r5-confirm` 中分别为 1.0293 与 0.9979，以 6 样本值为准。

## 板端实测：多轮会话质量（batch-r13-multi-turn）

板端批次 `batch-r13-multi-turn` 在 2B、`F16` KV、`context 4096` 上做 3 轮会话：第 1 轮给出访问码 `739261`，第 2 轮要求写 `sum_cubes(a, b)` Python 函数，第 3 轮追问访问码。两臂各 2 个样本，4 阵全过，`gate_passed = true`，`summary.json` SHA-256 为 `2b98e5d2c3ab29f2008a2d3695e190e042a93312eb6c1119fa2be8dc6cfec117`。

| 臂 | 样本 | 第 2 轮代码检查 | 第 3 轮访问码召回 |
| --- | --- | --- | --- |
| `base_r1_f16` | 2 | 通过 | 通过（4 阵答案均为 `739261`） |
| `combo_f16_8c` | 2 | 通过 | 通过（4 阵答案均为 `739261`） |

## 适用范围

配置：MUSE-Pi-Pro（SpacemiT K1，内核 `6.6.63 #2.2.9.2`，内存 15 GB）、GCC 14.2.0 生产构建的 `combined-finals-r1.patch`、`llama-server -ngl 0 -np 1 -fa on -b 64 -ub 32 -tb 4 -c 12288`、模型 `Qwen3.5-2B-MTP-Q4_0-embQ4_0-dv64k.gguf` 与 `Qwen3.5-4B-MTP-Q4_0-embQ4_0-dv64k.gguf`；辅以 x86_64 宿主机、`riscv64-unknown-linux-gnu-g++` 16.1.0 与 `qemu-riscv64` 11.1.1（`rv64,v=true,vlen=256,elen=64,zfh=true,zvfh=true`）。
样本：`batch-r2` 44 阵（32 过、12 败）、`batch-r3-4b` 14 阵、`batch-r5-confirm` 36 阵、`batch-r6-long-2b` 16 阵、`batch-r7-long-4b` 8 阵、`batch-r9-tcm` 12 阵、`batch-r10-tcm-combo` 12 阵、`batch-r8-ddr` 3 阵、`batch-r11-tcm-4b` 4 阵、`batch-r12-long-16k-32k` 4 阵、`batch-r13-multi-turn` 4 阵；每阵 64 个生成词元，提示长度 512 至 32768；另有 6 份补丁清单校验、95 项 `test-attention` 回归、1 组混合融合子图、16+1 次流复用图调用、28 项 `F16` 解码 V2 用例、21 项 `Q8_0` 预填充用例、20 项 `Q8_0` 解码用例、1 项异构八核池用例与 5 项负向故障注入。

- 待验证：GPU、V2D 与 DMA 卸载路径的收益。阻塞：GPU 为 1 CU 且共享 DDR；`/dev/udma` 在 4 MiB 以上触发内核 oops，且 `USE_DMA_MALLOC` 使 cache 同步被编译掉。解除条件：改用 `/dev/dma_heap/*` 零拷贝缓冲与 V2D 作业库后重测。
