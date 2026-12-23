# K1 TCM 用法核查与解码双缓冲原型测量（r71–r73）

**已验证。** 本批次完成三件事：核查 K1 片上 TCM 的运行时与硬件访问边界，测量当前解码路径的 TCM 双缓冲代价构成，并测试多组原型变体。所有原型改动已还原，源码 `diff` 为 0 行，重建库 SHA-256 回到 `76f4143f0efff483f84f5b53cb462b84c75966595cf4f6983a03b924552e8829`（收据见 [restore-check.txt](../reports/raw/k1-tcm-20261223-r73/restore-check.txt)）。

## 结论与状态

- 已验证（TCM 用法，见 [tcm_probe_info.log](../reports/raw/k1-tcm-20261223-r72/tcm_probe_info.log)、[tcm_runtime_log.log](../reports/raw/k1-tcm-20261223-r72/tcm_runtime_log.log)、[tcm_probe.log](../reports/raw/k1-tcm-20261223-r72/tcm_probe.log)）：
  1. `libspine_tcm.so.3.0.1` 报告 `available=1`、`blk_size=131072`、`blk_num=4`、`is_fake_tcm=0`；内核驱动版本为 `1`。四块 TCM 共 `512 KiB`。
  2. 每个块以 `/dev/tcm` 的 `rw-s` 共享映射进入进程，映射偏移均为 `00000000`；`spine_tcm_block_info` 的 `va/phys_addr/cpu_affinity_mask/owner_tid` 在驱动版本 1 下返回全零。
  3. 四块 TCM 对 Cluster 0 核心 `0..3` 全部可读写，`128 KiB` 拷贝进入耗时为 `17.1–17.6 µs`（16 组成功案例），校验和一致。Cluster 1 核心 `4..7` 访问任意块在 16 组探针中全部触发 `SIGSEGV`（`sig=11`），内核日志见 [tcm_probe_kernel.log](../reports/raw/k1-tcm-20261223-r72/tcm_probe_kernel.log)。
  4. 库字符串包含 `ioctl TCM_INFO_GET`、`mmap tcm block`、`/dev/tcm_sync_mem`、`shm_open /tcm_sync_standalone`、`flock` 与 TCM 原子操作异常提示（见 [libspine_tcm.strings.txt](../reports/raw/k1-tcm-20261223-r72/libspine_tcm.strings.txt)）。
- 已验证（微基准带宽，见 [tcm_bw.log](../reports/raw/k1-tcm-20261223-r72/tcm_bw.log)、[dram_bw.log](../reports/raw/k1-tcm-20261223-r72/dram_bw.log)）：
  - 向量读：TCM `21.8 GB/s`，缓存内 DDR `8.0 GB/s`；向量写：TCM `20.4 GB/s`，DDR `15.1 GB/s`。
  - `128 KiB` 热拷贝：DDR→TCM `7.4 GB/s`，TCM→DDR `10.2 GB/s`。
  - 冷 DDR→TCM 拷贝：1/2/4 核心分别为 `5.0 / 5.2 / 5.6 GB/s`（总吞吐）。
  - 纯 DDR 读：`cpus0_3` 1/2/4 核心 `5.9 / 6.4 / 6.5 GB/s`，`cpus4_7` 4 核心 `6.6 GB/s`，8 核心 `8.3 GB/s`。
- 已验证（当前解码路径，见 [profile-2B.err](../reports/raw/k1-tcm-20261223-r72/profile-2B.err)、[profile-4B.err](../reports/raw/k1-tcm-20261223-r72/profile-4B.err)）：
  - 解码 `m=1` 的 TCM 暂存分支在 `nth=4` 下执行（只覆盖 `cpus0_3`）；实测入口为 `2B: n=3072 k=2048 tile=32 ws=2304 per_nb=18432`、`4B: n=4096 k=2560 tile=32 ws=2880 per_nb=23040`，`a_row_tcm=1`，缓冲 `131072` 字节。
  - 时间构成（16 token 的累计值，四个线程范围）：`2B` 拷贝 `51.4–56.8%`、GEMM `30.6–32.3%`、成对屏障等待 `7.4–11.8%`、其他 `4.2–5.0%`；`4B` 拷贝 `54.7–59.2%`、GEMM `29.7–31.1%`、等待 `6.7–9.7%`、其他 `3.8–4.6%`。
  - 关闭 TCM 暂存（`SPINE_K1_NATIVE_TCM=0`）使 `tg16` 从 `5.25` 降到 `3.96 tok/s`（`2B`，`-24.6%`）和从 `2.47` 降到 `1.71 tok/s`（`4B`，`-30.8%`）。
- 已验证（原型变体，见 [r71 summary.json](../reports/raw/k1-tcm-20261223-r71/summary.json)、[r73 summary.json](../reports/raw/k1-tcm-20261223-r73/summary.json)、[summary2.json](../reports/raw/k1-tcm-20261223-r73/summary2.json)、[summary3.json](../reports/raw/k1-tcm-20261223-r73/summary3.json)）：在 `base`、`TILE_MULT=1/4`、`FAST_BARRIER=0`、`NATIVE_TCM=0`、`GEMM_ROUTE=3`、`TCM_COPY=1`（glibc 拷贝）、`TCM_PAIR=0` 与新增的“下一 tile 预取”中，只有两项目前出现稳定变化：`NATIVE_TCM=0` 明显变慢，`TCM_PF=1/2` 变慢（`2B -10.3%/-10.5%`，`4B -16.0%/-22.0%`）；其余变体与 `base` 的差异在观测波动内（见下表）。
- 判定：当前 `ime.cpp` 的成对屏障 TCM 暂存与默认值（`SPINE_K1_GEMM_ROUTE=1`、`SPINE_K1_TCM_TILE_MULT=2`、`SPINE_K1_TCM_FAST_BARRIER=1`）在本批测试中没有发现稳定更优的替代。关闭 TCM 使 `tg16` 降 `24.6–30.8%`；新增预取使 `tg16` 降 `10.3–22.0%`；`TILE_MULT=1/4`、`FAST_BARRIER=0`、`GEMM_ROUTE=3`、glibc 拷贝与关闭成对屏障的变化在观测波动内（关闭成对屏障为 `2B -0.6%`、`4B -2.8%`，其中 `2B` 差值小于标准差）。拷贝阶段处于 DDR 带宽区间：冷 DDR→TCM 四核流式拷贝为 `5.6 GB/s`，实测纯读吞吐为 Cluster 0 四核 `6.5 GB/s` 与八核 `8.3 GB/s`，而 TCM 向量读为 `21.8 GB/s`。代码与默认值不变。

## 原型变体对比（`llama-bench -p 0 -n 16 -t 8`，`tg16 tok/s`）

| 变体 | 环境变量 | 2B | 4B |
| --- | --- | ---: | ---: |
| `base`（r71） | 无 | `5.25 ± 0.06` | `2.47 ± 0.04` |
| `notcm` | `SPINE_K1_NATIVE_TCM=0` | `3.96 ± 0.04` | `1.71 ± 0.03` |
| `fbar0` | `SPINE_K1_TCM_FAST_BARRIER=0` | `5.28 ± 0.02` | `2.50 ± 0.01` |
| `tm1` | `SPINE_K1_TCM_TILE_MULT=1` | `5.26 ± 0.03`（复测 `5.27 ± 0.02`） | `2.48 ± 0.05`（复测 `2.44 ± 0.08`） |
| `tm4` | `SPINE_K1_TCM_TILE_MULT=4` | `4.10 ± 1.52`（复测 `5.31 ± 0.03`） | `2.50 ± 0.00`（复测 `2.44 ± 0.09`） |
| `route3` | `SPINE_K1_GEMM_ROUTE=3` | `5.32 ± 0.01`（确认 `5.31`、`5.31`） | `2.52 ± 0.00`（确认 `2.43`、`2.52`） |
| `glibc` | `SPINE_K1_TCM_COPY=1` | `5.28 ± 0.01` | `2.44 ± 0.09` |
| `pair0` | `SPINE_K1_TCM_PAIR=0` | `5.23 ± 0.02` | `2.43 ± 0.04` |
| `pf1` | `SPINE_K1_TCM_PF=1` | `4.72 ± 0.02` | `2.10 ± 0.07` |
| `pf2` | `SPINE_K1_TCM_PF=2` | `4.71 ± 0.01` | `1.95 ± 0.07` |
| `pf1_pair0` | `SPINE_K1_TCM_PF=1` 与 `SPINE_K1_TCM_PAIR=0` | `4.89 ± 0.02` | `2.17 ± 0.06` |

说明：`base` 确认组（[confirm.log](../reports/raw/k1-tcm-20261223-r73/confirm.log)）为两轮交替测量：`2B base` `5.29 / 5.29`、`route3` `5.31 / 5.31`；`4B base` `2.49 / 2.41`、`route3` `2.43 / 2.52`。单次 `llama-bench` 偶发低值（如 `tm4` 第一轮 `4.10 ± 1.52` 与 `base` 第一轮 `4.72 ± 0.95`），复测值见 [summary2.json](../reports/raw/k1-tcm-20261223-r73/summary2.json)。

## 方法

- TCM 探针：[tcm_probe.c](../reports/raw/k1-tcm-20261223-r72/tcm_probe.c) 直接链接 `libspine_tcm.so.3`；父进程获取 4 个块，`fork` 子进程分别绑定核心 `0..7` 对每块执行 `200 × 128 KiB` 拷入、校验与 `200 × 128 KiB` 拷出。
- 微基准：[tcm_bw.c](../reports/raw/k1-tcm-20261223-r72/tcm_bw.c) 使用 RVV 内建函数测 TCM/DDR 读写与热拷贝，冷 DDR→TCM 多核流式拷贝使用 `memcpy`；[dram_bw.c](../reports/raw/k1-tcm-20261223-r72/dram_bw.c) 使用 RVV 内建函数测 1/2/4/8 核心纯 DDR 读。
- 路径剖面：在 `ime.cpp` 暂存分支临时加入 `clock_gettime(CLOCK_MONOTONIC)` 计时并重建剖面库，记录拷贝、GEMM、成对等待与总时间；剖面输出见 [profile-2B.err](../reports/raw/k1-tcm-20261223-r72/profile-2B.err) 与 [profile-4B.err](../reports/raw/k1-tcm-20261223-r72/profile-4B.err)，计时改动已还原。剖面计数器是该函数模板实例内的 `thread_local` 变量，按实例累计，覆盖该实例的全部形状。
- 原型构建：仅修改 `ime.cpp`，加入 `SPINE_K1_TCM_PF`、`SPINE_K1_TCM_PAIR`、`SPINE_K1_TCM_COPY` 开关（差异见 [ime-prototype.diff](../reports/raw/k1-tcm-20261223-r73/ime-prototype.diff)）；测试后还原源码并重建，收据见 [restore-check.txt](../reports/raw/k1-tcm-20261223-r73/restore-check.txt)（`source_head=083dc13`、`source_diff_lines=0`）。
- 基线库：`k1-defaults-20261223-r68b/main/build/bin`（`libggml-cpu.so.0.16.0` SHA-256 `76f4143f…`）；原型库在 [r73](../reports/raw/k1-tcm-20261223-r73) 的 `proto-bin` 中替换 `libggml-cpu`，其余库保持基线。

## 适用范围

- 配置：SpacemiT K1 MUSE-Pi-Pro（8 核，16 GB RAM，32-bit LPDDR4X-2666）；`/dev/tcm` 权限 `0600 root`，探针与基准用 `sudo -n` 运行；CPU 频率约 `1.6 GHz`（`scaling_cur_freq=1600000`）。
- 样本数：`llama-bench` 原始记录共 40 项（`-n 16 -r 2` 或 `-r 3`）：r71 12 项（2 模型 × 6 变体），r73 第一批 10 项（2 模型 × 5 变体）、第二批 8 项（2 模型 × 4 变体）、确认组 8 项（2 模型 × 2 变体 × 2 轮）与 2 项 `base` 复测（[raw2](../reports/raw/k1-tcm-20261223-r73/raw2) 的 `2B-base-clean.log` 与 `4B-base-clean.log`）；微基准各 1 次运行，TCM 探针 1 次（4 块 × 8 核，16 成功与 16 失败），剖面 2 次（2B、4B 各 16 token）。
- 任务：在同核内交错拷贝与 GEMM 指令以隐藏拷贝时间。阻塞：无。解除条件：在 K1 配对批次中实现并验证，且 `tg16` 提升超过 `2%`、`test-prefill` 数值门禁通过。
- 16K/32K 长上下文等其余开放项见 [路线图](2026-12-22-k1-roadmap.md)。
