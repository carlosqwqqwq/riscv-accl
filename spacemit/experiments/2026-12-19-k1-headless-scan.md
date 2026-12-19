# K1 双簇解码试验

日期：2026-12-19，MUSE-Pi-Pro，`192.168.1.212`。

**已验证。** 对第 0 层的前馈网络（FFN）做单行矩阵乘时，两个计算簇各算一半输出列，24 对样本的耗时均下降。
建议先把分列用于单词元解码的上投影和下投影。
预填充沿用原路径。

## 对半分列复核

[试验程序](../bench/k1-split/split.cpp)让 CPU 0–3 使用原矩阵扩展指令（IME）和紧耦合存储器（TCM）。
CPU 4–7 使用 RISC-V 向量扩展指令（RVV）。
每个簇读取自己的权重。
两个簇写入同一输出行的不同区间。
每个簇独立计算完整点积。
计算结束后，全部线程同步一次。

每个数值是 6 次独立进程的单次调用平均耗时的中位数。
每次进程先预热 1 次，再计时 96 次。
两组都启动 8 个线程。
基线只让前 4 核计算矩阵乘。
耗时降幅等于 1 减去分列耗时与基线耗时之比。

| 模型 | 投影 | 输入维度 × 输出列数 | RVV 列数 | 基线，ms | 分列，ms | 耗时降幅 | 变快的配对 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | 上投影 | 2048 × 6144 | 3072 | 1.11410 | 0.92006 | 17.42% | 6/6 |
| 2B | 下投影 | 6144 × 2048 | 1024 | 1.12141 | 0.95544 | 14.80% | 6/6 |
| 4B | 上投影 | 2560 × 9216 | 4608 | 2.06365 | 1.68776 | 18.21% | 6/6 |
| 4B | 下投影 | 9216 × 2560 | 1280 | 2.39503 | 1.78304 | 25.55% | 6/6 |

[复核计划](../reports/raw/k1-headless-scan-20261219-r1/repeat/confirm/plan.json)按基线、分列、分列、基线的顺序重复 3 次。
[逐项记录](../reports/raw/k1-headless-scan-20261219-r1/repeat/confirm/runs/attempts/)保留各次结果和日志。
程序从模型文件（GGUF）读取 `blk.0.ffn_up.weight` 和 `blk.0.ffn_down.weight`。
输入使用种子 42 生成的合成向量。
各块峰值对应量化整数 127。
标量参考直接读取原始 4 位权重和输入向量。
本次复核的 23003136 个计时输出值全部与参考值相等。

## 选择依据

[计算图](../../lab/finals-merge-20261218-tcm/source/ggml/src/ggml-cpu/ggml-cpu.c#L3292)在矩阵乘节点只调度前 4 个核。
[性能采样](../../lab/k1-headless-scan-20261219-r1/symbols/profile/symbols.txt)按进程和核编号归类。
每个阶段首尾各去掉 1 s，以减小日志时间对齐误差。
下表给出 CPU 4–7 在同步函数 `spacemit_spert_grid_sync` 中的用户态样本占比。
内存带宽取[计数器记录](../reports/raw/k1-headless-scan-20261219-r1/trace/profile/ddr.csv)的算术平均值。

| 模型 | 阶段 | 同步样本／该簇样本 | 占比 | 内存带宽，MiB/s | 带宽样本数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2B | 预填充 | 4587/5467 | 83.90% | 2629 | 69 |
| 2B | 解码 | 4104/4473 | 91.75% | 5579 | 74 |
| 4B | 预填充 | 13860/16383 | 84.60% | 2640 | 206 |
| 4B | 解码 | 11938/13098 | 91.14% | 5633 | 191 |

**已验证。** 停止桌面服务后，显示控制器仍在输出。
关闭显示输出后，空闲内存流量中位数从 483 MiB/s 降到 7 MiB/s。
两组各采 6 次，间隔 200 ms。
去掉计数器首读后，前组为 482、483、487、481、484 MiB/s。
后组为 5、12、4、7、14 MiB/s。
开机目标仍为 `graphical.target`。

**已核对。** [K1 数据手册](https://github.com/spacemit-com/docs-chip/blob/main/en/key_stone/k1/k1_docs/k1_ds.md)把矩阵扩展和 512 KiB TCM 列在第 0 簇。
[板端设备清单](../reports/raw/k1-headless-scan-20261219-r1/board/inventory.txt)显示实时核运行 `esos.elf`，承担电源和外设服务。
[图形驱动](../reports/raw/k1-headless-scan-20261219-r1/trace/profile/vulkan.log)支持整数点积，但将有符号 8 位和打包 4×8 位点积的加速标志列为 `false`。
图像处理、二维缩放、视频和图像编解码单元可用于相应的媒体任务。
本次文本推理保留原有媒体配置。
直接内存访问（DMA）驱动的历史异常见[板端记录](../../lab/k1-hw-probe-20261214/RESULTS.md)。

## 原版程序的对照记录

下表中所有推理均使用 `merged-finals-r1` 原程序。
[列块试验](../reports/raw/k1-headless-scan-20261219-r1/board/tiles/summary.json)每档 2 次，输入 128 个词元，输出 24 个词元。
倍率由 `SPINE_K1_TCM_TILE_MULT` 指定。
[带采样的推理](../reports/raw/k1-headless-scan-20261219-r1/trace/profile/measure/summary.json)每款模型 1 次，输入 256 个词元，输出 48 个词元。
首词元时延由客户端测量。
预填充耗时由服务端测量。

| 模型 | 条件 | 首词元，ms | 预填充，ms | 预填充，词元/s | 解码，词元/s | 召回通过 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 1 倍 | 4613.393 | 4609.793 | 27.768 | 5.291 | 2/2 |
| 2B | 2 倍 | 4633.865 | 4629.933 | 27.647 | 5.170 | 2/2 |
| 2B | 4 倍 | 4592.508 | 4588.909 | 27.893 | 5.349 | 2/2 |
| 4B | 1 倍 | 11863.771 | 11859.605 | 10.794 | 2.347 | 2/2 |
| 4B | 2 倍 | 11819.636 | 11815.773 | 10.833 | 2.342 | 2/2 |
| 4B | 4 倍 | 11754.518 | 11750.685 | 10.893 | 2.308 | 2/2 |
| 2B | 采样 | 8963.490 | 8959.713 | 28.572 | 5.024 | 1/1 |
| 4B | 采样 | 22796.096 | 22791.707 | 11.232 | 2.262 | 1/1 |

## 复现

板端目录为 `~/Projects/riscv-accl-bench-2026-09-27/k1-headless-scan-20261219-r1`。
[构建记录](../reports/raw/k1-finals-merged-20261218-r1/build-receipt.json)给出程序与库的身份。
[复核命令](../reports/raw/k1-headless-scan-20261219-r1/repeat/confirm/plan.json)给出每次运行的模型、形状、列数参数和超时时间。
形状编号 0、1、2、3 依次对应 2B 上投影、4B 上投影、2B 下投影、4B 下投影。
第二个参数为 RVV 的八分份数。
程序把列数向下对齐到 256 的整数倍。
参数 0 表示基线，4 表示两簇平分。
在板端试验目录执行下列命令可复现一组 2B 上投影。
执行前确认没有其他进程占用 TCM。

```sh
cd ~/Projects/riscv-accl-bench-2026-09-27/k1-headless-scan-20261219-r1
model="$HOME/Projects/spacemit-llama/models/Qwen3.5-2B-MTP-Q4_0-embQ4_0-dv64k.gguf"
flock -n ../document-quality-suite.lock sudo -n env -i SPINE_K1_GEMM_ROUTE=1 ./split-live/split 0 4 "$model"
```

## 适用范围

- 配置：板端为 SpacemiT K1，内核 `6.6.63 #2.2.9.2`，内存 `16282584 kB`，性能模式，处理器频率 1.6 GHz。编译器为 GCC 14.2.0。试验程序使用 `-O3 -march=rv64gcv_zfh_zvfh_zba -mabi=lp64d`。原库见[合并记录](2026-12-18-finals-merge.md)。
- [模型清单](../reports/raw/k1-headless-scan-20261219-r1/board/before.txt)给出 2B 和 4B 的文件名和字节数。两者均为 Q4_0 权重、Q4_0 嵌入和 dv64k 草稿头。服务参数为 `-ngl 0 -np 1 -fa on -b 64 -ub 32 -t 8 -tb 8 -c 12288 -ctk f16 -ctv f16`。每项使用新服务。请求禁用提示缓存复用。温度为 0。种子为 42。请求忽略结束标记。质量检查核对访问码 `739261`。部分输出有多余文本。
- 样本：计划包含 12 次列块对照、2 次性能采样、[32 次合成权重试验](../reports/raw/k1-headless-scan-20261219-r1/first/split-r4/runs/summary.json)、[40 次真实权重初筛](../reports/raw/k1-headless-scan-20261219-r1/live/split-live/runs/summary.json)和[48 次分列复核](../reports/raw/k1-headless-scan-20261219-r1/repeat/confirm/runs/summary.json)。合计 134 次，通过 134，失败 0，不完整 0，阻断 0，未执行 0。重试和不完整配对均为 0。各批独立统计。
- 预检另计。[首版预检](../reports/raw/k1-headless-scan-20261219-r1/first/split-r2/preflight.log)的正常样本未通过。[诊断日志](../reports/raw/k1-headless-scan-20261219-r1/first/split-diag/diagnostic.log)显示厂商接口返回空地址。试验程序改为核对可写的设备映射和各块地址范围。[真实权重预检](../reports/raw/k1-headless-scan-20261219-r1/live/split-live/preflight.log)中 8 项注入均失败，后续正常样本通过。
- 已实现独立算子。计时包含量化、计算和同步。权重加载、重排和参考计算在计时区间外。每次进程重复读取一组权重。若保留原布局，并为所有主干层的上投影、门投影和下投影各复制一半权重，[权重清单](../reports/raw/k1-headless-scan-20261219-r1/layout/ffn-layout.txt)对应的额外数据量为 2B 243 MiB、4B 607.5 MiB。
- 整模接入与配对复测见[整模双簇分列推理试验](2026-12-19-k1-dual-cluster-split.md)。
