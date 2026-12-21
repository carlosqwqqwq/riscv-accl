# K1 双簇分列推理与纹理点积工具

本目录包含双簇分列推理补丁的计划生成脚本、隔离执行器、原始记录审计脚本、故障注入单测、独立算子复核程序与 PowerVR 纹理点积试验程序。

## 入口说明

| 文件 | 用途 |
| --- | --- |
| `plan.py` | 生成 ABBA 配对计划 `plan.json` 与 `build-receipt.json` |
| `worker.py` | 在独立控制组中启动 `llama-server`，保存每次请求的原始记录 |
| `audit.py` | 核对控制组峰值、打包日志、流状态、逐词元列表与计时口径 |
| `test_audit.py` | 审计脚本的故障注入测试，读取 `spacemit/reports/raw/k1-split-20261219-r2/main` |
| `compile.sh` | 板端编译分列补丁 `ime.cpp` 与 `ggml-cpu.c` 的命令记录 |
| [`test-head.cpp`](test-head.cpp) | 用标量点积核对单行和多行输出投影，检查额外权重空间 |
| [`traffic.py`](traffic.py) | 按首词元到达时间统计各阶段的读写总量和稳态窗口内的读写速率 |
| [`attention/stripes.cpp`](attention/stripes.cpp) | 用双精度参考核对分组查询注意力的条带复用内核 |
| `split.cpp` | 独立算子复核程序：读取 GGUF 权重并计时双簇分列矩阵乘 |
| `gpu/dot.cpp` | PowerVR Vulkan 纹理采样点积试验宿主程序 |
| `gpu/dot.comp` | 纹理采样计算着色器 |
| `gpu/run.sh` | 板端纹理点积试验启动脚本 |
| [`attention/run.sh`](attention/run.sh) | 在板端测量长历史预填充和单词元解码的注意力算子 |
| [`attention/probe_result.py`](attention/probe_result.py) | 核对计划、输出值数量、误差、计时和内核执行路径 |
| [`attention/history.cpp`](attention/history.cpp) | 核对历史分块宽分组查询注意力内核与双精度参考 |
| [`attention/history_result.py`](attention/history_result.py) | 核对历史分块用例的计划、输出值、误差和分块日志 |
| [`attention/check_history.py`](attention/check_history.py) | 重新核对一个历史分块数值批次的原始记录 |
| [`attention/run-history.sh`](attention/run-history.sh) | 在板端运行历史分块算子数值核对批次 |

## 运行方式

```sh
python3 -B spacemit/bench/k1-split/audit.py spacemit/reports/raw/k1-split-20261219-r2/main/run
python3 -B -m unittest spacemit/bench/k1-split/test_audit.py
python3 -B -m unittest discover -s spacemit/bench/k1-split -p test_attention.py
python3 -B -m unittest discover -s spacemit/bench/k1-split -p test_history.py
python3 -B spacemit/bench/k1-split/traffic.py spacemit/reports/raw/k1-traffic-20261221-r26
```

### K1 实验默认值

[板端复测报告](../../experiments/2026-12-21-k1-board.md)给出从 r7 或 r21 应用补丁的顺序。
在 r22 上应用[四行补丁和默认值补丁](../../experiments/2026-12-21-k1-reads.md)。预填充默认使用四行权重复用，保留双行回退和循环状态寄存器复用。
设置 `SPINE_K1_SPLIT_FOUR=0` 可恢复双行路径。输出层分列默认关闭。
本机运行 `bash spacemit/bench/k1-split/test-prefill.sh "$merged" --four` 可核对四行内核的数值和执行路径。
[本机算子报告](../../experiments/2026-12-21-k1-attention-stripes.md)给出关闭组合的命令和模拟器测试方法。

### 注意力算子

板端脚本使用已有的 `k1-prefill-20261219-r7/main` 构建和板端编译工具。
同级目录 `k1-final-20261128-r1/source/ggml` 提供头文件。
同级目录中的 `k1-finals-20261214-r1/preflight_worker.py` 执行故障注入。
将 `attention/` 的内容复制到与 `k1-prefill-20261219-r7` 同级的新目录。
在该目录的 `tmux` 终端中运行 `bash run.sh prefill`。
测量解码时，将同一组文件复制到另一个新目录。
在新目录的 `tmux` 终端中运行 `bash run.sh decode`。

脚本将测试计划写入 `plan.json`，并将各项记录写入 `measure/attempts/`。
结果和计时口径见[板端测试报告](../../experiments/2026-12-20-k1-probe.md)。

### 历史分块注意力

`run-history.sh` 需要一个构建目录参数。
例如在默认开启的 `k1-history-20261221-r21` 构建上，运行 `bash run-history.sh k1-history-20261221-r21/main`。
脚本核对标准输出、数值误差与分块日志，并把 66 项记录写入 `measure/attempts/`。
历史分块的补丁、默认值和结果见[历史分块测试报告](../../experiments/2026-12-20-k1-history-split.md)。

板端实测收据保存在 [reports/raw/k1-split-20261219-r2](../../reports/raw/k1-split-20261219-r2) 与 [reports/raw/k1-headless-scan-20261219-r1](../../reports/raw/k1-headless-scan-20261219-r1)，数字与结论见 [2026-12-19-dual-cluster-split.md](../../experiments/2026-12-19-k1-dual-cluster-split.md) 与 [2026-12-19-k1-headless-scan.md](../../experiments/2026-12-19-k1-headless-scan.md)。
