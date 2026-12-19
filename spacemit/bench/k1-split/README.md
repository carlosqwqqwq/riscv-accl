# K1 双簇分列推理与纹理点积工具

本目录包含双簇分列推理补丁的计划生成脚本、隔离执行器、原始记录审计脚本、故障注入单测、独立算子复核程序与 PowerVR 纹理点积试验程序。

## 入口说明

| 文件 | 用途 |
| --- | --- |
| `plan.py` | 生成 ABBA 配对计划 `plan.json` 与 `build-receipt.json` |
| `worker.py` | 在独立控制组中启动 `llama-server`，保存每次请求的原始记录 |
| `audit.py` | 核对控制组峰值、打包日志、流状态、逐词元列表与计时口径 |
| `test_audit.py` | 审计脚本的故障注入测试，读取 `spacemit/reports/raw/k1-split-20261219-r1/main` |
| `compile.sh` | 板端编译分列补丁 `ime.cpp` 与 `ggml-cpu.c` 的命令记录 |
| `split.cpp` | 独立算子复核程序：读取 GGUF 权重并计时双簇分列矩阵乘 |
| `gpu/dot.cpp` | PowerVR Vulkan 纹理采样点积试验宿主程序 |
| `gpu/dot.comp` | 纹理采样计算着色器 |
| `gpu/run.sh` | 板端纹理点积试验启动脚本 |

## 运行方式

```sh
python3 -B spacemit/bench/k1-split/audit.py spacemit/reports/raw/k1-split-20261219-r1/main/run
python3 -B -m unittest spacemit/bench/k1-split/test_audit.py
```

板端实测收据保存在 [reports/raw/k1-split-20261219-r1](../../reports/raw/k1-split-20261219-r1) 与 [reports/raw/k1-headless-scan-20261219-r1](../../reports/raw/k1-headless-scan-20261219-r1)，数字与结论见 [2026-12-19-dual-cluster-split.md](../../experiments/2026-12-19-k1-dual-cluster-split.md) 与 [2026-12-19-k1-headless-scan.md](../../experiments/2026-12-19-k1-headless-scan.md)。
