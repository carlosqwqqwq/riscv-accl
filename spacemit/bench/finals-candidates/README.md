# 决赛候选补丁工具

本目录包含 `k1-final-20261128-r1` 后续优化补丁的生成器、本地 SPERT 桩、QEMU 核验脚本与板端批次控制器。

## 入口说明

| 文件 | 用途 |
| --- | --- |
| `prepare.py` | 校验 `final-release/runtime/source/` 源文件散列并生成 5 个独立补丁与 1 个组合补丁 |
| `spert_mock.h` / `spert_mock.cpp` | 宿主机交叉编译与 QEMU 运行用的 SPERT POSIX 线程桩与栅栏计数器 |
| `test_finals_ops.cpp` | 在 4 线程 VLEN=256 QEMU 中对 P1–P5 执行数值对照与门禁计数核验 |
| `verify_local.py` | 一键复制源码、打入补丁、交叉编译、检查 `ime.cpp` 语法并运行 QEMU 核验 |
| `test_prepare.py` | 补丁清单散列、篡改拒绝与无损往返生成的单元测试 |
| `board_controller.py` | 板端批次控制器：读计划、按序派发单元、记录 `progress.json` 与 `summary.json`、执行批次门禁 |
| `board_worker.py` | 板端单元执行器：启动 `llama-server`、发送提示、校验召回、写单元收据 |
| `board_run.sh` | 板端启动脚本与故障注入回归 |
| `test_board_controller.py` | 控制器单元测试：故障隔离、账目守恒与门禁失败路径 |

## 运行方式

```sh
python3 spacemit/bench/finals-candidates/prepare.py
python3 spacemit/bench/finals-candidates/verify_local.py lab/finals-candidates-20261214
python3 -m unittest discover -s spacemit/bench/finals-candidates -p 'test_*.py' -v
```

板端实测收据保存在 [reports/raw/k1-finals-20261214-r1](../../reports/raw/k1-finals-20261214-r1)，数字与结论见 [2026-12-14-finals-candidates.md](../../experiments/2026-12-14-finals-candidates.md)。
