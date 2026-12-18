# 决赛候选补丁工具

本目录包含 `k1-final-20261128-r1` 后续优化补丁的生成器、本地 SPERT 桩、QEMU 核验脚本与板端批次控制器。

## 入口说明

| 文件 | 用途 |
| --- | --- |
| `prepare.py` | 校验 `final-release/runtime/source/` 源文件散列并生成 6 个独立补丁（P1–P6）、1 个组合补丁（`combined-finals-r1`）与 1 个合并默认值补丁（`merged-finals-r1`） |
| `spert_mock.h` / `spert_mock.cpp` | 宿主机交叉编译与 QEMU 运行用的 SPERT POSIX 线程桩与栅栏计数器 |
| `test_finals_ops.cpp` | 在 VLEN=256 QEMU 中对 P1–P6（含 200 次 `done_remaining` 复用、`/dev/tcm` 空指针防护、成对原子屏障压测与列块切分覆盖）执行数值对照与门禁计数核验 |
| `verify_local.py` | 一键复制源码、打入补丁、交叉编译、检查 `ime.cpp` 语法并运行 QEMU 核验 |
| `test_prepare.py` | 补丁清单散列、篡改拒绝与无损往返生成的单元测试 |
| `board_controller.py` | 板端批次控制器：读计划、按序派发单元、记录 `progress.json` 与 `summary.json`、执行批次门禁 |
| `board_worker.py` | 板端单元执行器：启动 `llama-server`、发送提示、校验召回、写单元收据 |
| `board_run.sh` | 板端构建与评测脚本（支持 `K1_PATCH_FILE=...` 切换 `combined`/`merged`，若 `spine-k1-defaults.h` 有改动则同步重编 `llama-server`、执行逐位回归、故障注入与 ABBA 评测） |
| `99-spacemit-tcm.rules.example` | 可选板端 udev 规则示例（将 `/dev/tcm` 设为 `0660 root:tcm`，免 `sudo` 使用 TCM） |
| `test_board_controller.py` | 控制器单元测试：故障隔离、账目守恒与门禁失败路径 |

## 运行方式

```sh
python3 spacemit/bench/finals-candidates/prepare.py
python3 spacemit/bench/finals-candidates/verify_local.py lab/finals-candidates-20261214
python3 spacemit/bench/finals-candidates/verify_local.py lab/finals-merge-20261218-tcm --patch spacemit/experiments/finals-candidate-patches/merged-finals-r1.patch --merged-defaults
python3 -m unittest discover -s spacemit/bench/finals-candidates -p 'test_*.py' -v
```

板端实测收据保存在 [reports/raw/k1-finals-20261214-r1](../../reports/raw/k1-finals-20261214-r1) 与 [reports/raw/k1-finals-merged-20261218-r1](../../reports/raw/k1-finals-merged-20261218-r1)，数字与结论见 [2026-12-14-finals-candidates.md](../../experiments/2026-12-14-finals-candidates.md) 与 [2026-12-18-finals-merge.md](../../experiments/2026-12-18-finals-merge.md)。
