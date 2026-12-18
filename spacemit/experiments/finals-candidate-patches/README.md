# 决赛候选补丁清单

本目录保存基于 `k1-final-20261128-r1` 源码树生成的 6 个独立候选补丁与 2 个组合补丁。
默认未设置环境变量时，全部新路径处于关闭状态，保持 `r1` 基线行为。
补丁身份、源文件散列与修改清单由 [index.json](index.json) 记录。

## 补丁列表

| 补丁 | SHA-256 | 运行开关 | 目标路径 |
| --- | --- | --- | --- |
| [P1-rvv-fused-norms-and-sync-elision.patch](P1-rvv-fused-norms-and-sync-elision.patch) | `773dce04052286d8e8069f89b0dd823407eebaae711cc7310022213240be2958` | `SPINE_K1_FUSE_V2=1`、`SPINE_K1_SYNC_ELIDE=1` | 预填充与解码：`ADD+RMS_NORM+MUL` 融合、RVV 归一化、零工作区节点栅栏消除 |
| [P2-spert-persistent-stream.patch](P2-spert-persistent-stream.patch) | `f43a71aede969084f61aeb9ca1a85fcf738f284174d87845e94dc0abb823de96` | `SPINE_K1_PERSIST_STREAM=1` | 运行时调度：跨图复用 SPERT 流句柄，省去每次借还仲裁 |
| [P3-b1r2-rvv-decode-gqa-v2.patch](P3-b1r2-rvv-decode-gqa-v2.patch) | `d7897a1cfbd6643cbae920fc09e31eecae07f3c1941e854ab9fe0c37566aef12` | `SPINE_K1_FA_GQA_V2=1` | 解码注意力：`LMUL=2` 向量点积、FP32 向量累加、2B `nek1 >= 64` 4 线程切分 |
| [P4-wide-rvv-q8-kv-attention.patch](P4-wide-rvv-q8-kv-attention.patch) | `d79929a534759e43d2f1b4aa6f248bc51a0f071d6b65277c139e2bd38d043af8` | `SPINE_K1_FA_Q8_KV=1` | 长上下文与带宽：宽 RVV 预填充与 B1 解码直读 `Q8_0` KV 缓存 |
| [P5-k1-hetero-native-runtime.patch](P5-k1-hetero-native-runtime.patch) | `f93cc63c1cae4cbd43f6e04f637f48d40fbafe40884999dd9ef671edba2ce529` | `SPINE_K1_NATIVE_POOL=1`、`SPINE_K1_NATIVE_TCM=1`、`SPINE_K1_FAST_BARRIER=1` | 运行时调度：原生 pthread 池与 4+4 异构八核分派（`done_remaining` 原子完成计数修复复用竞态），Cluster 0 真实 `/dev/tcm` 绑定（无设备时严格返回 `nullptr`） |
| [P6-k1-tcm-gemm-staging.patch](P6-k1-tcm-gemm-staging.patch) | `079e2e23cdf6b070b98e6998af4d89399eb95dd84f17b366979990b8817141b8` | `SPINE_K1_TCM_TILE_MULT=2`、`SPINE_K1_TCM_FAST_BARRIER=1` | IME/TCM GEMM：2x 列块倍增暂存与成对 `acq_rel` 原子屏障 `k1_tcm_pair_wait` |
| [combined-finals-r1.patch](combined-finals-r1.patch) | `ff319c523f84cb44be51bb625e8f9e3a4fc1ecd4cc0c57e2cfcddd254711ea7a` | 上述全部开关组合 | 单次构建全部候选开关，便于板端 ABBA 对照 |
| [merged-finals-r1.patch](merged-finals-r1.patch) | `0ea67a541d0714a8b265ceda6adf6f25eb5f3f2f0d4ed0204c7ac4d1c99d780a` | 默认开启 `FUSE_V2`、`SYNC_ELIDE`、`FA_GQA_V2`、`NATIVE_POOL`、`NATIVE_TCM`、`GEMM_ROUTE=1`、`TCM_FAST_BARRIER=1`、`TCM_TILE_MULT=2`；默认 8 线程 | 在 `combined-finals-r1` 基础上固化下一版默认开关（`SPINE_K1_NATIVE_POOL=0` 时保持 `k1_route=3`），保持 F16 键值缓存 |

## 使用说明

使用 [prepare.py](../../bench/finals-candidates/prepare.py) 从干净源码树重新生成并校验全部补丁，使用 [verify_local.py](../../bench/finals-candidates/verify_local.py) 在宿主机运行 RISC-V 交叉编译与 QEMU 核验。
合并默认值补丁使用 `--merged-defaults` 参数执行 QEMU 默认开关核验。
详细设计分析与板端测试协议见[决赛预分析与候选补丁报告](../2026-12-14-finals-candidates.md)。
