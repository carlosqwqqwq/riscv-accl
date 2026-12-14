# 决赛候选补丁清单

本目录保存基于 `k1-final-20261128-r1` 源码树生成的 5 个独立候选补丁与 1 个组合补丁。
默认未设置环境变量时，全部新路径处于关闭状态，保持 `r1` 基线行为。
补丁身份、源文件散列与修改清单由 [index.json](index.json) 记录。

## 补丁列表

| 补丁 | SHA-256 | 运行开关 | 目标路径 |
| --- | --- | --- | --- |
| [P1-rvv-fused-norms-and-sync-elision.patch](P1-rvv-fused-norms-and-sync-elision.patch) | `773dce04052286d8e8069f89b0dd823407eebaae711cc7310022213240be2958` | `SPINE_K1_FUSE_V2=1`、`SPINE_K1_SYNC_ELIDE=1` | 预填充与解码：`ADD+RMS_NORM+MUL` 融合、RVV 归一化、零工作区节点栅栏消除 |
| [P2-spert-persistent-stream.patch](P2-spert-persistent-stream.patch) | `f43a71aede969084f61aeb9ca1a85fcf738f284174d87845e94dc0abb823de96` | `SPINE_K1_PERSIST_STREAM=1` | 运行时调度：跨图复用 SPERT 流句柄，省去每次借还仲裁 |
| [P3-b1r2-rvv-decode-gqa-v2.patch](P3-b1r2-rvv-decode-gqa-v2.patch) | `d7897a1cfbd6643cbae920fc09e31eecae07f3c1941e854ab9fe0c37566aef12` | `SPINE_K1_FA_GQA_V2=1` | 解码注意力：`LMUL=2` 向量点积、FP32 向量累加、2B `nek1 >= 64` 4 线程切分 |
| [P4-wide-rvv-q8-kv-attention.patch](P4-wide-rvv-q8-kv-attention.patch) | `d79929a534759e43d2f1b4aa6f248bc51a0f071d6b65277c139e2bd38d043af8` | `SPINE_K1_FA_Q8_KV=1` | 长上下文与带宽：宽 RVV 预填充与 B1 解码直读 `Q8_0` KV 缓存 |
| [P5-k1-hetero-native-runtime.patch](P5-k1-hetero-native-runtime.patch) | `f9c95b25086eac1574ab7170709e1f1090d0491caf2d7a12df17ed622886e260` | `SPINE_K1_NATIVE_POOL=1`、`SPINE_K1_FAST_BARRIER=1` | 运行时调度：原生 pthread 池与 4+4 异构八核分派，内联原子屏障替代 `spine_ctx_sync` |
| [combined-finals-r1.patch](combined-finals-r1.patch) | `5abaf71e3d94317a1ed3f606ed9db9005db2c9aed4023750a017aa472303ac3c` | 上述全部开关组合 | 单次构建全部候选开关，便于板端 ABBA 对照 |

## 使用说明

使用 [prepare.py](../../bench/finals-candidates/prepare.py) 从干净源码树重新生成并校验全部补丁，使用 [verify_local.py](../../bench/finals-candidates/verify_local.py) 在宿主机运行 RISC-V 交叉编译与 QEMU 核验。
详细设计分析与板端测试协议见[决赛预分析与候选补丁报告](../2026-12-14-finals-candidates.md)。
