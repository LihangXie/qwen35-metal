# 优化日志

这些条目按实现顺序回填自当时的数值验收和实测。Git 历史从当前可验证的源码快照开始。后续每个优化增量新增一个编号条目，在同一提交保留改动、对照配置、正确性验证和原始 benchmark 数据，并同步更新根目录 README 的对比表。

| 步骤 | 增量 |
|---|---|
| [000](000-engine-baseline.md) | C++ CPU 和逐算子 Metal 基线 |
| [001](001-metal-submit.md) | Metal 合并提交 |
| [002](002-q8.md) | Q8 权重量化 |
| [003](003-mt-bench.md) | 固定 24 题和性能基线 |
| [004](004-chunked-prefill.md) | BF16 32-token prefill |
| [005](005-gdn-block.md) | Gated DeltaNet 块内递推 |
| [006](006-decode-profiling.md) | Decode 分段及算子计时 |
| [007](007-q8-packed-gemv.md) | Metal Q8 向量化 GEMV |
| [008](008-llama-cpp-reference.md) | llama.cpp 单请求 decode 对照 |
| [009](009-metal-q8-fused-mlp.md) | Metal Q8 MLP 双投影与 SwiGLU 融合 |
| [010](010-metal-q8-lm-head-split.md) | Metal Q8 LM head 多 SIMD group 规约 |
| [011](011-metal-gdn-single.md) | Metal Gated DeltaNet 单 token 并行递推 |
| [012](012-metal-q8-fast.md) | Metal Q8 模型层 GEMV 与投影并发 |
| [013](013-metal-q8-planar.md) | Q8 连续权重布局与 Metal 向量化读取 |
| [014](014-metal-mlx-q8-gemv.md) | MLX 式 Q8 多行 SIMD GEMV |
| [015](015-metal-decode-batch.md) | GPU greedy 与多 token Metal 提交 |
| [016](../OPTIMIZATION.md#本次-p0-1) | BF16 多行 SIMD GEMV 与 Metal 计量 |
| [017](017-metal-int4-group64.md) | INT4 Group 64 CPU、GEMV 和 tiled GEMM |
| [018](018-metal-prefill.md) | Metal 分块注意力、Q8 GEMM 与 prefill 算子计时 |
| [019](019-worker-prefix-cache.md) | 固定 KV 层间距与 GDN、卷积状态快照 |
| [020](020-api-worker-recovery.md) | API 请求指标、可选双 worker 与故障恢复 |
| [021](021-qwen35-2b.md) | 分离推理运行时并接入 Qwen3.5-2B |
