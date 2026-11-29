# 009 Metal Q8 MLP 双投影与 SwiGLU 融合

Qwen3.5-0.8B 的 24 层 MLP 都包含 gate 投影、up 投影和 SwiGLU。原先这三项各发一个 dispatch。启用 `--q8-fused-mlp` 后，一个 SIMD group 计算同一输出通道的两次 Q8 点积。每个 lane 复用同一个 FP32 输入元素，独立累加两组结果，然后在一次 kernel 中计算 `SiLU(gate) * up`，直接写给 down 投影。

这段每层由 3 次 dispatch 减至 1 次，24 层每 token 少 48 次 dispatch。两组矩阵权重仍各读一次，量化格式沿用现有 Q8，累加和规约为 FP32。两份未激活的投影没有单独写入 scratch。down 投影独立执行。

该实验选项覆盖 Metal Q8 单 token 前向，包括逐 token prefill 和 decode，默认沿用原路径。与 `--q8-gemv-packed` 同开时，融合 kernel 使用原 Q8 点积的线程映射，其余 GEMV 使用 packed kernel。使用 `--profile-decode ops` 时融合耗时记为 `fused_mlp`。

CPU 及 Metal 宿主二进制均构建通过。CPU BF16/Q8 fixture 数值回归通过。当前执行环境的 Metal 设备不可用，GPU shader 和运行结果待实机确认，本增量暂不记录性能数据。
