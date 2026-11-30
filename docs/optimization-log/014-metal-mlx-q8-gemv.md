# 014 MLX 式 Q8 多行 SIMD GEMV

MLX `qmv_fast_impl` 为 8-bit 路径提供了一个具体的线程分工。每个 lane 处理相邻的 8 个权重，每个 SIMD group 复用激活寄存器为 4 个输出行计算部分和，两个 SIMD group 组成一个 threadgroup。每行只需 SIMD 内规约。这里把该分工用于本项目的有符号 INT8 和 FP32 block scale，点积累加为 FP32。[MLX 源码](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h)

本项目对输入宽度为 256 的倍数、输出至少 128 行的 planar Q8 投影自动选择这个 kernel，覆盖已下载模型的主要投影和 LM head。较小的矩阵以及其余宽度仍使用已有 planar kernel。上一版每个 threadgroup 算两行，新选型算八行，且省掉组内共享内存与跨 SIMD group 的同步。四行累加和更长的 lane 内循环也可能影响占用率，GPU 性能待测。

CPU 与 Metal 宿主目标构建通过，planar Q8 小模型数值回归通过。CPU 模拟核对了 256、512、1024、2048 和 3584 列的线程分工，覆盖输出行尾部，点积最大绝对误差为 1.34e-5。当前会话无法创建设备，GPU shader、模型数值和 tok/s 仍需实机确认。

同机 `llama.cpp` Q8 的约 87 tok/s 是端到端参照。MLX 的 kernel 结构提供了硬件映射依据，应用到当前引擎后仍需要独立证明能达到 80 tok/s。
