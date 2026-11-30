# 第三方源码与参考

| 来源 | 用途与适配 | 许可证或来源 |
|---|---|---|
| MLX | `qmv_fast_impl` 的多行 SIMD 分工用于项目的有符号 planar Q8 与 BF16 读入。kernel 接入本项目的 arena、参数 ABI 和 FP32 累加。 | [源码](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h) · [MIT](https://github.com/ml-explore/mlx/blob/main/LICENSE) |
| llama.cpp / ggml | Q8 多组分摊和 SIMD 规约的实现参照。项目保留自己的权重格式和 Metal dispatch，没有链接 ggml。 | [Metal 源码](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal) · [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |
| BaseRT | 多 token 分摊 CPU–GPU 同步的公开设计依据。批量 greedy 由本项目实现。 | [论文](https://arxiv.org/abs/2607.00501) |
| Apple metal-cpp | C++ 调用 Metal 与 Foundation 的构建依赖。 | [发行包与许可](https://developer.apple.com/metal/cpp/) |
| Qwen3.5-0.8B | 官方 checkpoint 用于运行与 reference 对拍。 | [模型卡和许可证](https://huggingface.co/Qwen/Qwen3.5-0.8B) |

P0-2 的 64 权重分组和 scale 分离参考 MLX 量化思想。项目使用自己的对称量化和独立 Q6 高位平面，文件与 MLX/GGUF 不互通。[MLX 量化接口](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul.html)

MLX Steel、EdgeRunner、mlx-lm 的 GDN 与推测解码实现是后续调研对象。对可移植的源码按文件记录固定 revision、上游路径、许可和修改范围，直接移植时在分发物里保留该来源要求的许可与版权声明。MetalRT 的已发布二进制不作为源码移植来源。

[MetalRT 发布说明](https://github.com/RunanywhereAI/metalrt-binaries)
