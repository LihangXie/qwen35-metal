# Qwen3.5-0.8B Metal 推理引擎

## 模块

| 层 | 当前职责 |
|---|---|
| 应用 | `tools/chat.py` 调用 tokenizer 和 C++ CLI。构建与推理使用 C++20、metal-cpp 和 Metal Shader。 |
| 推理控制 | `infer` 管理 token、位置、EOS、计时和数据输出。 |
| 模型执行 | `State::forward` 准备 RoPE 和提交 `State::encode`。后者按固定层序构建 Full Attention、Gated DeltaNet 和 MLP 的调用。 |
| 计算后端 | `Cpu` 是数值参考，`metal-step` 逐算子同步，`metal` 默认合并命令。 |
| 内存 | `Mapping` 映射权重，`State` 在请求初始化计算 arena 偏移。Metal 共享权重映射，静态预分配 KV、GDN 和卷积状态以及激活。 |

Python 的 Transformers 和 NumPy 仅用于离线验证与打包，生产 CLI 无需加载这些库。

## Prefill 与 decode

BF16 prefill 可按块执行 GEMM，在多 token 时选择已有 DeltaNet 分块 kernel。该 kernel 的块内递推仍按 token 顺序前进。现有 Q8 prefill 按 token 执行。INT4 支持 tiled GEMM，在 kernel 内解包矩阵 tile。无需输出时省去 LM head，最后一个输入 token 用于生成首个输出。

Decode 用单 token GEMV 和递推状态。planar Q8 对大矩阵按形状选择多行 SIMD kernel，小矩阵使用回退。P0-1 新增 `--bf16-gemv`，让对齐的大尺寸 BF16 GEMV 复用四行激活并在 SIMD 内规约。批量 decode 可把多步 greedy 生成编到同一命令缓冲，最后成批返回。

## 静态执行与状态

当前 arena 已有固定偏移、显式 KV/卷积/递推状态和权重映射。GPU 命令仍由每次前向编码，Metal 的 command buffer 和 encoder 仍按提交创建；激活 arena 还没有按生命周期全面复用。后续静态执行计划将在固定模型层序上预计算调用、形状和状态更新，使 prefill 与 decode 可独立选核，并保留 CPU 和逐算子路径。

[优化进度](OPTIMIZATION.md) · [测量说明](BENCHMARK.md)
