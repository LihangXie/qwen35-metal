# Qwen3.5-0.8B 文本推理

纯 C++20 CPU 和 metal-cpp 实现，单序列、逐 token 前向。Python 负责权重打包、分词和 Transformers 数值对照。文本前向使用官方 checkpoint 的语言模型权重，覆盖 Gated DeltaNet 和门控全注意力。

## 一次验收

先安装 `hf` CLI，以及带 Qwen3.5 支持的 Transformers、PyTorch、NumPy。Apple [metal-cpp](https://developer.apple.com/metal/cpp/) 头文件默认放在 `vendor/metal-cpp`，也可用 `METAL_CPP` 指向包含 `Metal/` 和 `Foundation/` 的目录。通过 `QWEN_PYTHON` 可指定已安装依赖的解释器。

```sh
sh tools/accept.sh
```

脚本下载官方 checkpoint 到 `weights/hf35`，构建 Metal 二进制，依次比较 BF16 和 Q8 在 CPU、逐算子 Metal、每 token 合并提交 Metal 上的全词表 logits 和贪心 token。Q8 的参考使用同一份量化权重反量化为 FP32，脚本同时报告它相对原始 BF16 的偏差。打包文件保存在 `weights/qwen35-bf16.bin` 和 `weights/qwen35-q8.bin`。

## 使用

```sh
make
python3 tools/pack.py weights/hf35 weights/qwen35-bf16.bin
python3 tools/chat.py weights/hf35 weights/qwen35-bf16.bin '用一句话解释统一内存'
python3 tools/chat.py weights/hf35 weights/qwen35-q8.bin '用一句话解释统一内存' --backend metal
```

C++ 也可以直接接收 token ID。加 `--logits FILE` 可导出每个实际前向位置的全词表 FP32 logits。

```sh
./build/qwen weights/qwen35-bf16.bin --generate 8 9707
python3 tools/verify.py --both
```

## 前向实现

- 24 层中有 18 层 Gated DeltaNet 和 6 层门控全注意力。DeltaNet 先做因果深度卷积，再对 Q/K 做 L2 归一化，并保持每头的 FP32 矩阵状态。读出经过带 SiLU 门的 RMSNorm。
- 全注意力的 Q 投影把 query 和 gate 按头交错存放，计算时分别取出。每个 256 维 Q/K 头只旋转前 64 维，并沿用因果 GQA 和 KV cache。普通 RMSNorm 的倍率是 `1 + weight`。
- Metal 通过 `mmap` 和共享 buffer 复用权重页。`metal-step` 每个算子同步一次，`metal` 将每 token 的算子编码进同一个 command buffer。两种模式使用同一组 kernel。
- Q8 按每 32 个矩阵权重存放一组 int8 和一个 FP32 scale。卷积、归一化参数、DeltaNet 状态和所有累加保持 FP32。

## Benchmark 对比

MacBook Air M4 上实测固定的 MT-Bench 首轮 24 题，单请求，关闭思考模式，贪心生成，每题固定输出 16 token。前三组使用逐 token prefill。后两组使用 32-token prefill，最后一列额外开启 Gated DeltaNet 块内递推。

| 指标 | BF16 CPU | BF16 Metal | Q8 Metal | BF16 Metal + 分块 | BF16 Metal + 分块 + GDN |
|---|---:|---:|---:|---:|---:|
| TTFT p50（ms） | 8,558.06 | 793.63 | 612.76 | 185.19 | 149.83 |
| TTFT p95（ms） | 46,831.77 | 4,531.81 | 3,312.52 | 872.02 | 674.88 |
| TPOT 均值（ms） | 378.65 | 30.70 | 21.78 | 31.33 | 29.91 |
| TPOT p95（ms） | 391.32 | 31.51 | 22.45 | 32.14 | 31.14 |
| ITL p95（ms） | 403.50 | 32.35 | 23.01 | 32.76 | 31.23 |
| 平均引擎端到端耗时（ms） | 21,008.41 | 1,913.11 | 1,404.77 | 766.79 | 680.07 |
| 持续生成（tok/s） | 2.64 | 32.57 | 45.92 | 31.91 | 33.44 |
| 整体输出吞吐（tok/s） | 0.76 | 8.36 | 11.39 | 20.87 | 23.53 |

TTFT 是首 token 延迟，TPOT 是第一个输出之后的每 token 耗时，ITL 是相邻输出间隔。引擎计时从预热结束后开始，整体输出吞吐的分母包含 prompt 处理。两项 prefill 优化的主要收益是 TTFT，多轮测量才能区分解码波动。

[BF16 CPU](benchmarks/results/mt-bench-cpu-bf16.json) · [逐 token Metal](benchmarks/results/mt-bench-results.json) · [32-token prefill](benchmarks/results/mt-bench-bf16-chunk32.json) · [GDN 块内递推](benchmarks/results/mt-bench-bf16-gdn-block.json)

### 复现

```sh
python3 tools/benchmark.py --backend cpu --binary build/qwen --model weights/qwen35-bf16.bin \
  --output build/mt-bench-cpu-bf16.json
python3 tools/benchmark.py
python3 tools/benchmark.py --model weights/qwen35-bf16.bin --prefill-chunk 32 \
  --output build/mt-bench-bf16-chunk32.json
python3 tools/benchmark.py --model weights/qwen35-bf16.bin --prefill-chunk 32 --gdn-block \
  --output build/mt-bench-bf16-gdn-block.json
```

### llama.cpp 单请求 decode 对照

Apple M4，按 MT-Bench 三个代表长度配对。外部结果用合成 token，单独计时 15 个 decode 步，显示五次重复的均值 ± 标准差。本项目使用实际 MT-Bench prompt 和常规生成计时。

| MT-Bench 题号 | 上下文 token | 本项目 Q8 Metal（tok/s） | llama.cpp Q8_0（tok/s） | llama.cpp Q4_K_M（tok/s） | 外部 Q8 / 本项目 Q8 | 外部 Q4 / 外部 Q8 |
|---|---:|---:|---:|---:|---:|---:|
| 81 | 34 | 43.85 | 87.50 ± 0.15 | 111.86 ± 0.96 | 2.00× | 1.28× |
| 131 | 188 | 45.54 | 87.23 ± 0.05 | 105.14 ± 10.21 | 1.92× | 1.21× |
| 140 | 355 | 43.97 | 87.21 ± 0.35 | 110.95 ± 2.10 | 1.98× | 1.27× |

外部 Q8 的生成吞吐为本项目同期 Q8 的 1.92～2.00 倍。同一外部引擎里，Q4_K_M 比 Q8_0 快 20.5%～27.8%。下一步先定位 Q8 路径的性能差距。

[原始 llama-bench 数据](benchmarks/results/llama-bench-qwen35-q8-q4.json) · [对照配置与分析](docs/optimization-log/008-llama-cpp-reference.md)

### Decode profiling

[分段及逐算子计时](docs/optimization-log/006-decode-profiling.md)覆盖模型层、LM head 和 CPU argmax。使用 `--profile-decode stages|ops`，可用 `--question-id` 选择已固定的 MT-Bench 题目。

### Q8 GEMV 对照

| Metal Q8，24 题 | TTFT p50（ms） | TPOT 均值（ms） | ITL p95（ms） | 持续生成（tok/s） |
|---|---:|---:|---:|---:|
| 原 GEMV | 616.93 | 21.83 | 23.12 | 45.80 |
| 向量化 GEMV（`--q8-gemv-packed`） | 601.76 | 21.59 | 23.26 | 46.31 |

同轮 A/B 使用同一份 Q8 权重。向量化 GEMV 的平均 TPOT 下降 1.1%，ITL p95 上升 0.6%。原 GEMV 继续作为默认。

[原 GEMV 数据](benchmarks/results/mt-bench-q8-gemv-original.json) · [向量化 GEMV 数据](benchmarks/results/mt-bench-q8-gemv-packed.json) · [数值验收及 A/B 命令](docs/optimization-log/007-q8-packed-gemv.md)

### Q8 MLP 融合

Metal Q8 可用 `--q8-fused-mlp` 将 gate 投影、up 投影和 SwiGLU 合为一个 kernel。CLI、chat 包装器和 benchmark 支持同一选项。当前记录为每个 token 少 48 次 dispatch，实际 TPOT 待测。

[实现及适用范围](docs/optimization-log/009-metal-q8-fused-mlp.md)

### Q8 LM head 多组规约

`--q8-lm-head-split` 让四个 32-lane SIMD group 分摊两行词表权重的点积。沿用现有 Q8 文件，使用 FP32 计算，默认模式继续使用原 GEMV。

[实现与验收命令](docs/optimization-log/010-metal-q8-lm-head-split.md)

3 题、45 个 decode 步的分段对照中，LM head 从 3.10 降到 2.91 ms/token，整步从 21.34 降到 21.19 ms/token。

### Metal 单 token DeltaNet

`--gdn-single` 将并行状态递推用于单 token，支持模型现有的 Q8 和 BF16 Metal 路径。三题实测中，模型层从 17.46 降到 17.37 ms/token，整步从 21.34 升到 21.87 ms/token。开关保持可选。[改动与验收](docs/optimization-log/011-metal-gdn-single.md)

### Q8 Metal 全路径实验

`--q8-fast` 把多 SIMD group 的 Q8 GEMV 用到模型层和词表投影，并让同一输入上的独立投影共用一个同步点。沿用已有 Q8 权重。实机性能待测。

[实现与验收](docs/optimization-log/012-metal-q8-fast.md)

### Q8 连续权重布局

`tools/pack.py --q8-planar` 将每个矩阵的 INT8 权重和 FP32 block scale 分开存放。运行时按文件格式选择向量化读取，支持 CPU 和 Metal。原 Q8 模型加载方式不变。[布局与验证](docs/optimization-log/013-metal-q8-planar.md)

### MLX 式 Q8 GEMV

连续 Q8 权重的大矩阵路径使用 MLX `qmv_fast` 的线程分工。每个 SIMD group 负责四行点积，每个 threadgroup 共处理八行。在下方 24 题对照中记录了整条路径的实测速率。[源码依据与验证](docs/optimization-log/014-metal-mlx-q8-gemv.md)

### 批量提交 greedy decode

Metal 可用 `--decode-batch 4` 将后续最多四步 greedy generation 编入一次提交。首 token 单独交付，后续按批返回。实测收益见下表。[设计与计时口径](docs/optimization-log/015-metal-decode-batch.md)

| Metal Q8 配置 | TTFT p50（ms） | 平均 TPOT（ms） | ITL p95（ms） | Decode（tok/s） |
|---|---:|---:|---:|---:|
| 原始 Q8 | 636.79 | 22.15 | 24.79 | 45.15 |
| planar Q8 + q8-fast | 565.06 | 20.61 | 21.53 | 48.52 |
| planar Q8 + q8-fast + batch4 | 601.54 | 20.46 | 82.93 | 48.89 |

优化的逐步路径相对原版平均 TPOT 降低 6.9%。batch4 在该配置上只再降低 0.16 ms/token，ITL p95 为 82.93 ms。流式生成的对照采用逐 token 交付。

[原始 Q8](benchmarks/results/decode-compare-original.json) · [planar](benchmarks/results/decode-compare-planar.json) · [batch4](benchmarks/results/decode-compare-batch4.json)

### INT4 Group 64

`tools/pack.py --int4 --head-bits 4|6|8` 可生成模型主体 Q4 的文件，embedding 和 LM head 共享同一张指定精度的矩阵。CPU 与 Metal 从文件中读取对应格式。

[INT4 布局、CPU 结果与验收](docs/optimization-log/017-metal-int4-group64.md)

### Metal GPU Sampling

引擎、`tools/chat.py` 和 `tools/benchmark.py` 可传 `--gpu-top-k 1`，在 GPU 上执行 greedy argmax。设为 `2` 至 `32` 时，在精确 Top-K 内按温度 1 的 softmax 分布采样，可用 `--seed N` 重放同一输入的采样序列。LM Head 和规约共用原有提交，CPU 每个 token 只读取 4 字节 ID。默认模式沿用 CPU greedy，可用于验证。启用 GPU 采样的 benchmark 中，`prefill_to_logits_ms` 的结束标记还包含首 token 的 GPU 规约。

### Joined Q8 与低开销 Decode

`tools/pack.py CHECKPOINT OUTPUT --q8-planar-joined` 将 QKV、GDN 输入投影及 Gate/Up 分别拼为三类连续矩阵。Metal `--q8-fast` 使用合并投影。CPU 和旧权重保留原来的独立投影路径。

`--fuse-decode` 为 planar Q8 启用剩余算子融合。Residual Add 与 RMSNorm 合并，GDN 卷积归一化和门控递推合并为两个 dispatch。Full Attention 在上下文不超过 512 token 时用两个 dispatch 完成 QK-Norm、RoPE、KV 写入、注意力和输出门控，更长上下文走原路径。

`--decode-async --gpu-top-k 1` 使用两个 command buffer 重叠当前步 GPU 执行与下一步 CPU 编码，保持逐 token 交付和 EOS 语义。

`--flash-decode --fuse-decode` 在 decode 看到至少 256 个上下文 token 时，将每个 Query head 的 KV 序列按 64 个位置切块。一个 kernel 计算各块的局部输出和 softmax 统计量，另一个 kernel 合并结果。短上下文沿用单组融合 Attention，预填充沿用现有路径。KV 缓存保持 FP32。

planar Q8（包括 joined 权重）可用 `--prefill-chunk 32 --gdn-block` 批量处理 prompt。保持已有权重和单 token decode 路径。三个阶段的计时及复现命令见 [Q8 分块 Prefill](BENCHMARK.md#q8-分块-prefill)。

| 固定 24 题 Q8 | Decode（tok/s） | TPOT（ms） | TTFT p50（ms） |
|---|---:|---:|---:|
| SIMD RMSNorm | 75.05 | 13.32 | 330.85 |
| float4 RMSNorm + GPU greedy | 84.84 | 11.79 | 299.16 |
| Joined Q8 + 算子融合 + 异步 | 待测 | 待测 | 待测 |

[复现命令](BENCHMARK.md#joined-q8-融合与异步提交)

## 优化日志

[按步骤阅读实现、数值验收和性能增量](docs/optimization-log/README.md)。
