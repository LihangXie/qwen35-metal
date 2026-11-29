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

## BF16 分块预填充

使用 `--prefill-chunk 32` 开启。每块按层处理，投影和 MLP 改用批量矩阵乘。Metal kernel 的每个 threadgroup 负责 8 个 token、16 个输出通道，在组内共享权重和输入。全注意力仍按位置应用因果限制。Gated DeltaNet 在块内按 token 顺序更新卷积历史和递推状态。每块在合并提交模式中提交一次。

`--prefill-chunk 1` 是逐 token 基线，也是默认值。Q8 权重使用逐 token 路径。生成阶段继续使用原有单 token GEMV。

```sh
python3 tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal \
  --backend metal --prefill-chunk 32 \
  --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198 $(seq 1 26)

python3 tools/benchmark.py --model weights/qwen35-bf16.bin --prefill-chunk 32 \
  --output build/mt-bench-bf16-chunk32.json
```

验证脚本对照 Transformers 和逐 token 路径的每个输入位置的 logits，再核对续写的 4 个贪心 token。基准仍使用同一组 24 题。主比较指标为首 token 延迟 p50、p95 和 355-token 输入的首 token 延迟。

CPU 上，官方 BF16 权重的 37-token 用例逐位置 logits 与逐 token 路径完全一致，续写 token 4/4 一致。分块路径相对 Transformers FP32 的最大 logit 绝对误差为 8.96e-5。

Metal 实机上，相对 Transformers FP32 和逐 token Metal 的最大 logit 绝对误差分别为 **1.07e-4** 和 **8.85e-5**，两项对照各有 37/37 个位置的 argmax 一致，续写 token 4/4 一致。

| MT-Bench 24 题，BF16 Metal | 逐 token 基线 | 32-token 分块 | 基线耗时 / 分块耗时 |
|---|---:|---:|---:|
| 平均 TTFT | 1,452.59 ms | 296.78 ms | 4.89× |
| TTFT p50 | 793.64 ms | 185.19 ms | 4.29× |
| TTFT p95 | 4,531.81 ms | 872.02 ms | 5.20× |
| 355-token 输入 TTFT | 8,841.36 ms | 1,777.79 ms | 4.97× |
| 平均引擎端到端延迟 | 1,913.11 ms | 766.79 ms | 2.49× |
| 平均完整子进程耗时 | 2,142.54 ms | 1,100.69 ms | 1.95× |

持续生成速度从 32.57 到 31.91 tok/s，本次低约 2.0%。含 prompt 处理的整体输出吞吐从 8.36 提升到 20.87 tok/s。每轮 24 题，单请求、每题固定生成 16 个 token。引擎内计时在预热之后开始，完整子进程耗时则包含启动和预热。逐题记录见 `build/mt-bench-bf16-chunk32.json`。

## Gated DeltaNet 块内递推

`--prefill-chunk 32 --gdn-block` 在 BF16 分块预填充中启用。块内卷积保持原有顺序，Q/K 归一化和两个门值按块提交。每个 DeltaNet 层再用一个 Metal kernel 完成整块的因果递推，按 token 产出读出向量，最后写回状态。Metal 路径用 8 个 SIMD lane 协作维护状态矩阵的一列，当前支持 128 个 key 通道的模型。块尾只有一个 token 或进入生成阶段时使用单 token 递推。

```sh
python3 tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal \
  --backend metal --prefill-chunk 32 --gdn-block \
  --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198 $(seq 1 26)

python3 tools/benchmark.py --model weights/qwen35-bf16.bin --prefill-chunk 32 --gdn-block \
  --output build/mt-bench-bf16-gdn-block.json
```

正确性对照使用相同的 32-token prefill 和原逐 token 递推，检查每个位置的 logits 及后续 4 个生成 token。性能基线为 `build/mt-bench-bf16-chunk32.json`，TTFT p50 为 185.19 ms、p95 为 872.02 ms。官方 BF16 权重的 37-token CPU 用例与逐 token 递推的 logits 完全一致，随后 4 个生成 token 也一致。Metal 实机的最大 logit 绝对误差相对 Transformers FP32 为 **1.03e-4**，相对同块大小的逐 token 递推为 **7.52e-5**。两项对照各有 37/37 个位置的 argmax 一致，续写 token 4/4 一致。

| MT-Bench 24 题，BF16 Metal | 32-token prefill | 加 Gated DeltaNet 块内递推 | 变化 |
|---|---:|---:|---:|
| 平均 TTFT | 296.78 ms | 231.49 ms | −22.0% |
| TTFT p50 | 185.19 ms | 149.83 ms | −19.1% |
| TTFT p95 | 872.02 ms | 674.88 ms | −22.6% |
| 355-token 输入 TTFT | 1,777.79 ms | 1,361.11 ms | −23.4% |
| 平均引擎端到端延迟 | 766.79 ms | 680.07 ms | −11.3% |
| 整体输出吞吐 | 20.87 tok/s | 23.53 tok/s | +12.8% |
| 持续生成速度 | 31.91 tok/s | 33.44 tok/s | +4.8% |

两轮使用相同的 24 个输入和相同的 16-token 输出长度，24/24 题的 TTFT 均下降。持续生成使用单 token 递推，本次解码速度差异仅作为两轮观测记录。逐题结果见 `build/mt-bench-bf16-gdn-block.json`。

## MT-Bench 推理性能基准

取 MT-Bench 首轮的 24 道短题，每类 3 道。题目 ID 固定，数据来自 [FastChat 固定版本](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl)。脚本会检查整个题集的 SHA-256。

```sh
python3 tools/benchmark.py
```

默认顺序测试 BF16 和 Q8 的合并提交 Metal，结果写到 `build/mt-bench-results.json`。每次请求独立启动一个引擎进程，在计时前执行一次单 token 预热并清空状态。正式计时使用单请求、关闭思考模式及贪心解码。为统一输出长度，benchmark 模式继续执行到 16 个生成 token。

- TTFT 从引擎开始处理 prompt 计到第一个输出 token 选出。ITL 统计同一请求中的相邻输出间隔。TPOT 取每条请求在第一个输出之后的平均间隔。引擎端到端延迟计到最后一个输出 token 选出。
- 延迟报告均值、p50、p95 和 p99。另报告请求吞吐、输入和输出 token 吞吐、首 token 之后的解码速度，以及每题的实际输入长度。24 条样本的 p99 适合回归对比，长期尾延迟需要更多样本。
- 吞吐分母为所有引擎端到端耗时之和。JSON 中的 `process_ms` 单独记录含初始化、预热和退出的整个子进程耗时。内存项包括引擎进程峰值 RSS、权重文件大小及最大工作区缓冲区字节数。统一内存下这些数字有重叠。

使用 `--backend cpu --binary build/qwen` 可测 CPU，`--repeat` 可增加重复轮数。需要将本轮数据写到其他位置时，传 `--output`。

### CPU BF16 基线

24/24 题完成，共 1,428 个输入 token 和 384 个输出 token。

| 延迟 | 均值 | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| 首 token 延迟（s） | 15.33 | 8.56 | 46.83 | 82.09 |
| 相邻 token 间隔（ms） | 378.65 | 378.43 | 403.50 | 433.88 |
| 每请求输出 token 平均间隔（ms） | 378.65 | 382.07 | 391.32 | 395.65 |
| 引擎端到端延迟（s） | 21.01 | 14.26 | 52.53 | 87.86 |
| 整个子进程耗时（s） | 21.59 | 14.77 | 52.98 | 88.32 |

持续解码 **2.64 tok/s**。按所有引擎端到端耗时，输入、输出和总 token 吞吐分别为 **2.83、0.76、3.59 tok/s**，请求吞吐为 **0.0476 请求/s**。引擎峰值 RSS 为 **1.54 GB**，最大工作区缓冲区为 **30.9 MB**。逐题数据见 `build/mt-bench-cpu-bf16.json`。

### 同一题集实测对比

三组均完成 24/24 题，共 1,428 个输入 token 和 384 个输出 token。两组 Metal 使用每 token 合并提交。

| 指标 | BF16 CPU | BF16 Metal | Q8 Metal |
|---|---:|---:|---:|
| 首 token 延迟 p50（s） | 8.558 | 0.794 | 0.613 |
| 首 token 延迟 p95（s） | 46.832 | 4.532 | 3.313 |
| 相邻输出间隔 p95（ms） | 403.500 | 32.351 | 23.010 |
| 每题平均输出间隔 p50（ms） | 382.074 | 30.814 | 21.672 |
| 引擎端到端延迟 p50（s） | 14.258 | 1.251 | 0.938 |
| 持续生成（tok/s） | 2.641 | 32.572 | 45.922 |
| 整体输出吞吐（tok/s） | 0.762 | 8.363 | 11.390 |
| 输入加输出吞吐（tok/s） | 3.594 | 39.465 | 53.745 |
| 请求吞吐（请求/s） | 0.048 | 0.523 | 0.712 |
| 进程峰值 RSS（MB） | 1538.097 | 37.257 | 37.241 |

Metal 上，Q8 持续生成速度是 BF16 的 **1.41 倍**，平均引擎端到端耗时从 **1.913 s** 降到 **1.405 s**。最长输入有 355 个 token，首 token 耗时从 **8.84 s** 降到 **6.52 s**。进程 RSS 只反映进程的驻留内存口径，Metal 的权重映射和设备内存不能由此读数推算。两组 Metal 的全量延迟分位数和逐题数据见 `build/mt-bench-results.json`。

## 实机验收

2026 年 11 月 29 日，在 MacBook Air M4 上使用官方 Qwen3.5-0.8B 权重，对照 Transformers 5.22.2 FP32 前向。测试序列有 11 个输入位置，每个位置都比较全词表 logits 和贪心 token。Q8 与同一份 Q8 权重的 FP32 反量化参考对照。

| 精度 | 后端 | 耗时 | 最大 logit 绝对误差 | 平均 logit 绝对误差 | 贪心 token |
|---|---|---:|---:|---:|---:|
| BF16 | CPU | 3.90805 s | 9.012222e-5 | 6.963082e-6 | 11/11 |
| BF16 | 逐算子 Metal | 1.65354 s | 9.250641e-5 | 7.638864e-6 | 11/11 |
| BF16 | 合并提交 Metal | 0.444182 s | 9.250641e-5 | 7.638864e-6 | 11/11 |
| Q8 | CPU | 5.62244 s | 1.088381e-4 | 6.687385e-6 | 11/11 |
| Q8 | 逐算子 Metal | 1.27338 s | 9.059906e-5 | 7.540719e-6 | 11/11 |
| Q8 | 合并提交 Metal | 0.312543 s | 9.059906e-5 | 7.540719e-6 | 11/11 |

合并提交相对逐算子提交的加速比分别为 **3.72 倍**（BF16）和 **4.07 倍**（Q8）。合并提交下，Q8 相对 BF16 的加速比为 **1.42 倍**。这些是单次验收中的前向计算加 logits 导出耗时，计时从后端初始化完成后开始。持续生成吞吐尚未单独测量。

BF16 与 Q8 打包文件分别为 1,505,783,136 和 847,875,424 字节，缩小约 **43.7%**。Q8 相对原始 BF16 参考的最大和平均 logit 偏差分别为 0.5671887 和 0.0479349，这 11 个位置的贪心 token 全部一致。

当前实现覆盖文本前向与贪心生成。

### 合成权重回归

| CPU 测试 | BF16 最大误差 | Q8 最大误差 | 贪心 token |
|---|---:|---:|---:|
| 完整 24 层和词表尺寸，随机 checkpoint | 3.63e-5 | 2.99e-5 | 两种精度均 8/8 |
| 小型混合模型，70 个位置 | 3.58e-7 | 3.58e-7 | 两种精度均 70/70 |
