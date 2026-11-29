# 007 Metal Q8 向量化 GEMV

BF16 chunk32 + Gated DeltaNet 的分段计时使用 MT-Bench 第 81、131、140 题，覆盖 45 个解码步。第 81、131、140 题的 TTFT 分别为 147.0、678.1、1347.9 ms。

| Metal 配置 | 模型层 ms/token | LM head ms/token | CPU argmax ms/token | 墙钟 ms/token |
|---|---:|---:|---:|---:|
| BF16 chunk32 + GDN | 22.82 | 5.49 | 0.158 | 29.27 |
| Q8 逐 token，原 GEMV | 18.05 | 3.31 | 0.148 | 22.60 |

两行均为分段计时，包含诊断模式的提交开销。正式对比使用关闭 profiling 的固定 24 题 benchmark。

[BF16 chunk32 + GDN 原始分段数据](../../benchmarks/results/decode-profile-bf16-gdn-stages.json)。

`--q8-gemv-packed` 让每个 lane 在同一个 32 权重块内读取四个连续的 INT8 权重和四个 FP32 激活，计算 FP32 点积后乘块尺度。每个输出行由 8 个 lane 规约，每个 SIMD group 同时计算 4 行。权重文件和量化精度沿用原 Q8 格式。新 kernel 覆盖逐 token prefill 和 decode 中的 Q8 线性投影，包括共享词表权重的 LM head。默认使用原 kernel。

## 验证与对照

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal \
  --backend metal --q8 --q8-gemv-packed \
  --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198 &&
"$p" tools/benchmark.py --model weights/qwen35-q8.bin \
  --output build/mt-bench-q8-gemv-original.json &&
"$p" tools/benchmark.py --model weights/qwen35-q8.bin --q8-gemv-packed \
  --output build/mt-bench-q8-gemv-packed.json
```

验收先比较 FP32 logits 和 greedy token，再比较同一份 Q8 权重的两组 TPOT、ITL、持续生成吞吐和 TTFT。原 Q8 kernel 的历史 24 题 TPOT 均值为 21.78 ms，ITL p95 为 23.01 ms，持续生成吞吐为 45.92 tok/s。

宿主 C++ CPU 和 Metal 两个目标均构建通过。完整模型的 CPU BF16/Q8 各通过 11/11 个位置的 greedy 核对，logits 最大绝对误差分别为 9.01e-5 和 1.09e-4。CPU 模拟另核对了 36 字节 Q8 块寻址、有符号权重、8 lane 规约及尾部输出行。以下 GPU A/B 来自 Apple Silicon 实机。两份性能报告只记录计时，logits 验收结果另由上面的验证命令输出。

## 实机 A/B

两轮均关闭 profiling，使用相同的 24 题和 1,428 个输入 token，每题生成 16 个 token。原 GEMV 和向量化 GEMV 各运行一轮，按题目 ID 配对。

| 指标 | 原 GEMV | 向量化 GEMV | 变化 |
|---|---:|---:|---:|
| TPOT 均值（ms） | 21.83 | 21.59 | −1.09% |
| TPOT p95（ms） | 22.80 | 22.59 | −0.92% |
| ITL p95（ms） | 23.12 | 23.26 | +0.60% |
| 持续生成（tok/s） | 45.80 | 46.31 | +1.11% |
| TTFT p50（ms） | 616.93 | 601.76 | −2.46% |
| TTFT p95（ms） | 3328.34 | 3301.19 | −0.82% |

24 题中有 16 题的平均 TPOT 下降。平均每 token 节省 0.24 ms，ITL p95 增加 0.14 ms。单轮 A/B 受运行波动影响，原 kernel 继续作为默认。

[原 GEMV 数据](../../benchmarks/results/mt-bench-q8-gemv-original.json) · [向量化 GEMV 数据](../../benchmarks/results/mt-bench-q8-gemv-packed.json)
