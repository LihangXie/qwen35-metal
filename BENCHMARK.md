# 性能基线与测量

## 已有 M4 实测

| 路径 | Decode | 平均 TPOT | 说明 |
|---|---:|---:|---|
| BF16 Metal chunk32 + GDN block | 33.44 tok/s | 29.91 ms | 24 题历史基线；355 token 题 TTFT 1361.11 ms。 |
| 原版 Q8 Metal | 45.15 tok/s | 22.15 ms | 与以下两组同批次、24 题。 |
| planar Q8 + q8-fast | 48.52 tok/s | 20.61 ms | ITL p95 21.53 ms。 |
| planar Q8 + q8-fast + batch4 | 48.89 tok/s | 20.46 ms | ITL p95 82.93 ms，token 按批交付。 |
| llama.cpp Q8_0 | 87.2～87.5 tok/s | 约 11.45 ms | 同机 34/188/355 深度、15 步，合成输入且省略采样。 |

独立诊断中，BF16 的 355 token TTFT 为 1347.86 ms。据此换算的约 263 token/s 是 prompt 长度除以 TTFT，包含首 token 路径。新报告单独记录 `prefill_to_logits_ms`，它从计时开始到 prefill 最后一块的 logits 就绪，不含 CPU 采样。

接收同样问题 ID、模型格式、prompt、生成长度和软硬件设置后再比较。当前固定任务集默认每题 16 个输出，首 token 后的 TPOT 单独统计。聚合 runtime 指标按 prefill 输入数及 decode 的首 token 以后输出数归一化。GPU span 来自 command buffer 时间戳，与 CPU 等待时间可能重叠。有时间戳缺失时，汇总不报告 GPU 毫秒数。

[BF16 历史数据](benchmarks/results/mt-bench-bf16-gdn-block.json) · [BF16 355-token 诊断](benchmarks/results/decode-profile-bf16-gdn-stages.json) · [Q8 对照](benchmarks/results/decode-compare-planar.json) · [llama.cpp 结果](benchmarks/results/llama-bench-qwen35-q8-q4.json)

## P0-1 复现

先固定权重与数值验收，再测词表、MLP gate 和 MLP down 三种实际矩阵形状。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal --backend metal \
  --bf16-gemv --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198

for matrix in head gate down; do
  build/qwen-metal weights/qwen35-bf16.bin --backend metal --gemv-bench "$matrix"
  build/qwen-metal weights/qwen35-bf16.bin --backend metal --gemv-bench "$matrix" --bf16-gemv
  build/qwen-metal weights/qwen35-q8.bin --backend metal --gemv-bench "$matrix"
  build/qwen-metal weights/qwen35-q8-planar.bin --backend metal --gemv-bench "$matrix" --q8-fast
done

"$p" tools/benchmark.py --runtime-stats --model weights/qwen35-bf16.bin \
  --prefill-chunk 32 --gdn-block --output build/p0-bf16-original.json
"$p" tools/benchmark.py --runtime-stats --model weights/qwen35-bf16.bin \
  --prefill-chunk 32 --gdn-block --bf16-gemv --output build/p0-bf16-simd.json
"$p" tools/benchmark.py --runtime-stats --model weights/qwen35-q8-planar.bin \
  --q8-fast --output build/p0-q8-planar.json
```

微基准预热三次，每次测量单个 GEMV 的 GPU command-buffer span。报告的 GB/s 是矩阵权重及量化 scale 的逻辑字节除以 GPU span，可能包含缓存命中。DRAM 带宽、GPU 利用率和 kernel 空白时间从 Instruments 的 GPU counters 和 Metal System Trace 获取。记录测试机电源、温度与 GPU 频率，并说明会话是否已有编译缓存。用 `process_ms` 对照引擎内部时间，区分进程启动与测量区间；当前 JSON 的引擎计时从预热后开始。

每轮记录前后 Git commit、平台、原始 JSON、准确模式、命令和 dispatch 数、同步数、CPU 编码、GPU 时间、内存峰值和数值误差。GPU Counters 与 `powermetrics` 的频率、热稳定性采集作为同轮附件。P0-1 新路径 GPU 数据待补。

[Apple GPU 带宽计数器](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth) · [GPU 性能计数器](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)

[CPU 冒烟原始记录](benchmarks/results/p0-cpu-smoke.json)只用于校验报告的 prefill 口径与输出格式。
