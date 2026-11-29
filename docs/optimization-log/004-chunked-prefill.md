# 004 BF16 分块预填充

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

[实测原始数据](../../benchmarks/results/mt-bench-bf16-chunk32.json)
