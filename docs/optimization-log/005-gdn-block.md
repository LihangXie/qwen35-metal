# 005 Gated DeltaNet 块内递推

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

[实测原始数据](../../benchmarks/results/mt-bench-bf16-gdn-block.json)
