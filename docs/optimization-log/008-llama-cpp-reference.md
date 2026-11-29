# 008 llama.cpp 单请求 decode 对照

实测机器为 Apple M4。llama.cpp build 12774，commit `171527522`，报告的后端为 `BLAS,MTL`。Q8_0 和 Q4_K_M 来自同一个 [GGUF 仓库](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF)，使用相同的 GPU offload 配置，K/V cache 类型均为 FP16，FlashAttention 为自动模式。测试先填充指定上下文长度，再计时 15 个生成步，每种配置重复 5 次。

```sh
dir=weights/llama-bench
llama-bench -m "$dir/Qwen_Qwen3.5-0.8B-Q8_0.gguf"   -m "$dir/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf"   -ngl 99 -p 0 -d 34,188,355 -n 15 -r 5 -o json   > build/llama-bench-qwen35-q8-q4.json
```

| MT-Bench 题号 | 上下文 token | 本项目 Q8 Metal（tok/s） | llama.cpp Q8_0（tok/s） | llama.cpp Q4_K_M（tok/s） | 外部 Q8 / 本项目 Q8 | 外部 Q4 / 外部 Q8 |
|---|---:|---:|---:|---:|---:|---:|
| 81 | 34 | 43.85 | 87.50 ± 0.15 | 111.86 ± 0.96 | 2.00× | 1.28× |
| 131 | 188 | 45.54 | 87.23 ± 0.05 | 105.14 ± 10.21 | 1.92× | 1.21× |
| 140 | 355 | 43.97 | 87.21 ± 0.35 | 110.95 ± 2.10 | 1.98× | 1.27× |

本项目的数据取自 007 的原 Q8 kernel 同轮对照，按 prompt 长度配对。项目生成计时包含 CPU 贪心选 token 和每步同步。llama-bench 的合成输入和计时范围、GGUF 布局以及 KV 精度均有差异，倍数用于判断优化方向。

Q8_0 在三个深度均为 87.2～87.5 tok/s。Q4_K_M 在 188 token 时的五次吞吐为 110.75、111.73、111.46、103.96、87.80 tok/s，保留全部样本。结论只覆盖这些长度及单请求 decode。

本项目同期 Q8 约 22～23 ms/token，外部 Q8 约 11.5 ms/token。优先对照 LM head 与常见模型层 GEMV 的矩阵形状和传输效率，同时检查整步 GPU trace 中的递推算子、dispatch 和 barrier 空档，再决定 Q4 的实现顺序。

[原始 llama-bench 数据](../../benchmarks/results/llama-bench-qwen35-q8-q4.json) · [llama-bench 计时说明](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench)
