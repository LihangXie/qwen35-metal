# 010 Metal Q8 LM head 多 SIMD group 规约

`--q8-lm-head-split` 只替换词表投影。本模型每个输出词对应 1024 列权重，即 32 个 Q8 块。原向量化路径让每个 lane 循环 32 次。新 kernel 用四个 SIMD group 处理同两行权重，每个 group 负责八个块，每个 lane 计算连续八项并将激活复用于两行。在 1024 列上每个 lane 的块循环只有一轮。每组先做 SIMD 规约，再通过 threadgroup 内存合并四组的部分和。较宽矩阵继续按 32 个块步进，奇数行尾屏蔽第二次输出。

权重布局沿用 36 字节 Q8 块，点积、乘尺度和规约以 FP32 执行。开关覆盖所有 LM head 投影，包括生成首 token、后续 decode 和逐位置 logits 导出。与旧向量化 GEMV 或 MLP 融合开关同用时，词表投影走这个 kernel，模型层采用各自选定的路径。

## 数值与对照

先检查 logits 和 greedy 序列，再用相同的问题和权重比较 `lm_head_ms` 与整步耗时。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal --backend metal \
  --q8 --q8-lm-head-split --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198
"$p" tools/benchmark.py --model weights/qwen35-q8.bin --profile-decode stages \
  --question-id 81 --question-id 131 --question-id 140 --output build/q8-lm-head-original.json
"$p" tools/benchmark.py --model weights/qwen35-q8.bin --profile-decode stages --q8-lm-head-split \
  --question-id 81 --question-id 131 --question-id 140 --output build/q8-lm-head-split.json
```

C++ CPU 和 Metal 宿主目标构建通过。CPU BF16/Q8 fixture 回归通过。CPU 映射模拟验证了 32～4096 列的七种形状，覆盖奇数行、部分 SIMD group 和多轮分块。当前执行环境无法创建 Metal 设备，本增量的 shader 编译、GPU 数值和性能待实机验证。
