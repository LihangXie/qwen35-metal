# 012 Metal Q8 模型层 GEMV 与投影并发

`--q8-fast` 一起启用两个改动，便于用同一轮端到端测试判断收益。

- 将原词表投影的多 SIMD group kernel 扩展到输出行数至少 128 的 Q8 GEMV，覆盖本模型的 attention 大投影、DeltaNet 大投影、MLP 和词表。每个 threadgroup 负责两行权重的点积，四个 SIMD group 分摊量化块，最后在 threadgroup 内合并部分和。小矩阵继续走常规 GEMV。
- 在 Metal 的 concurrent encoder 中，将全注意力的 Q/K/V、DeltaNet 的 mixed/Z/beta/decay、MLP 的 gate/up 分别组成独立投影组。组内读取同一份输入，写互不重叠的 scratch 区间。同步点放在每组结束后，消费者依然等所有投影完成。本模型每个 token 的这三类组共减少 90 个显式 buffer barrier。每步仍同步一次以读取生成结果。

沿用 36 字节 Q8 权重块和 FP32 累加。默认仍使用原 Q8 路径。验收时单独开启 `--q8-fast`，方便与同一权重下的默认路线对照。`metal-step` 和逐算子计时会按操作单独提交，此时使用新 GEMV，但不合并组内同步。

CPU 和 Metal 宿主目标构建通过。CPU BF16/Q8 小模型回归通过。另用真实 Q8 模型检查了三步共 144 组独立投影的输入输出区间，并把同组投影反序执行，所有词表 logits 逐元素一致。该会话无法创建设备，Metal 数值和性能需要实机验收。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal --backend metal \
  --q8 --q8-fast --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198 &&
"$p" tools/benchmark.py --backend metal --model weights/qwen35-q8.bin \
  --output build/q8-fast-original.json &&
"$p" tools/benchmark.py --backend metal --model weights/qwen35-q8.bin --q8-fast \
  --output build/q8-fast-combined.json
```

[Apple Metal 资源同步文档](https://developer.apple.com/documentation/metal/resource-synchronization)
