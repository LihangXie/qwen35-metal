# 011 Metal Gated DeltaNet 单 token 并行递推

`--gdn-single` 让每次单 token 的 DeltaNet 更新复用现有 `delta_recur_block` kernel，传入 `tokens=1`。对每个状态列，原实现由一个线程串行遍历 128 个 key 元素。并行 kernel 用 8 个 lane 分摊，每个 lane 在寄存器里维护 16 个状态元素，通过 SIMD 规约求两次点积，最后写回状态。

适用于 key 维度为 128 的 BF16 和 Q8 Metal 模型。逐 token prefill、decode 和逐位置校验都能使用。卷积、归一化、门值和状态布局沿用现有实现。已有 `--gdn-block` 对多 token prefill 的选择不变。新开关默认关闭。

CPU 与 Metal 宿主目标构建通过，CPU BF16/Q8 fixture 回归通过。GPU 分段计时结果见下表。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal --backend metal \
  --q8 --gdn-single --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198
"$p" tools/benchmark.py --model weights/qwen35-q8.bin --profile-decode stages --gdn-single \
  --question-id 81 --question-id 131 --question-id 140 --output build/q8-gdn-single.json
```

与 `build/q8-lm-head-original.json` 使用相同的三道题、权重和 profiling 设置。两边均关闭 LM head split。主要对比 `layer_ms` 和 `wall_ms`。

## 实机结果

两组为 Q8 Metal，各测三题、45 个 decode 步，均关闭 LM head split。

| 分段（ms/token） | 原 Q8 | 并行 DeltaNet | 差值 |
|---|---:|---:|---:|
| 模型层 | 17.463 | 17.371 | −0.092 |
| LM head | 3.098 | 3.371 | +0.273 |
| CPU argmax | 0.151 | 0.138 | −0.013 |
| 墙钟时间减去上述分段 | 0.631 | 0.990 | +0.359 |
| 整步 | 21.343 | 21.870 | +0.526 |

第 81、131、140 题的整步耗时分别变化 +1.57、+0.37、−0.37 ms/token。LM head 使用同一 kernel，两轮的 LM head 时间也存在波动。当前对照各运行一轮，无法把差值归因到递推 kernel。原递推继续作为默认。

[原 Q8 数据](../../benchmarks/results/q8-lm-head-original.json) · [并行 DeltaNet 数据](../../benchmarks/results/q8-gdn-single.json)
