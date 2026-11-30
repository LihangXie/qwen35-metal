# 015 GPU greedy 与多 token Metal 提交

参考 BaseRT 公开的多 token 摊薄 CPU–GPU 同步思路。沿用现有 Metal 前向、量化权重、KV cache 与 DeltaNet 状态，加入 GPU greedy 选词和多步提交。这里的具体实现和参数由本项目定义。[BaseRT 论文](https://arxiv.org/html/2607.00501v1)

- 首 token 沿用原提交，在 prefill 后立即返回。之后主机为一组位置预填 RoPE 系数，将多次单 token 前向编码进同一个 command buffer。
- 每一步的 GPU 全词表 argmax 先做分块规约，再做最终规约。得分相同时取较小 token ID。后续 embedding 从 GPU 写入的 token 槽中读取下一 token。
- KV 与递推状态按位置依次更新。最后一批按生成上限缩短。普通生成在 EOS 截断输出。已经提交的批可以算到 EOS 之后，但额外 token 不对外输出。

`--decode-batch N` 支持 1～8，默认 1，适用于 Metal greedy generation，包括 BF16 和两个 Q8 布局。批量提交可与 `--q8-fast` 合用。批处理不提供逐步 GPU profiling 或 logits 导出。数值验证工具先在普通路径检查 logits，再对照两条路径的 greedy token 序列。Benchmark 对同一批返回的 token 记录同一个可见时间戳，TPOT 均值和 decode 吞吐仍按首末输出时间计算。ITL 反映实际批量交付的节奏，同批 token 的间隔记为零。

CPU 和 Metal 宿主程序构建通过。普通 CPU 数值回归通过。CPU 模拟验证了 BF16 分块 prefill、原版 Q8 和 planar Q8 下 2、4、8 步的 token 序列、尾批和 EOS 截断。Metal 实机计时见下方。


## M4 实机 A/B

固定 24 题，每题生成 16 token，每个配置跑一轮。首先比较原 Q8 路径和 planar Q8、MLX 式 GEMV、独立投影并发同时开启的路径。随后仅切换批量提交选项。

| Metal Q8 配置 | TTFT p50（ms） | 平均 TPOT（ms） | ITL p95（ms） | Decode（tok/s） |
|---|---:|---:|---:|---:|
| 原始 Q8 | 636.79 | 22.15 | 24.79 | 45.15 |
| planar Q8 + q8-fast | 565.06 | 20.61 | 21.53 | 48.52 |
| planar Q8 + q8-fast + batch4 | 601.54 | 20.46 | 82.93 | 48.89 |

planar 优化包相对原版每 token 节省 1.54 ms，decode 吞吐提高 7.5%。同一个优化包开 batch4 后仅再提高 0.8%，ITL p95 从 21.53 ms 升到 82.93 ms。这是按输出可见时间记录的交付间隔。现有数据无法将优化包的整体提升拆分到各个 kernel 或调度改动。

80 tok/s 对应 12.5 ms/token。最佳逐步模式还差 8.11 ms/token。

[原始 Q8](../../benchmarks/results/decode-compare-original.json) · [planar](../../benchmarks/results/decode-compare-planar.json) · [batch4](../../benchmarks/results/decode-compare-batch4.json)
