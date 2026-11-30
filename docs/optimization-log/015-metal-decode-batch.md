# 015 GPU greedy 与多 token Metal 提交

参考 BaseRT 公开的多 token 摊薄 CPU–GPU 同步思路。沿用现有 Metal 前向、量化权重、KV cache 与 DeltaNet 状态，加入 GPU greedy 选词和多步提交。这里的具体实现和参数由本项目定义。[BaseRT 论文](https://arxiv.org/html/2607.00501v1)

- 首 token 沿用原提交，在 prefill 后立即返回。之后主机为一组位置预填 RoPE 系数，将多次单 token 前向编码进同一个 command buffer。
- 每一步的 GPU 全词表 argmax 先做分块规约，再做最终规约。得分相同时取较小 token ID。后续 embedding 从 GPU 写入的 token 槽中读取下一 token。
- KV 与递推状态按位置依次更新。最后一批按生成上限缩短。普通生成在 EOS 截断输出。已经提交的批可以算到 EOS 之后，但额外 token 不对外输出。

`--decode-batch N` 支持 1～8，默认 1，适用于 Metal greedy generation，包括 BF16 和两个 Q8 布局。批量提交可与 `--q8-fast` 合用。批处理不提供逐步 GPU profiling 或 logits 导出。数值验证工具先在普通路径检查 logits，再对照两条路径的 greedy token 序列。Benchmark 对同一批返回的 token 记录同一个可见时间戳，TPOT 均值和 decode 吞吐仍按首末输出时间计算。ITL 反映实际批量交付的节奏，同批 token 的间隔记为零。

CPU 和 Metal 宿主程序构建通过。普通 CPU 数值回归通过。CPU 模拟验证了 BF16 分块 prefill、原版 Q8 和 planar Q8 下 2、4、8 步的 token 序列、尾批和 EOS 截断。当前会话无法创建设备，Metal shader 数值、端到端速度和批间延迟待实机验证。
