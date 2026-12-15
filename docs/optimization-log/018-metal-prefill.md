# 018 Metal 分块注意力、Q8 GEMM 与 prefill 计时

2026-12-15，Apple M4，Qwen3.5-0.8B，Q8 joined 主体与独立 INT4 输出头。以 `f866b21` 为改动前的源码基线。

旧版超过 512 个位置后，逐个 query 提交 Scores、Softmax 和 Context。现在对齐块用 8 个 query 共享 64 个 KV 位置，逐行应用因果遮罩，再归并各块的 softmax 结果。非对齐尾块保留逐行分块路径。Q8 GEMM 新增 32×16 输出分块和 2～8 行尾块内核。

| 输入 token | 旧版 SSE 首段 | 新版 SSE 首段 |
|---:|---:|---:|
| 1,024 | 2.506 s | 0.743 s |
| 2,048 | 8.762 s | 1.565 s |
| 3,840 | 28.488 s | 3.420 s |
| 7,168 | 97.17 s | 8.640 s |

新版用 8,192 窗口，单 worker，所有请求缓存命中为零。旧版前三档窗口为 4,096。前三档取三次中位数，最后一档满窗口测一次。四组随机输入共 2,013 个位置，全词表 logits 最大绝对误差 3.41e-5，贪心 token 全部一致。

MT-Bench 140 的 355 token 输入，三次引擎 TTFT 中位数 259.3 ms，prefill 中位数 1,369 tok/s。单独开启 `--profile-prefill` 后，GPU 区间 364.93 ms，其中 GEMM 占 247.44 ms。逐算子采样引入额外开销，吞吐以关闭采样时为准。

[旧版请求记录](../../benchmarks/results/api-q8-head4-m4.json) · [新版 cold、cli 和 profile 数据](../../benchmarks/results/prefill-m4.json)
