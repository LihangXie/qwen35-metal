# 003 固定 MT-Bench 性能基准

包含 24 道首轮题目，8 类各 3 道，共 1,428 个输入 token，每题固定生成 16 个 token。单请求，禁用思考，贪心生成。脚本固定题目 ID、源数据 Git revision 和 SHA-256，并记录逐题 TTFT、ITL、TPOT、端到端耗时及其分位数。

| 配置 | TTFT p50 | 平均 TPOT | 持续生成 |
|---|---:|---:|---:|
| BF16 CPU | 8,558.06 ms | 378.65 ms | 2.64 tok/s |
| BF16 Metal | 793.64 ms | 30.70 ms | 32.57 tok/s |
| Q8 Metal | 612.76 ms | 21.78 ms | 45.92 tok/s |

三组都采用逐 token prefill。每题的引擎内计时从预热后处理 prompt 开始，子进程计时另外包含初始化和预热。

[CPU 原始数据](../../benchmarks/results/mt-bench-cpu-bf16.json) · [Metal 原始数据](../../benchmarks/results/mt-bench-results.json)
