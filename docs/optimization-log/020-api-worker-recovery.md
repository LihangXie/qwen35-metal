# 020 API 请求计时、并发与故障恢复

2026-12-15，Apple M4。服务升级到 Python 3.11+，默认启用四份前缀快照。普通响应与请求了用量统计的 SSE 响应均返回 `usage.prompt_tokens_details.cached_tokens`。冷请求测试使用 `--require-cold` 检查每条结果的实际命中数。

请求日志增加输入、输出与缓存 token 数，分别记录排队时间、首 token 延迟、prefill 和 decode 吞吐及结束原因。首 token 延迟包含排队，工具调用的首段可见内容可能更晚。计算 prefill 吞吐时只计本轮新处理的 token。

默认单 worker，四个排队名额，等待超过 30 秒返回 429。可用 `--workers 2` 分开执行长短请求。子进程退出或响应超时后，监督任务等待旧请求释放管道再重启，清空该进程的缓存。已开始输出的流式请求不会重放。

双 worker 实测中，先提交 3,840 token 请求，约 200 ms 后提交 16 token 请求，均生成 12 token。长请求全程 4.58 秒，短请求 0.35 秒先完成。该测试验证请求可并发执行，两个进程仍会竞争 GPU 带宽。

```sh
QWEN_TEST_METAL=1 python3 -m unittest tools.test_worker tools.test_tool_calls
```

六项测试通过，覆盖缓存分叉与取消、排队超时、强制终止独立测试 worker 后自动恢复，以及工具调用解析。

[启动参数与日志口径](../../README.md#多轮对话与服务诊断) · [复现步骤](../../BENCHMARK.md) · [请求数据](../../benchmarks/results/prefill-m4.json)
