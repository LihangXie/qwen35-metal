# Qwen3.5-0.8B Metal

在 Apple Silicon Mac 上运行 Qwen3.5-0.8B 文本模型。推理引擎使用 C++20 和 Metal，本机应用和 Agent 可以通过 OpenAI Chat Completions 接口调用，支持逐 token 流式输出。

默认使用 Q8 主体、Q8 输入嵌入和独立的 INT4 输出层，打包权重约 **945 MiB**。在 Apple M4 上，关闭前缀缓存，输入 1,024 token 时，首段文本延迟中位数为 **0.743 秒**，随后生成速度中位数为 **99.75 tok/s**。

[快速启动](#快速启动) · [接入其他-agent](#接入其他-agent) · [M4 性能实测](#m4-性能实测) · [架构](ARCHITECTURE.md)

## 快速启动

已完成配置时，在仓库根目录运行 `make serve`。保持终端运行，按 `Ctrl+C` 停止。依赖装在其他虚拟环境时，使用 `make serve QWEN_PYTHON=/path/to/venv/bin/python`。

<details>
<summary>首次安装与旧版升级</summary>

需要 macOS、Apple Silicon、支持 C++20 的 Xcode 命令行工具和 Python 3.11+。将 Apple [metal-cpp](https://developer.apple.com/metal/cpp/) 头文件放到 `vendor/metal-cpp`，或用 `METAL_CPP` 指向包含 `Foundation/` 和 `Metal/` 的目录。Make 也能使用 `QWEN_PYTHON` 环境中 MLX 自带的头文件。

在虚拟环境中执行以下命令。已有 `weights/hf35` 官方 checkpoint 时可跳过下载。

```sh
python3 -m pip install numpy transformers tokenizers starlette uvicorn huggingface_hub "jsonschema>=4.18"
hf download Qwen/Qwen3.5-0.8B --local-dir weights/hf35
python3 tools/pack.py weights/hf35 weights/qwen35-q8-planar-joined-head4.bin --q8-planar-joined --int4-head
make serve
```

从旧版升级时，需要用上面的打包命令生成新文件。输入嵌入与输出层分别量化，默认权重文件比共享 Q8 矩阵多约 136 MiB，生成结果也可能变化。要继续使用已有全 Q8 权重，运行以下命令。

```sh
make serve SERVE_ARGS="--weights weights/qwen35-q8-planar-joined.bin"
```

两种 planar Q8 配置都启用异步编码和单 token 融合解码。也可以用 `make serve SERVE_ARGS="--port 8080 --weights weights/qwen35-bf16.bin"` 选择已有 BF16 权重和其他端口。

</details>

在另一个终端检查服务状态。看到 `"status":"ready"` 后即可发送请求。

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"用一句话解释统一内存"}],"temperature":0,"max_tokens":64}'
```

## 接入其他 Agent

适合让同一台 Mac 上的 Agent 把摘要、分类、翻译等纯文本任务交给本地模型。服务仅监听本机回环地址，拒绝带 `Origin` 的浏览器请求。远程或容器中的 `127.0.0.1` 指向它们自己的环境。

| 客户端设置 | 值 |
|---|---|
| 接口 | OpenAI Chat Completions |
| Base URL | `http://127.0.0.1:8000/v1` |
| 模型名 | `qwen3.5-0.8b`，可通过 `GET /v1/models` 查询 |
| API Key | 本机免认证，必填时写 `local` |
| 采样 | 贪心解码，省略采样参数或使用 `temperature=0`、`top_p=1`、`n=1` |
| 输出 | 默认 256 token，单次最多 1,024，支持 `stream=true` |

### 工具调用

支持 OpenAI Chat Completions 的 `tools` 函数定义、`tool_choice="auto"` 或 `"none"`。每次传入完整对话，消息内容为文本。暂不支持强制指定函数、`response_format` 和 `stop`。

1. 在 `tools` 里声明函数名、说明和 JSON Schema 参数。工具定义也占用上下文，建议只提供当前任务需要的工具。
2. 服务会在模型生成完整调用并通过参数校验后返回 `finish_reason="tool_calls"`。普通响应读取 `message.tool_calls`，SSE 读取 `delta.tool_calls`。调用不完整、工具名未知或参数校验失败时保留原文。
3. 客户端按自己的权限策略执行工具。将原始 assistant 消息和每条 `{"role":"tool","tool_call_id":"对应的调用 ID","content":"结果文本"}` 追加到对话后再次请求。服务本身不执行工具。

0.8B 模型可能选错工具或重复调用。对写文件和执行命令等操作应保留客户端审批。只需文本时省略 `tools`。

### Python 调用示例

在 Agent 的 Python 环境中安装 `openai`，给本地模型单独创建客户端，保留 Agent 原有的主模型设置。

```python
from openai import OpenAI

local = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", timeout=180)
reply = local.chat.completions.create(
    model="qwen3.5-0.8b",
    messages=[
        {"role": "system", "content": "用一句中文概括用户提供的文本。"},
        {"role": "user", "content": "推理服务已启动，健康检查通过，正在等待第一个请求。"},
    ],
    temperature=0,
    max_tokens=64,
)
print(reply.choices[0].message.content)
```

如需流式输出，给上面的 `create` 添加 `stream=True`，并将最后一行替换为以下循环。

```python
for chunk in reply:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

默认上下文为 4,096 token，包含聊天模板、全部历史和预留输出。超出时会返回 `context_length_exceeded`。可缩短历史或减小 `max_tokens`。

### 多轮对话与服务诊断

- 默认启用前缀复用。保持 system、工具定义及历史消息的顺序和内容稳定。普通响应或开启 `stream_options.include_usage` 的流式响应可查看 `usage.prompt_tokens_details.cached_tokens`。每个 worker 默认保留四份快照，只跟踪最近一条输入。需要隔离本机客户端或测冷请求时设置 `--prefix-cache-slots 0`。
- 默认单 worker，最多四个等待请求。队列满或等待超过 30 秒返回 HTTP 429。可用 `--queue-size` 和 `--queue-timeout` 调整。长短请求并发时可用 `make serve SERVE_ARGS="--workers 2"`，会额外占用内存并共享 GPU 带宽。
- 子进程退出或连续 120 秒没有 worker 响应时自动重启，可用 `--worker-timeout` 调整秒数。检查 `/health` 的 `workers_ready`。全部不可用时返回 HTTP 503。已启动的 SSE 会发送错误事件，服务不会重放请求。
- 请求日志包含 `input_tokens`、`cached_tokens`、`output_tokens`、`queue_ms`、`ttft_ms`、`prefill_ms`、`prefill_tok_s`、`decode_tok_s`、`finish_reason`。TTFT 从请求到达算到服务收到首个生成 token，含排队。prefill 速度仅计未缓存输入，时间含状态恢复和首 token 采样。decode 按首尾 token 间隔计算，包含传输背压。首段可见文本可能更晚，尤其是工具调用。

## M4 性能实测

2026-12-15，Apple M4，预热后用本机 HTTP SSE 测量。新版本设置 8,192 上下文、单 worker、关闭前缀缓存。前五行各三次，取中位数。最后一行仅一次。旧版 4K 以内使用 4,096 窗口，最后一行使用 8,192 窗口。

| 输入 token | 输出 token | 旧版首段 | 当前首段 | 生成速度 | 整次请求 |
|---:|---:|---:|---:|---:|---:|
| 128 | 256 | 0.174 s | 0.093 s | 93.55 tok/s | 2.82 s |
| 355 | 256 | — | 0.269 s | 98.96 tok/s | 2.85 s |
| 1,024 | 256 | 2.506 s | 0.743 s | 99.75 tok/s | 3.30 s |
| 2,048 | 256 | 8.762 s | 1.565 s | 91.75 tok/s | 4.36 s |
| 3,840 | 256 | 28.488 s | 3.420 s | 79.94 tok/s | 6.57 s |
| 7,168 | 1,024 | 97.17 s | 8.640 s | 55.65 tok/s | 27.03 s |

生成速度按首尾非空文本片段之间的时间计算，未达到持续 100 tok/s。另开默认缓存、4,096 窗口和双 worker，串行重复同一个 3,840 token 请求，第二次命中 3,808 token，首段 **47.8 ms**。这是单次重复输入结果，修改历史或工具定义会改变命中长度。

[复现命令和算子分析](BENCHMARK.md) · [新版本实测数据](benchmarks/results/prefill-m4.json) · [旧版数据](benchmarks/results/api-q8-head4-m4.json)

<details>
<summary>命令行、验收与引擎实现</summary>

纯 C++20 CPU 和 metal-cpp 实现，单序列、逐 token 前向。Python 负责权重打包、分词和 Transformers 数值对照。文本前向使用官方 checkpoint 的语言模型权重，覆盖 Gated DeltaNet 和门控全注意力。

## 一次验收

先安装 `hf` CLI，以及带 Qwen3.5 支持的 Transformers、PyTorch、NumPy。Apple [metal-cpp](https://developer.apple.com/metal/cpp/) 头文件默认放在 `vendor/metal-cpp`，也可用 `METAL_CPP` 指向包含 `Metal/` 和 `Foundation/` 的目录。通过 `QWEN_PYTHON` 可指定已安装依赖的解释器。

```sh
sh tools/accept.sh
```

脚本下载官方 checkpoint 到 `weights/hf35`，构建 Metal 二进制，依次比较 BF16 和 Q8 在 CPU、逐算子 Metal、每 token 合并提交 Metal 上的全词表 logits 和贪心 token。Q8 的参考使用同一份量化权重反量化为 FP32，脚本同时报告它相对原始 BF16 的偏差。打包文件保存在 `weights/qwen35-bf16.bin` 和 `weights/qwen35-q8.bin`。

## 使用

```sh
make
python3 tools/pack.py weights/hf35 weights/qwen35-bf16.bin
python3 tools/chat.py weights/hf35 weights/qwen35-bf16.bin '用一句话解释统一内存'
python3 tools/chat.py weights/hf35 weights/qwen35-q8.bin '用一句话解释统一内存' --backend metal
```

C++ 也可以直接接收 token ID。加 `--logits FILE` 可导出每个实际前向位置的全词表 FP32 logits。

```sh
./build/qwen weights/qwen35-bf16.bin --generate 8 9707
python3 tools/verify.py --both
```

## 前向实现

- 24 层中有 18 层 Gated DeltaNet 和 6 层门控全注意力。DeltaNet 先做因果深度卷积，再对 Q/K 做 L2 归一化，并保持每头的 FP32 矩阵状态。读出经过带 SiLU 门的 RMSNorm。
- 全注意力的 Q 投影把 query 和 gate 按头交错存放，计算时分别取出。每个 256 维 Q/K 头只旋转前 64 维，并沿用因果 GQA 和 KV cache。普通 RMSNorm 的倍率是 `1 + weight`。
- Metal 通过 `mmap` 和共享 buffer 复用权重页。`metal-step` 每个算子同步一次，`metal` 将每 token 的算子编码进同一个 command buffer。两种模式使用同一组 kernel。
- Q8 按每 32 个矩阵权重存放一组 int8 和一个 FP32 scale。卷积、归一化参数、DeltaNet 状态和所有累加保持 FP32。

</details>

## 进一步阅读

- [引擎架构](ARCHITECTURE.md)
- [性能测试与复现命令](BENCHMARK.md)
- [优化进度](OPTIMIZATION.md)与[逐步实现记录](docs/optimization-log/README.md)
