# Qwen3.5 Metal

在 Apple Silicon Mac 上运行 Qwen3.5 文本模型，支持 0.8B 和 2B。推理引擎使用 C++20 和 Metal，本机应用和 Agent 可以通过 OpenAI Chat Completions 接口调用，支持逐 token 流式输出。

默认模型为 0.8B，使用 Q8 主体、Q8 输入嵌入和独立的 INT4 输出层，打包权重约 **945 MiB**。在 Apple M4 上，关闭前缀缓存，输入 1,024 token 时，首段文本延迟中位数为 **0.743 秒**，随后生成速度中位数为 **99.75 tok/s**。

[快速启动](#快速启动) · [选择模型](#选择模型) · [接入其他-agent](#接入其他-agent) · [M4 性能实测](#m4-性能实测) · [项目结构](#项目结构) · [架构](docs/ARCHITECTURE.md)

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

## 选择模型

每个服务进程启动时选择一个模型。默认的 `make serve` 保持 0.8B 的文件路径和 API 名称。2B 使用单独的检查点和打包文件，两个模型都使用 Q8 主体、Q8 输入嵌入和独立的 INT4 输出头。

| MODEL 与 API 模型名 | 检查点目录 | 打包权重 |
|---|---|---|
| `qwen3.5-0.8b` | `weights/hf35` | `weights/qwen35-q8-planar-joined-head4.bin` |
| `qwen3.5-2b` | `weights/hf35-2b` | `weights/qwen35-2b-q8-planar-joined-head4.bin` |

首次使用 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 时，先按上面的首次安装说明准备依赖，再下载和打包。若已安装检查点，只需打包一次。示例使用端口 8001，便于与现有服务并行测试。

```sh
hf download Qwen/Qwen3.5-2B --local-dir weights/hf35-2b
make pack MODEL=qwen3.5-2b
make serve MODEL=qwen3.5-2b SERVE_ARGS="--port 8001"
```

```sh
curl -fsS http://127.0.0.1:8001/v1/models
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-2b","messages":[{"role":"user","content":"用一句话解释统一内存"}],"max_tokens":64}'
```

`MODEL` 对应 `tools/serve.py --model`。自定义权重或分词器路径可用 `--weights` 和 `--checkpoint` 覆盖，启动前会检查配置和权重头是否匹配。`--model-id` 可设置客户端看到的别名。请求里的 `model` 必须与该进程的 `/v1/models` 一致。

## 接入其他 Agent

适合让同一台 Mac 上的 Agent 把摘要、分类、翻译等纯文本任务交给本地模型。服务仅监听本机回环地址，拒绝带 `Origin` 的浏览器请求。远程或容器中的 `127.0.0.1` 指向它们自己的环境。

| 客户端设置 | 值 |
|---|---|
| 接口 | OpenAI Chat Completions |
| Base URL | `http://127.0.0.1:8000/v1` |
| 模型名 | `qwen3.5-0.8b` 或 `qwen3.5-2b`，可通过 `GET /v1/models` 查询 |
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

### 0.8B 与 2B 对照

Apple M4，单 worker，4,096 上下文，HTTP SSE，每次输出 64 token。每档连续测三对请求并取中位数。第一条请求缓存命中为零，第二条重复原输入，分别复用 352 和 992 个 token。生成速度取首次请求的首尾可见文本间隔。

| 模型 | 输入 token | 首次首段 | 重复首段 | 生成速度 |
|---|---:|---:|---:|---:|
| qwen3.5-0.8b | 355 | 277.0 ms | 20.3 ms | 98.95 tok/s |
| qwen3.5-0.8b | 1,024 | 764.3 ms | 29.4 ms | 93.35 tok/s |
| qwen3.5-2b | 355 | 551.1 ms | 37.1 ms | 47.10 tok/s |
| qwen3.5-2b | 1,024 | 1522.2 ms | 54.9 ms | 46.56 tok/s |

[验证方法与局限](docs/optimization-log/021-qwen35-2b.md) · [两种模型的测试数据](benchmarks/results/qwen35-sizes-m4.json)

### 0.8B 长上下文对照

2026-12-15，0.8B，Apple M4，预热后用本机 HTTP SSE 测量。新版本设置 8,192 上下文、单 worker、关闭前缀缓存。前五行各三次，取中位数。最后一行仅一次。旧版 4K 以内使用 4,096 窗口，最后一行使用 8,192 窗口。

| 输入 token | 输出 token | 旧版首段 | 当前首段 | 生成速度 | 整次请求 |
|---:|---:|---:|---:|---:|---:|
| 128 | 256 | 0.174 s | 0.093 s | 93.55 tok/s | 2.82 s |
| 355 | 256 | — | 0.269 s | 98.96 tok/s | 2.85 s |
| 1,024 | 256 | 2.506 s | 0.743 s | 99.75 tok/s | 3.30 s |
| 2,048 | 256 | 8.762 s | 1.565 s | 91.75 tok/s | 4.36 s |
| 3,840 | 256 | 28.488 s | 3.420 s | 79.94 tok/s | 6.57 s |
| 7,168 | 1,024 | 97.17 s | 8.640 s | 55.65 tok/s | 27.03 s |

生成速度按首尾非空文本片段之间的时间计算，未达到持续 100 tok/s。另开默认缓存、4,096 窗口和双 worker，串行重复同一个 3,840 token 请求，第二次命中 3,808 token，首段 **47.8 ms**。这是单次重复输入结果，修改历史或工具定义会改变命中长度。

[复现命令和算子分析](docs/BENCHMARK.md) · [新版本实测数据](benchmarks/results/prefill-m4.json) · [旧版数据](benchmarks/results/api-q8-head4-m4.json)

## 项目结构

| 目录 | 内容 |
|---|---|
| [src/](src/) | [命令行入口](src/qwen.cpp)、[运行时](src/runtime.hpp)、[Qwen3.5 前向](src/models/qwen35.hpp)、[Metal 后端](src/metal_backend.hpp)和 [GPU 算子](src/kernels.metal) |
| [tools/](tools/) | API 服务、聊天、权重打包、数值验证和性能测试入口 |
| [tests/](tests/) | 工具调用与常驻 worker 的回归测试 |
| [docs/](docs/) | 架构、性能测试方法、优化进度、[逐步实现记录](docs/optimization-log/README.md)和[第三方来源](docs/THIRD_PARTY.md) |
| [benchmarks/results/](benchmarks/results/) | 随代码保存的基准测试数据 |

本机权重放在 `weights/`，构建产物和临时测试结果放在 `build/`，可选的 metal-cpp 头文件放在 `vendor/`。这三个目录均不纳入 Git。

## 开发与验证

从仓库根目录运行。可用 `QWEN_PYTHON=/path/to/venv/bin/python` 指定解释器。

| 命令 | 用途 |
|---|---|
| `make` | 构建 CPU 版本 |
| `make metal` | 构建 Metal 版本 |
| `make pack` | 打包所选模型的本地检查点 |
| `make serve` | 构建并启动本地 API |
| `make test` | 运行普通测试，默认跳过 Metal 集成测试 |
| `make test-metal` | 运行全部测试，需要 Apple GPU 和所选模型的打包权重 |

[命令行推理](docs/ARCHITECTURE.md#命令行推理) · [数值验收](docs/ARCHITECTURE.md#一次验收) · [性能测试](docs/BENCHMARK.md) · [优化进度](docs/OPTIMIZATION.md)
