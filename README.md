# Qwen3.5-0.8B 文本推理

在 Apple Silicon Mac 上运行 Qwen3.5-0.8B，供本机应用调用。

## 启动和停止

完成首次配置后，在项目目录运行 `make serve`。

**手动停止**时，切回启动服务的终端窗口，按 **Control + C**（`Ctrl+C`）。看到终端提示符重新出现，就可以关掉窗口。

## 接入应用

| 应用设置 | 填写内容 |
|---|---|
| 接口类型 | OpenAI 兼容 |
| Base URL | `http://127.0.0.1:8000/v1` |
| 模型名 | `qwen3.5-0.8b` |
| API Key | 本机免认证。应用必填时可写 `local`。 |

如果想确认服务是否已启动，可在另一个终端运行 `curl http://127.0.0.1:8000/health`。返回 `ready` 就可以开始调用。

<details>
<summary>首次配置与调用示例</summary>

把 Apple [metal-cpp](https://developer.apple.com/metal/cpp/) 头文件放到 `vendor/metal-cpp`，或用 `METAL_CPP` 指定目录。安装 Python 依赖后，用 `hf` CLI 下载模型并打包。已有权重时可以跳过下载和打包。

```sh
python3 -m pip install transformers tokenizers starlette uvicorn
hf download Qwen/Qwen3.5-0.8B --local-dir weights/hf35
python3 tools/pack.py weights/hf35 weights/qwen35-q8-planar-joined.bin --q8-planar-joined
make serve
```

如果依赖装在虚拟环境里，用 `make serve QWEN_PYTHON=/path/to/venv/bin/python` 启动。

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"用一句话解释统一内存"}],"max_tokens":64}'
```

例如，`make serve SERVE_ARGS="--port 8080 --weights weights/qwen35-bf16.bin"` 会改用 BF16 权重并监听 8080。

Python 应用可安装 `openai` 并把 `base_url` 指向本机。SDK 要求填写 `api_key`，可以传占位值。下例演示 SSE 流式输出，移除 `stream=True` 后可通过 `reply.choices[0].message.content` 读取完整文本。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
reply = client.chat.completions.create(
    model="qwen3.5-0.8b",
    messages=[{"role": "user", "content": "用一句话解释统一内存"}],
    max_tokens=64,
    stream=True,
)
for chunk in reply:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

每次请求传入完整的文本 `messages`。生成使用贪心解码，可显式传 `temperature=0`。默认上下文为 4096 token，默认最多生成 256 token，单次最多 1024 token。

服务一次处理一个请求，默认允许四个请求等待，队列满时返回 `429`。可用 `--queue-size` 调整。

</details>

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
