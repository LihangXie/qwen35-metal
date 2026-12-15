# 性能基线与测量

## M4 分块 prefill 与前缀缓存（2026-12-15）

[性能表](../README.md#m4-性能实测) · [测试记录](../benchmarks/results/prefill-m4.json)。新旧服务均用相同的果园建议任务，计时从发送 HTTP 请求到首个非空 SSE 文本片段。新版本冷请求统一使用 8,192 窗口，预热一次，显式要求所有测量行的缓存命中为零。旧版前四档的服务窗口为 4,096。不同批次会受 GPU 负载影响。

服务端执行 `make serve SERVE_ARGS="--context 8192 --prefix-cache-slots 0"`，在另一终端运行以下命令。

```sh
python3 tools/benchmark_api.py --require-cold --lengths 128 355 1024 2048 3840 \
  --repeat 3 --tokens 256 --output build/api-cold.json
python3 tools/benchmark_api.py --require-cold --lengths 7168 --repeat 1 --tokens 1024 \
  --output build/api-full.json
```

### 命中与并发

另用 `make serve SERVE_ARGS="--workers 2"`，上下文 4,096，每档连续发两个相同请求，输出 32 token。切换长度前插入一条无关的短输入清空可复用前缀。每组仅测一对，表内各对的输出 SHA-256 一致。单独复测某档可用 `python3 tools/benchmark_api.py --lengths 3840 --tokens 32 --repeat 2 --output build/repeat.json`。脚本会先发送 128 token 预热请求，查看每行的 cached 值判断实际命中。

| 输入 | 第一次首段（ms） | 第二次首段（ms） | 复用 token |
|---:|---:|---:|---:|
| 355 | 275.6 | 21.6 | 352 |
| 1024 | 870.7 | 32.4 | 992 |
| 2048 | 2154.8 | 38.9 | 2016 |
| 3840 | 4035.3 | 47.8 | 3808 |

固定 system 和 read 工具定义，改变用户问题，第二条输入命中 704/728 token。另一次并发测试先提交 3,840 token 的请求，约 200 ms 后提交 16 token 的请求，均输出 12 token。短请求全程 350 ms，长请求 4.58 s。双进程允许短请求先完成，也会竞争 GPU 资源。

### 355 token 的算子计时

MT-Bench 140，常驻权重预热后的引擎时间，不含分词和 HTTP。安装测试依赖并构建后运行以下命令。

```sh
python3 tools/benchmark.py --model weights/qwen35-q8-planar-joined-head4.bin \
  --question-id 140 --prefill-chunk 32 --gdn-block --q8-fast --gpu-top-k 1 \
  --fuse-decode --flash-decode --decode-async --runtime-stats \
  --repeat 3 --output build/short.json
```

无算子采样的三次 TTFT 分别为 259.3、258.0、309.0 ms，prefill 中位数 1,369 tok/s。每次 prefill 共 12 个 command buffer、5,825 次 dispatch。把最后一行改为 `--profile-prefill --output build/profile.json` 即可采样。二进制需要 `--backend metal --benchmark`，在 stderr 输出 `PREFILL_PROFILE`。报告的 `requests[].prefill_profile.ops` 按算子提供调用数和总毫秒数，`summary.prefill_profile` 按输入 token 汇总。

一次采样记录到 GPU 区间 364.93 ms，其中 Q8 GEMM 247.44 ms、GDN 组 23.72 ms（含 delta_block 15.72 ms）、全注意力组 9.84 ms、输出头 2.05 ms。投影统一归入 GEMM。采样把算子拆成独立 compute pass，增加了编码和同步开销，62.62 ms 的 pass 间隙不能直接当作正常运行的调度成本。

### 数值与服务回归

对照旧版引擎和相同的 Q8 + INT4 Head 权重，NumPy `default_rng(33)` 为每组生成 [0, 60000) 随机 ID。32 行块测 355、513、584 个位置，31 行块测 561 个位置。逐位置比较全词表 logits，2,013 个位置贪心选择一致，最大绝对误差 3.41e-5。这项检查只比较本次内核改动，不衡量量化对任务质量的影响。

```sh
QWEN_TEST_METAL=1 python3 -m unittest tests.test_worker tests.test_tool_calls
```

集成测试使用独立子进程，检查前缀分叉、输出长度变化、取消和恢复、排队超时、进程崩溃自动重启。需要本机 Metal 和默认权重。

## 旧版 M4 HTTP 服务基线（2026-12-15）

Qwen3.5-0.8B，Q8 joined 主体与输入嵌入，独立 Group64 INT4 输出，单线程 DeltaGates 局部状态列，异步逐 token 解码。通过本机 HTTP SSE 发请求，测量到第一个非空文本片段的延迟。Decode 速度用输出 token 数减一除以首尾非空文本片段之间的时间。每个长度三次，每次 256 个输出 token，预热一次，正序、逆序、正序交替。所有输出均达到长度上限，每个输出 token 对应一个非空片段，同一输入的输出哈希一致。

| 输入 token | 首段延迟中位数 | Decode 中位数（tok/s） | 最低～最高 | 整次请求中位数 |
|---:|---:|---:|---:|---:|
| 128 | 0.174 s | 92.36 | 92.10～93.63 | 2.94 s |
| 1024 | 2.506 s | 94.88 | 94.58～95.58 | 5.20 s |
| 2048 | 8.762 s | 86.73 | 86.15～87.07 | 11.69 s |
| 3840 | 28.488 s | 74.93 | 73.06～79.82 | 31.87 s |

默认窗口 4096。第三轮长输入期间还做了断连恢复测试，服务串行处理，首段延迟包含可能的排队时间。输入为重复的英文果园背景和列举建议的指令，仅用于吞吐测试。生成速度不包含输入处理，短 prompt 的 CLI 单次成绩不能代表长上下文服务。服务启动后在另一终端执行以下命令。

```sh
python3 tools/benchmark_api.py --output build/api-4k.json
```

另用 `make serve SERVE_ARGS="--context 8192"` 临时扩大窗口，执行一次 `python3 tools/benchmark_api.py --lengths 7168 --tokens 1024 --repeat 1 --output build/api-8k.json`。首段延迟 97.17 s，全程 116.11 s，Decode 54.01 tok/s。按连续 256 个输出 token 分四段，分别为 56.46、54.48、53.95、51.40 tok/s。这是单次满窗测试。两组 [请求记录](../benchmarks/results/api-q8-head4-m4.json) 包含逐片段的到达时间，单位为毫秒。

混合权重数值验收可使用以下命令。参考模型分别反量化输入嵌入和输出投影。

```sh
python3 tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal --backend metal \
  --q8-planar-joined --int4-head --q8-fast --fuse-decode --flash-decode --decode-async \
  --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198
```

## 已有 M4 实测

| 路径 | Decode | 平均 TPOT | 说明 |
|---|---:|---:|---|
| BF16 Metal chunk32 + GDN block | 33.44 tok/s | 29.91 ms | 24 题历史基线；355 token 题 TTFT 1361.11 ms。 |
| 原版 Q8 Metal | 45.15 tok/s | 22.15 ms | 与以下两组同批次、24 题。 |
| planar Q8 + q8-fast | 48.52 tok/s | 20.61 ms | ITL p95 21.53 ms。 |
| planar Q8 + q8-fast + batch4 | 48.89 tok/s | 20.46 ms | ITL p95 82.93 ms，token 按批交付。 |
| llama.cpp Q8_0 | 87.2～87.5 tok/s | 约 11.45 ms | 同机 34/188/355 深度、15 步，合成输入且省略采样。 |

独立诊断中，BF16 的 355 token TTFT 为 1347.86 ms。据此换算的约 263 token/s 是 prompt 长度除以 TTFT，包含首 token 路径。新报告单独记录 `prefill_to_logits_ms`，它从计时开始到 prefill 最后一块的 logits 就绪，不含 CPU 采样。

接收同样问题 ID、模型格式、prompt、生成长度和软硬件设置后再比较。当前固定任务集默认每题 16 个输出，首 token 后的 TPOT 单独统计。聚合 runtime 指标按 prefill 输入数及 decode 的首 token 以后输出数归一化。GPU span 来自 command buffer 时间戳，与 CPU 等待时间可能重叠。有时间戳缺失时，汇总不报告 GPU 毫秒数。

[BF16 历史数据](../benchmarks/results/mt-bench-bf16-gdn-block.json) · [BF16 355-token 诊断](../benchmarks/results/decode-profile-bf16-gdn-stages.json) · [Q8 对照](../benchmarks/results/decode-compare-planar.json) · [llama.cpp 结果](../benchmarks/results/llama-bench-qwen35-q8-q4.json)

## P0-1 复现

先固定权重与数值验收，再测词表、MLP gate 和 MLP down 三种实际矩阵形状。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal --backend metal \
  --bf16-gemv --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198

for matrix in head gate down; do
  build/qwen-metal weights/qwen35-bf16.bin --backend metal --gemv-bench "$matrix"
  build/qwen-metal weights/qwen35-bf16.bin --backend metal --gemv-bench "$matrix" --bf16-gemv
  build/qwen-metal weights/qwen35-q8.bin --backend metal --gemv-bench "$matrix"
  build/qwen-metal weights/qwen35-q8-planar.bin --backend metal --gemv-bench "$matrix" --q8-fast
done

"$p" tools/benchmark.py --runtime-stats --model weights/qwen35-bf16.bin \
  --prefill-chunk 32 --gdn-block --output build/p0-bf16-original.json
"$p" tools/benchmark.py --runtime-stats --model weights/qwen35-bf16.bin \
  --prefill-chunk 32 --gdn-block --bf16-gemv --output build/p0-bf16-simd.json
"$p" tools/benchmark.py --runtime-stats --model weights/qwen35-q8-planar.bin \
  --q8-fast --output build/p0-q8-planar.json
```

微基准预热三次，每次测量单个 GEMV 的 GPU command-buffer span。报告的 GB/s 是矩阵权重及量化 scale 的逻辑字节除以 GPU span，可能包含缓存命中。DRAM 带宽、GPU 利用率和 kernel 空白时间从 Instruments 的 GPU counters 和 Metal System Trace 获取。记录测试机电源、温度与 GPU 频率，并说明会话是否已有编译缓存。用 `process_ms` 对照引擎内部时间，区分进程启动与测量区间；当前 JSON 的引擎计时从预热后开始。

每轮记录前后 Git commit、平台、原始 JSON、准确模式、命令和 dispatch 数、同步数、CPU 编码、GPU 时间、内存峰值和数值误差。GPU Counters 与 `powermetrics` 的频率、热稳定性采集作为同轮附件。P0-1 新路径 GPU 数据待补。

[Apple GPU 带宽计数器](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth) · [GPU 性能计数器](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)

[CPU 冒烟原始记录](../benchmarks/results/p0-cpu-smoke.json)只用于校验报告的 prefill 口径与输出格式。

## P0-1 M4 实测

固定 24 题，每题生成 16 token。BF16 两组都使用 chunk32 和 GDN block。Q8 planar 使用 `--q8-fast`。

| 配置 | Decode（tok/s） | TPOT（ms） | Dispatch/token | Barrier/token | CPU 编码（ms/token） | GPU span（ms/token） |
|---|---:|---:|---:|---:|---:|---:|
| BF16 原版 | 34.23 | 29.21 | 471 | 471 | 0.049 | 28.60 |
| BF16 多行 SIMD | 36.48 | 27.41 | 471 | 471 | 0.051 | 26.78 |
| Q8 planar | 50.44 | 19.83 | 471 | 381 | 0.087 | 19.11 |

| 实际矩阵 | BF16 原版 GB/s | BF16 SIMD GB/s | Q8 原版 GB/s | Q8 planar GB/s |
|---|---:|---:|---:|---:|
| Head | 89.46 | 92.26 | 89.67 | 96.81 |
| Gate | 75.75 | 85.64 | 58.71 | 48.13 |
| Down | 38.76 | 59.91 | 19.04 | 53.94 |

BF16 SIMD 端到端吞吐提高 6.6%。Head 达到 90 GB/s 的形状级目标。Q8 planar 在 down 显著改善，gate 的耗时反而增加约 22%。这组单算子数据进一步支持按形状比较 kernel。CPU 编码不到 0.1 ms/token，GPU span 占大部分整步时间。两种模式都有 471 次 dispatch，全部显式 barrier 与实际 GPU 空档的关系仍需 trace。

原始 `p0-gemv-*.json` 与端到端 `p0-*.json` 保存在 [benchmarks/results](../benchmarks/results/)。

## Q8 Decode 分项计时

现有 Q8 planar 24 题报告的 TPOT 是 19.8269 ms，GPU command-buffer span 是 19.1066 ms，两者相差 0.7203 ms/token。这个差值包含 CPU 采样、编码、提交及同步等 GPU span 外开销。独立 LM Head 微基准为 2.955 ms，其运行条件与完整 decode 有差异。

用同一权重和 24 题重跑基线与采样组。每步保持一个 command buffer 和一次等待。采样组在主体 GEMV、LM Head 和其余算子的切换处划分 compute pass，用 Metal GPU 时间戳量出 GEMV 和 head 的区间。先比较两组 GPU span 和生成 token，再解释分项结果。增加的 pass 边界可能改变 GPU 调度，差异应和分项数据一起记录。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
model=weights/qwen35-q8-planar.bin
"$p" tools/benchmark.py --model "$model" --q8-fast --runtime-stats \
  --output build/q8-budget-base.json &&
"$p" tools/benchmark.py --model "$model" --q8-fast --runtime-stats \
  --profile-decode budget --output build/q8-budget-sampled.json &&
jq -es '
  (.[0].groups[0]) as $base | (.[1].groups[0]) as $sample |
  if [$base.requests[].generated_ids] != [$sample.requests[].generated_ids] then
    error("generated tokens differ")
  else
    {
      baseline_tpot_ms: $base.summary.tpot_ms.mean,
      baseline_gpu_ms: $base.summary.runtime.decode.gpu_ms,
      sampled: $sample.summary.decode_profile.ms_per_token
    }
  end
' build/q8-budget-base.json build/q8-budget-sampled.json
```

结果单位为 ms/token，分母是首 token 后的 360 步。采样组的 `host_ms` 为单步墙钟减 GPU span，墙钟到 CPU argmax 结束为止。 `gpu_other_ms` 为 GPU span 减去 `lm_head_ms` 和 `body_gemv_ms`，包含 GDN、Attention、Norm、RoPE、Add、Embedding 和未计入 GEMV/head pass 的 GPU 空档。GEMV/head pass 内的空档计入各自区间。读取计数器的开销单列为 `counter_read_ms`，发生在 `wall_ms` 计时结束后，因此采样组以 `wall_ms` 为整步口径。

[Metal GPU 计数器采样边界](https://developer.apple.com/documentation/metal/mtlcountersamplingpoint) · [GPU 时间戳换算](https://developer.apple.com/documentation/metal/converting-gpu-timestamps-into-cpu-time)

## Q8 GPU 剩余时间拆分

M4 上的 24 题 `budget` 运行覆盖 360 个 decode 步，平均 GPU span 20.8401 ms/token。Head 3.1055 ms、主体 GEMV 6.7039 ms、GPU 剩余 11.0307 ms。Host 为 1.3222 ms，其中 CPU argmax 0.1373 ms。原跑 GPU span 为 19.1066 ms，采样运行比原跑多 1.7335 ms。

```sh
QWEN_PYTHON="$HOME/project/macOcr/vllm-mlx/.venv/bin/python" sh tools/decode_breakdown.sh
```

脚本以 34、188、355 输入 token 三道固定问题跑无采样、按桶采样和逐 kernel 采样，每组 45 步。每步一个 command buffer、一次等待。生成 token 必须一致。原始 JSON 写入 `build/q8-other-{base,detail,kernels}.json`。

| 字段 | 范围 |
|---|---|
| `gdn_ms` | 18 层的 Conv1D（含 SiLU）、衰减与门控、Delta Rule 与状态更新 |
| `full_attention_ms` | 6 层的 Q 与门控切分、KV 写入、Score、Softmax、Context、输出门控 |
| `misc_ms` | Embedding、所有 RMSNorm 和 L2 Norm、RoPE、SwiGLU、Add |
| `between_pass_ms` | 当前运行的 GPU span 减去 GEMV、Head 和三个桶的 GPU pass span |

`budget-detail` 合并连续同类 dispatch。桶内短空档计入该桶。`budget-kernels` 为每个 dispatch 建一个计时 pass，`ops` 中记录各 kernel 名称的累计 pass 时间。这会改变原命令流的重叠和 encoder 切换成本，因此 `between_pass_ms` 是采样运行里的未覆盖时间。判断原版的真实 kernel Gap 时，在原版命令流的 GPU 时间线上把同一 command buffer 内各 kernel 的 GPU 执行区间取并集，再从该 command buffer 的 GPU span 中扣除。如果 trace 只有 encoder 边界，只能得到 encoder 级 Gap。定位热点时一并看脚本输出的 `gpu_delta_vs_baseline_ms`。

[Apple GPU 时间线及重叠](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-a-visual-timeline)

## Joined Q8 融合与异步提交

基线 `d8dae98` 在固定 24 题、每题输出 16 token 时达到 84.84 tok/s，TPOT 11.7866 ms，GPU span 11.3868 ms，GPU span 外的墙钟时间约 0.3999 ms/token。Decode 每步 473 个 dispatch，一个 command buffer，一次等待。基线编码及提交耗时为 0.1130 ms/token。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --binary build/qwen-metal \
  --backend metal --q8-planar-joined --q8-fast --fuse-decode --decode-async \
  --packed-dir weights --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198 &&
"$p" tools/benchmark.py --model weights/qwen35-q8-planar-joined.bin \
  --q8-fast --fuse-decode --gpu-top-k 1 --decode-async --runtime-stats \
  --output build/q8-joined-fused-async.json
```

静态计算中，同输入投影减少 90 次 dispatch，ResidualNorm 减少 48 次，GDN 减少 36 次，短上下文 Full Attention 减少 60 次。固定题集范围内预计总数从 473 降至 239，需用 runtime stats 核对。异步路径会提前生成 decode 位置的 RoPE 表，避免 GPU 执行时 CPU 写共享 scratch。保持每步一次提交和一次完成等待，单独记录 GPU span、编码时间和墙钟时间。等待指标只统计真正等待的时长，采样口径和串行版本的重叠区间不同。

[SIMD RMSNorm 基准](../benchmarks/results/q8-rmsnorm-simd.json) · [float4 + GPU greedy 基准](../benchmarks/results/q8-gpu-sampling.json)

## Q8 分块 Prefill

MT-Bench 题 140 的 355-token prompt，原逐 token prefill 三次中位 TTFT 为 3417.15 ms，prefill 中位 103.89 tok/s，Flash-Decoding 平均 85.64 tok/s。原路径每次 355 次 prefill 提交。使用 32-token chunk 时，预期有 11 个完整块和一个 3-token 尾块，共 12 次提交。沿用相同权重、生成设置和题号。

```sh
"$HOME/project/macOcr/vllm-mlx/.venv/bin/python" tools/benchmark.py \
  --model weights/qwen35-q8-planar-joined.bin \
  --prefill-chunk 32 --gdn-block --q8-fast --fuse-decode --flash-decode \
  --gpu-top-k 1 --decode-async --runtime-stats --question-id 140 --repeat 3 \
  --output build/q8-prefill-chunk32-355.json
```

同时比较首 token 延迟、prefill 吞吐、decode 吞吐和完整生成 token ID。该计时从引擎预热后开始，prefill 与 decode 共用同一请求状态。
