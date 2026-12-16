# Qwen3.5 Metal 推理引擎

## 模块

| 模块 | 责任 |
|---|---|
| [模型预设](../tools/models.py) | 将 API 模型名映射到分词器和打包权重。启动前用打包器的规则从检查点配置重建 96 字节文件头，拒绝不匹配的文件。 |
| [命令行入口](../src/qwen.cpp) | 解析 CLI、验证运行参数、选择模型和计算后端。 |
| [Worker 协议](../src/worker.hpp) | 处理预热、请求、取消、输出及统计，不解析模型层。 |
| [运行时](../src/runtime.hpp) | 管理分块、跨请求前缀复用、同步和异步解码、采样及性能计时。 |
| [Qwen3.5 模型](../src/models/qwen35.hpp) | 解析权重布局，规划 arena，准备位置编码，构建各层前向并定义停止条件和需要保存的状态。 |
| [公共接口](../src/core.hpp) | 共享权重视图、内存映射、算子参数和计时结构。 |
| [CPU](../src/cpu_backend.hpp) 和 [Metal](../src/metal_backend.hpp) | 根据权重视图和算子参数执行计算。CPU 提供数值参考，Metal 支持逐算子同步和合并提交。 |

### 模型和运行时的边界

0.8B 与 2B 共用 `qwen35::Model` 和 `qwen35::State`。前者持有映射和权重偏移，后者按配置和会话容量分配缓冲区。两个模型均有 24 层，隐藏宽度分别为 1,024 和 2,048，MLP 中间宽度分别为 3,584 和 6,144。图像、视频和 MTP 权重不参与文本前向。

`infer` 与 `worker_loop` 通过 C++ 模板使用模型状态。运行时调用 `prepare_positions` 和 `encode`，通过 `vocab_size`、`is_stop` 判断输出范围与结束条件，通过 `checkpoint` 取得需要复制的可变状态。采样和异步提交使用状态提供的 logits、采样临时区和 token 缓冲偏移。后端接收 `WeightView`，不依赖 Qwen 层结构。

同架构的新尺寸可复用前向与算子，仍需逐一验证形状、分片和内存上限。当前 QW35 格式只支持一个文本权重分片、最多 32 层，单个打包文件小于 4 GiB。其他架构还需要各自的打包规则、状态布局与前向实现。

## 前向实现

- 24 层中有 18 层 Gated DeltaNet 和 6 层门控全注意力。DeltaNet 先做因果深度卷积，再对 Q/K 做 L2 归一化，并保持每头的 FP32 矩阵状态。读出经过带 SiLU 门的 RMSNorm。
- 全注意力的 Q 投影把 query 和 gate 按头交错存放，计算时分别取出。每个 256 维 Q/K 头只旋转前 64 维，并沿用因果 GQA 和 KV cache。普通 RMSNorm 的倍率是 `1 + weight`。
- Metal 通过 `mmap` 和共享 buffer 复用权重页。`metal-step` 每个算子同步一次，`metal` 将每 token 的算子编码进同一个 command buffer。两种模式使用同一组 kernel。
- Q8 按每 32 个矩阵权重存放一组 int8 和一个 FP32 scale。卷积、归一化参数、DeltaNet 状态和所有累加保持 FP32。

## Prefill 与 decode

BF16、planar Q8 和 INT4 prefill 可按 1～32 个 token 分块。默认 planar Q8 在 Metal GEMM 内反量化，按 FP32 SIMD-group 矩阵累加。完整块用 32×16 输出 tile，2～8 行尾块在组内补零，其他形状保留通用路径。GDN 在块内按因果顺序更新状态。只需生成时省去中间位置的 LM head，最后一个输入 token 用于生成首个输出。

默认服务在完整块和超过 512 的多行尾块上运行分块注意力。每 64 个 KV 位置产生一组局部最大值、指数和与加权 V。对齐时使用 `attention_tile8`，8 个 query 共享一次矩阵分块，按每行的实际位置屏蔽未来 token。非对齐尾块使用按行分派的 `attention_split`。两条路径都用 `attention_merge` 重标定局部 softmax 并应用门控。单头暂存区最多容纳 4,096 组部分结果，长窗口按需拆分 query。精确因果注意力的总计算量仍随输入长度平方增长。

Decode 用单 token GEMV 和递推状态。planar Q8 对大矩阵按形状选择多行 SIMD kernel，小矩阵使用回退。P0-1 新增 `--bf16-gemv`，让对齐的大尺寸 BF16 GEMV 复用四行激活并在 SIMD 内规约。批量 decode 可把多步 greedy 生成编到同一命令缓冲，最后成批返回。

## 默认服务路径

`QW35TX03` 沿用 `QW35TX02` 的 joined planar Q8 布局，在末尾按 16 字节对齐追加从原始 BF16 嵌入独立量化的 INT4 输出矩阵。每 64 个权重占 32 字节，所有量化值之后是每组一个 FP32 scale。输入嵌入仍走 Q8。旧文件继续共享输入和输出矩阵。CPU、Metal、独立 GEMV 测试和 Transformers 验证都按文件头选择输出层。

Metal 的单 token DeltaGates 在 key 维度为 128 时用固定长度局部数组保存衰减后的状态列，维持两次顺序归约并只写回最终状态。其他维度保留通用实现。实际寄存器分配由编译器决定。

常驻 worker 对 planar Q8 开启异步解码，按配置上下文长度预留 RoPE 槽。GPU 执行当前步时 CPU 编码下一步，只有在当前步生成结果通过 EOS 和取消检查后才提交。CLI 可用 `--backend metal --q8-fast --fuse-decode --flash-decode --gpu-top-k 1 --decode-async --prefill-chunk 32 --gdn-block` 复现服务的主要优化设置。

## 跨请求状态与故障恢复

每个 worker 保留最近一条 prompt 的 token ID 和有界快照。KV 按 worker 容量固定层间距，匹配位置之前的行原地保留。卷积历史和 GDN 递推矩阵会被原地覆盖，因此在已完成的块边界复制到主机内存。优先保留首个 EOS 所在消息末尾向下取整的块边界、最后一个待重算块之前的位置，以及少量中间点。默认最多四份快照。启用缓存后，本机客户端之间可能共享匹配的前缀和命中计数，需要隔离时关闭缓存或使用独立服务进程。

每次请求用完整 token ID 比对公共前缀，恢复不超过该前缀且严格早于输入末尾的最新快照。丢弃更晚的快照，按绝对位置写入后续 KV。即使完全命中，也会重新计算最后 1～32 个 token 来生成 logits。缓存不包含 decode 中的生成结果，下一轮由聊天模板重新编码。断连时只复用已提交完成的 prefill 快照。

Python 服务给每个 worker 独占一对管道。旧请求取消后必须先读到终止行，三秒内无法排空则终止该子进程。监督任务等旧请求释放 worker 后重建进程，重启失败时退避重试，最长间隔十秒。重启会清空该 worker 的缓存，已失败的请求不会自动重放。第二个 worker 有单独的状态和队列执行槽，两个进程共享同一 GPU。

## 静态执行与状态

当前 arena 已有固定偏移、显式 KV/卷积/递推状态和权重映射。GPU 命令仍由每次前向编码，Metal 的 command buffer 和 encoder 仍按提交创建；激活 arena 还没有按生命周期全面复用。后续静态执行计划将在固定模型层序上预计算调用、形状和状态更新，使 prefill 与 decode 可独立选核，并保留 CPU 和逐算子路径。

## 一次验收

以下命令从仓库根目录运行。

先安装 `hf` CLI，以及带 Qwen3.5 支持的 Transformers、PyTorch、NumPy。Apple [metal-cpp](https://developer.apple.com/metal/cpp/) 头文件默认放在 `vendor/metal-cpp`，也可用 `METAL_CPP` 指向包含 `Metal/` 和 `Foundation/` 的目录。通过 `QWEN_PYTHON` 可指定已安装依赖的解释器。

```sh
sh tools/accept.sh
```

脚本下载官方 checkpoint 到 `weights/hf35`，构建 Metal 二进制，依次比较 BF16 和 Q8 在 CPU、逐算子 Metal、每 token 合并提交 Metal 上的全词表 logits 和贪心 token。Q8 的参考使用同一份量化权重反量化为 FP32，脚本同时报告它相对原始 BF16 的偏差。打包文件保存在 `weights/qwen35-bf16.bin` 和 `weights/qwen35-q8.bin`。

## 命令行推理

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

[优化进度](OPTIMIZATION.md) · [测量说明](BENCHMARK.md)
