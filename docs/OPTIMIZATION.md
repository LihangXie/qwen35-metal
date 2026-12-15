# 优化任务与进度

目标设备为 MacBook Air M4 16 GB。下列性能为挑战目标，验收采用同一机器和工作负载。

| 阶段 | 实现状态 | 验收 |
|---|---|---|
| P0-1 Decode GEMV | 已有原版、向量化和 planar Q8。本增量新增 BF16 多行 SIMD 路径、真实矩阵微基准和命令统计。 | GEMV ≥90 GB/s，Q8 90～105 tok/s，BF16 62～66 tok/s。实测 BF16 36.48、Q8 50.44 tok/s；head 超过 90 GB/s，整体仍低于目标。 |
| P0-2 INT4 | Group 64 CPU/Metal 路径已接通，主体 Q4，tied head 可选 Q4/Q6/Q8。 | 约 450 MB，155～185 tok/s，固定测试集质量评估，记录相对 BF16 的困惑度差值。 |
| P0-3 Prefill | 已实现 Q8 SIMD GEMM、分块因果注意力、前缀快照和按算子计时。355 token 引擎 TTFT 中位数 259.3 ms，1,369 tok/s。GDN 仍为块内顺序递推。[实测](BENCHMARK.md) | 355-token TTFT 180～260 ms，prefill 1400～2000 tok/s，核对 cache 和 GDN 状态。 |
| P1-1 GDN | 已有无融合原版和并行单步实验。状态布局、环形卷积和融合待实施。 | 用单项 GPU 耗时与端到端加速验收。 |
| P1-2 融合 | 已有 gate/up/SwiGLU 实验，未观察到明显端到端提升。 | 主要融合组合待实现，dispatch 目标 <110/token。 |
| P1-3 GPU 采样 | 批量 greedy 已有 GPU argmax 与 token feedback。 | 独立 GPU greedy、Top-K、温度和概率采样待实施。 |
| P2 | 已有共享权重、预分配 scratch 与显式状态。 | 静态命令复用、动态生命周期压缩、异步编码、快照与输入重播待实施。 |
| P3 | 前置条件是 checkpoint 的 MTP 权重与架构得到核实。 | 候选验证、接受率、KV 和 GDN 回滚以及加速比待实施。 |

## 本次 P0-1

基线提交为 `ea53840`，其后先归档三组现成的 M4 数据，再提交 P0-1 代码。核心是 `src/kernels.metal::matvec_bf16_simd`、`src/metal_backend.hpp::Metal::run`/ `submit`、`src/qwen.cpp::benchmark_gemv` 和 `tools/benchmark.py::summarize`。每组 32 个 lane 复用一批 FP32 激活计算四行 BF16 点积，读入四个连续 BF16 权重并在寄存器扩展；FP32 累加由 `simd_sum` 规约。该路径对输入宽度为 128 的倍数、输出不少于 128 行的矩阵启用，其他形状使用原 GEMV。

Q8 的 planar SIMD 分工沿用上一阶段已实测的选择。微基准支持直接量化 GEMV 与 FP32 scale，词表矩阵仍与 embedding 权重共享。

CPU 和 Metal 宿主程序构建通过，BF16、原 Q8、planar Q8 的 CPU fixture 数值回归通过。CPU 模拟验证了 BF16 多行映射与尾行，覆盖 128～3584 列，最大点积绝对误差为 3.06e-5。34-token 实际模型 CPU 冒烟跑分成功导出新 prefill 指标。用户的 Metal 实机结果已归档。GPU span、dispatch 和同步数据已记录，Instruments 硬件计数器数据暂缺。

[历史优化记录](optimization-log/README.md) · [测试口径](BENCHMARK.md)

## 本次 P0-2

离线 packer 和 CPU reference 支持 group64。Metal 的多行 SIMD GEMV 与现有 tiled GEMM 在 kernel 内解包、应用 scale 并累加。完整模型的全 Q4 文件为 424,934,752 字节。固定 11-token CPU 对拍的 logits 最大误差为 1.18e-4，贪心 top-1 为 11/11（相对于同格式反量化参考）。相对 BF16 的该样例 top-1 为 6/11，需用固定评测集测量质量。GPU 数值、速度和质量挑战目标均待验。

## Q8 Decode 分项诊断

基线提交为 `9b45628`。`src/metal_backend.hpp::Metal::open_encoder` 和 `collect_budget` 为主体 GEMV 与 LM Head 采集 GPU 时间戳。`src/qwen.cpp::DecodeProfile` 与 `tools/benchmark.py::summarize` 汇总每 token 的 Host、LM Head、主体 GEMV 和 GPU 剩余时间。测量模式保留每步一次提交及一次等待，另计计数器读取开销。基线与采样组的 GPU span、生成 token 和分项时间一起验收。详见 [运行命令和计时口径](BENCHMARK.md#q8-decode-分项计时)。

基于 `df9fcf2` 的下一次诊断增加 GDN、Full Attention、杂项与 pass 间空档，并提供逐 dispatch 采样。GEMV 和其他 shader 沿用原实现。脚本汇总三种运行的结果与采样扰动，四项新计时待 M4 实机验收。[拆分与复现](BENCHMARK.md#q8-gpu-剩余时间拆分)

## Metal RMSNorm SIMD 并行

基线为 `eddba54`。三个固定样例的逐 dispatch 采样中，RMSNorm pass 合计 7.33 ms/token，这个口径含采样导致的 pass 切分。原 kernel 每行仅一个线程，串行遍历输入并逐元素写回。现由一个 SIMD group 处理一行，按 lane 交错读取，通过 `simd_sum` 汇总 FP32 平方和，并行应用原有权重与可选 SiLU 门控。保持 dispatch 数和命令提交结构，沿用 CPU reference。规约顺序随之改变，M4 Metal logits 正确性和端到端耗时待验收。

基于 `f3ad6be` 的后续改动。当前模型的 256 维 Q/K、128 维 GDN 门控归一化和 1024 维隐藏层 RMSNorm 共用同一个 kernel。行宽和缓冲区位置满足 16 字节对齐时，改用 `float4` 访问 FP32 激活、权重和门控数据。Q/K 每 lane 处理两组，GDN 每 lane 处理一组。其他布局仍走逐元素 SIMD 实现。FP32 规约的分组随之改变，Metal 实机校验待跑。

## 单步 GPU Sampling

基线为 `e27c967`。复用 `argmax_tiles` 和 `argmax_finish`，在单步生成的同一个 command buffer 中追加两次 dispatch。每 1024 个 logits 选出 argmax，再对各 tile 的结果规约。同分时取较小的 token ID，最终写入一个共享的 `uint32_t` 槽。Top-K 路径每个 tile 保留 K 个候选，再合并成全局 Top-K 并用 Gumbel-max 采样。允许通过 `tools/verify.py --gpu-sampling` 校验 greedy 一致、Top-K 候选和同种子重放。

未插桩的 Q8 SIMD RMSNorm 24 题基线为 13.32 ms/token，GPU span 12.53 ms/token。两者相差约 0.79 ms/token。之前采样组的 1.32 ms 是 Host 总残差，其中 CPU argmax 约 0.14 ms。新版本的性能以 `--runtime-stats --gpu-top-k 1` 实机运行计量。

## Joined Q8、融合与异步

基线为 `d8dae98`。`tools/pack.py::packed_layout` 与 `Model` 增加 `QW35TX02`，让拼接矩阵共享一组连续 Q8 字节与 scale 平面。CPU 可以独立寻址每个子矩阵。实模型上，旧和新布局的 11 个位置 logits 逐字节相同。

`State::encode` 可用合并 GEMV，并调度 `residual_norm`、`attention_prep`、`attention_step`、`delta_conv_norm` 与 `delta_recur_gates`。GPU 归约顺序变化须用 M4 Metal logits 验证。旧路径继续支持长上下文 Full Attention，可与融合路径共用 KV cache。

`infer` 的异步路径交替保留在执行的 command buffer 和已经编码的后继。后继引用 GPU 产生的 token ID。Host 读取当前 token 并判断 EOS 后才提交后继。RoPE 表先写完，CPU 编码过程中不访问正在执行的共享 scratch。实机数字待测。[测试口径与命令](BENCHMARK.md#joined-q8-融合与异步提交)

用 CPU 算子模拟新调度，520 个位置的 logits 匹配，覆盖在位置 512 切回长上下文 Attention。实模型的单步调度计数为 473 → 239。模拟异步输出匹配 8/8，人工构造 EOS 时已编码的后继未提交。Metal 宿主构建通过，Metal shader 和硬件计时仍待实机校验。

## KV 分块解码实验

基线为 `861d595`。`attention_split` 按 Query head × KV 分块派发，每块处理最多 64 个位置并输出局部最大值、指数和及加权 V。 `attention_merge` 将中间量按全局最大值重缩放，合并后应用原输出门控。以 355 个上下文 token 为例，Score 和 V 累加由每层 8 个 threadgroup 改为 48 个，另有 8 个合并组。256 以下沿用原短上下文路径，512 以上的 decode 也可走分块。FP32 KV、GQA 映射和 prefill 保持原状，便于定位收益。

CPU 模拟覆盖 545 个位置，跨越 256 和 512，logits 最大绝对误差为 3.58e-7。独立数值测试覆盖不完整的最后一块和多轮合并，最长 8193 位置。Metal 宿主构建通过，shader 及性能待 M4 验证。问题 140 的基线是 77.07 tok/s 和 12.9753 ms/token。

## Planar Q8 分块 Prefill

基线为 `3cb5300`。`matmul_q8_planar` 以 16×16 输出 tile 和 32 列权重步长进行 FP32 SIMD-group 矩阵累加，兼容 joined 权重的子矩阵 scale 起点。RoPE 和卷积按块发射，GDN 每通道仍按时间顺序更新，短上下文 Attention 使用逐 Query 的因果长度。长上下文保留原注意力路径。切换到 decode 时，单 token 投影视图复用 chunk arena 内的紧凑切片。

在 33-token CPU fixture 上，32+1 分块和逐 token logits 逐位一致，随后生成的 4 个 token 全部匹配。CPU 模拟融合路径，覆盖 33、355、529 token prompt 和随后各 8 步 decode，logits 最大误差 3.58e-7。Metal 宿主构建通过，shader 数值与耗时待 M4 验证。[跑分命令](BENCHMARK.md#q8-分块-prefill)
