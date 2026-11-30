# 017 INT4 Group 64

离线打包以每 64 个权重为一组，用最大绝对值计算对称量化比例，每组存一个 FP32 scale。矩阵按低位平面、高位平面（仅 Q6）、scale 平面顺序存放。INT4 主体存两项每字节，tied embedding/head 可选 Q4、Q6 或 Q8，并共用一张矩阵。旧 BF16 与 Q8 文件格式仍由原加载逻辑识别。

CPU reference 随取随解。Metal GEMV 向量读取权重，用 SIMD 分摊点积、在寄存器中解包并规约。基础 prefill GEMM 把当前 tile 的反量化值放入 threadgroup memory。常驻文件和运行时没有完整反量化矩阵。后续 P0-3 再进行矩阵 intrinsic 和并行 GDN 重构。

三种 head 格式通过 CPU 小模型对拍和分块/逐 token 比对。完整模型固定 11-token CPU 测试如下。

| Tied head | 文件字节 | 同量化参考最大 logits 误差 | 同量化参考 top-1 | BF16 top-1 |
|---|---:|---:|---:|---:|
| Q4 | 424,934,752 | 1.18e-4 | 11/11 | 6/11 |
| Q6 | 488,504,672 | 1.19e-4 | 11/11 | 5/11 |
| Q8 | 552,074,592 | 1.46e-4 | 11/11 | 5/11 |

短 prompt PPL 仅作冒烟诊断，不适合判定语料困惑度或回答质量。固定 24 题报告从本增量开始保存生成 ID，用于后续文本质量比对。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/verify.py --checkpoint weights/hf35 --packed-dir weights \
  --binary build/qwen-metal --backend metal --int4 --head-bits 4 \
  --prefill-chunk 32 --gdn-block \
  --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198
"$p" tools/benchmark.py --model weights/qwen35-int4-head4.bin --runtime-stats \
  --prefill-chunk 32 --gdn-block --output build/p0-int4-head4.json
```

Metal 宿主目标构建通过。当前进程无法创建设备，shader 数值、端到端性能、困惑度挑战与完整质量数据待收集。
