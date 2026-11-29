# 006 Decode 分段计时

## 改动

在现有 benchmark 增加 `--profile-decode stages|ops`。采样从已经生成首 token 后开始。在每题生成 16 个 token 的测试中，采样 15 步。每步记录模型层、LM head 投影、CPU argmax 和整步墙钟时间。最终 RMSNorm 计入模型层。报告保留逐题数据及按生成 token 加权的均值。

Metal 的 `stages` 将模型层和 LM head 放入两个 command buffer，并用 GPU 起止时间分别计时。 `ops` 逐算子提交和同步，再按算子种类累计 GPU 时间。LM head 单独计时，因此模型层的 `gemv` 不含词表投影。CPU 模式用单调时钟测计算时间。

诊断模式会增加提交或采样开销。正式 TPOT 用普通 benchmark 的计时，算子归因用诊断结果。

## 复现

建议先用三条代表性输入取分段数据，再选一条展开看算子。

```sh
p="$HOME/project/macOcr/vllm-mlx/.venv/bin/python"
"$p" tools/benchmark.py --profile-decode stages --question-id 81 --question-id 131 --question-id 140 \
  --output build/decode-profile-metal-stages.json
"$p" tools/benchmark.py --profile-decode ops --question-id 81 \
  --output build/decode-profile-metal-ops.json
```

## CPU 验证

MT-Bench 第 81 题，34 个输入 token，16 个输出 token，逐算子计时覆盖后续 15 步。

| 精度 | 模型层 GEMV（ms/token） | LM head（ms/token） | CPU argmax（ms/token） |
|---|---:|---:|---:|
| BF16 | 242.66 | 118.68 | 0.129 |
| Q8 | 331.14 | 168.68 | 0.124 |

[逐算子原始数据](../../benchmarks/results/decode-profile-cpu.json)。GPU 分段实测待完成，当前会话的 Metal 后端无法创建设备。
