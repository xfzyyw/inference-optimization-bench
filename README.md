# Inference Optimization Bench

三道推理优化试制题，供验证题面、正确性、计时和 reward。每道题都有算子定义、8 组 workload、参考实现、性能基线和对照提交。仓库包含校准解，适合内部校准；正式评测应只向被测 Agent 提供题面与指定开发材料。

| 题目 | 数值或状态契约 | 已验证 |
|---|---|---|
| [01 残差加法 + RMSNorm + 动态 INT8](tasks/01_rmsnorm_int8/instruction.md) | 残差、逐 token scale 和 INT8 输出 | CPU 三类对照以及 [原生 vLLM GPU 校准](tasks/01_gpu_calibration/README.md)。融合候选有少量 INT8 码差。 |
| [02 SwiGLU](tasks/02_swiglu/instruction.md) | BF16 gate 激活后乘 up，用浮点容差检查 | CPU 三类对照，CUDA 的正确与错误解。当前 CUDA 候选与 PyTorch 基线接近。 |
| [03 分页 KV cache 写入](tasks/03_paged_kv_write/instruction.md) | 按随机物理 slot 回写，检查跳过槽和未写入槽；cache 精确比较 | CPU 三类对照，CUDA 的正确与错误解。当前候选在合计耗时上快约 1.39×。 |

## 运行

需要 Python 3.9+ 与 PyTorch。新增两题的 CPU、CUDA 验证使用 PyTorch 2.8.0+cu128，CUDA 实测设备为 RTX 3050 Ti Laptop GPU。

```bash
python -B tasks/01_rmsnorm_int8/tests/validate_cpu.py
python -B tools/validate.py
python -B tools/validate.py --cuda
python -B tools/judge.py 03_paged_kv_write --candidate tasks/03_paged_kv_write/solution/correct.py
```

首题复跑原生 GPU 校准需要 Linux 上的 vLLM 0.28.0 及 Triton，见其独立说明。后两题的 GPU 结果使用同步的 PyTorch CUDA 调用计时，包含调用开销，基线为题包内的 PyTorch 实现。首题原生结果使用 CUDA Graph 和 vLLM 基线。各组加速只用于同题同设备的实现对比。

各题的 `results/` 保存逐项正确性、原始计时和 reward。新增题的输入是基于上游接口构造的可复现试制 workload，覆盖 decode/prefill 尺寸、输入分布和边缘条件。后续要以真实请求分布和目标 GPU 校准，并用逐轮提交记录验证模型能否利用反馈改进。当前归档是人工对照提交的结果。
