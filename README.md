# Inference Optimization Bench

十道推理优化试制题，覆盖 LLM、VLM 和 VLA 的算子、融合路径与模块。每道题提供算子定义、8 组 workload、参考实现、性能基线和对照提交。公开题包用于校准。正式 Agent 评测须独立保管留出用例和评分参考，只向被测 Agent 提供指定材料。

| 题目 | 数值或状态契约 | 已验证 |
|---|---|---|
| [01 残差加法 + RMSNorm + 动态 INT8](tasks/01_rmsnorm_int8/instruction.md) | 残差、逐 token scale 和 INT8 输出 | CPU 三类对照以及 [原生 vLLM GPU 校准](tasks/01_gpu_calibration/README.md)。融合候选有少量 INT8 码差。 |
| [02 SwiGLU](tasks/02_swiglu/instruction.md) | BF16 gate 激活后乘 up，用浮点容差检查 | CPU 三类对照，CUDA 的正确与错误解。当前 CUDA 候选与 PyTorch 基线接近。 |
| [03 分页 KV cache 写入](tasks/03_paged_kv_write/instruction.md) | 按随机物理 slot 回写，检查跳过槽和未写入槽；cache 精确比较 | CPU 三类对照，CUDA 的正确与错误解。当前候选在合计耗时上快约 1.39×。 |
| [04 Q/K RoPE](tasks/04_rope/instruction.md) | 按位置索引旋转 Q/K，覆盖重复位置和不同头数 | [CPU / CUDA](tasks/04_rope/results) |
| [05 MoE Top-4 路由](tasks/05_moe_topk/instruction.md) | 选中专家索引与归一化权重 | [CPU / CUDA](tasks/05_moe_topk/results) |
| [06 因果 Prefill Attention](tasks/06_causal_prefill/instruction.md) | 因果掩码、缩放点积和 softmax | [CPU / CUDA](tasks/06_causal_prefill/results) |
| [07 单步 GQA Decode](tasks/07_gqa_decode/instruction.md) | 连续 query head 分组共享 KV，覆盖长上下文 | [CPU / CUDA](tasks/07_gqa_decode/results) |
| [08 MoE 专家归并](tasks/08_moe_combine/instruction.md) | 专家结果按路由权重做逐 token 归并 | [CPU / CUDA](tasks/08_moe_combine/results) |
| [09 VLM 视觉 Patch Merger](tasks/09_vision_patch_merger/instruction.md) | Qwen2-VL 的 patch 归一化、空间归并和投影 | [CPU / CUDA](tasks/09_vision_patch_merger/results) |
| [10 VLA 动作与时间条件 MLP](tasks/10_action_time_mlp/instruction.md) | SmolVLA 的动作条件嵌入，覆盖不同动作块长度 | [CPU / CUDA](tasks/10_action_time_mlp/results) |

## 运行

需要 Python 3.9+ 与 PyTorch。第 02–10 题的 CPU、CUDA 验证使用 PyTorch 2.8.0+cu128，CUDA 实测设备为 RTX 3050 Ti Laptop GPU。

```bash
python -B tasks/01_rmsnorm_int8/tests/validate_cpu.py
python -B tools/validate.py
python -B tools/validate.py --cuda
python -B tools/judge.py 03_paged_kv_write --candidate tasks/03_paged_kv_write/solution/correct.py
python -B tools/judge.py 07_gqa_decode --candidate tasks/07_gqa_decode/solution/correct.py --device cuda --split dev
python -B tools/validate.py --cuda --task 07_gqa_decode --task 10_action_time_mlp
```

首题复跑原生 GPU 校准需要 Linux 上的 vLLM 0.28.0 及 Triton，见其独立说明。第 02–10 题的 GPU 结果使用同步的 PyTorch CUDA 调用计时，包含调用开销，基线为题包内的 PyTorch 实现。首题原生结果使用 CUDA Graph 和 vLLM 基线。各组加速用于同题同设备的实现对比。

各题的 `results/` 保存逐项正确性、原始计时和 reward。输入是依据上游接口构造的可复现合成 workload，覆盖不同尺寸和边缘条件。VLM 与 VLA 题校验具体模块的张量输出。上线性能与模型能力评测还需真实请求分布、目标设备和跨轮 Agent 记录。当前归档是人工对照提交的结果。
