# MoE Top-4 路由与归一化

`run(logits)` 输入 FP32 [T,E]，E≥4，行内有限且互异，幅度不超过 80。返回 `(weights, ids)`，两者均为 [T,4]，按 logit 降序。ids 为 INT64，weights 为四个入选 logit 的 FP32 softmax。本题采用固定 Top-4，无路由偏置、专家分组或负载调度。

实现 `run`，按上面的顺序传入张量，统一返回元组。所有输入只读。评测检查输出形状、dtype、设备和数值，浮点容差为 rtol=2e-06、atol=2e-07，整数输出精确比较。

8 组 workload 每组验证 10 次。全部通过后计时，逐组取中位数再求和。reward 为 `max(0, 1 - 候选总耗时 / 基线总耗时)`，正确性失败时为 0。计时包含函数调用与实现内部分配。

复跑示例 `python -B tools/judge.py 05_moe_topk --candidate tasks/05_moe_topk/solution/correct.py --device cpu --split dev`

张量使用固定种子生成，形状和边界针对上游路径设计。结果用于试制校准。公开的 holdout-preview 只演示分组，正式测评需使用独立保管的用例。

[上游实现或契约](https://docs.vllm.ai/en/v0.11.0/api/vllm/model_executor/layers/fused_moe/fused_moe.html)
