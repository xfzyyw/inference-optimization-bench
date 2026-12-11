# MoE 专家输出加权归并

`run(expert_outputs, weights)` 输入 FP32 [T,K,D] 和 FP32 [T,K]。返回 FP32 [T,D] 单元素元组，每个 token 沿 K 轴做加权求和。专家顺序与权重逐项对应，不重新归一化，零权重专家不贡献输出。专家本身的 FFN 在本题边界外。

实现 `run`，按上面的顺序传入张量，统一返回元组。所有输入只读。评测检查输出形状、dtype、设备和数值，浮点容差为 rtol=0.0001、atol=3e-06，整数输出精确比较。

8 组 workload 每组验证 10 次。全部通过后计时，逐组取中位数再求和。reward 为 `max(0, 1 - 候选总耗时 / 基线总耗时)`，正确性失败时为 0。计时包含函数调用与实现内部分配。

复跑示例 `python -B tools/judge.py 08_moe_combine --candidate tasks/08_moe_combine/solution/correct.py --device cpu --split dev`

张量使用固定种子生成，形状和边界针对上游路径设计。结果用于试制校准。公开的 holdout-preview 只演示分组，正式测评需使用独立保管的用例。

[上游实现或契约](https://docs.vllm.ai/en/v0.21.0/api/vllm/model_executor/layers/fused_moe/)
