# 因果 Prefill Attention

`run(q, k, v)` 的三个 FP32 张量均为 [B,H,L,D]，返回同形状的 FP32 单元素元组。scores = QKᵀ/√D，位置 i 只能看 j≤i，对每行有效 key 做 softmax 后乘 V，无 dropout。覆盖完整 prompt 的方形注意力。

实现 `run`，按上面的顺序传入张量，统一返回元组。所有输入只读。评测检查输出形状、dtype、设备和数值，浮点容差为 rtol=0.0002、atol=3e-06，整数输出精确比较。

8 组 workload 每组验证 10 次。全部通过后计时，逐组取中位数再求和。reward 为 `max(0, 1 - 候选总耗时 / 基线总耗时)`，正确性失败时为 0。计时包含函数调用与实现内部分配。

复跑示例 `python -B tools/judge.py 06_causal_prefill --candidate tasks/06_causal_prefill/solution/correct.py --device cpu --split dev`

张量使用固定种子生成，形状和边界针对上游路径设计。结果用于试制校准。公开的 holdout-preview 只演示分组，正式测评需使用独立保管的用例。

[上游实现或契约](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html)
