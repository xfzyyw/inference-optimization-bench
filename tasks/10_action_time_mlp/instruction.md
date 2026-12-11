# VLA 动作与时间步条件 MLP

`run(action, time, w1, b1, w2, b2)`，action 是已投影的 FP32 [B,L,H]，time 是已编码的 FP32 [B,H]。w1:[H,2H]，w2:[H,H]，b1/b2:[H]，均为 FP32。同一 batch item 的 L 个位置共享 time，把 action 与 time 拼接，做 Linear→SiLU→Linear，返回 FP32 [B,L,H] 单元素元组。这一段取自 SmolVLA 去噪中的条件嵌入；时间编码和动作投影在本题之外。

实现 `run`，按上面的顺序传入张量，统一返回元组。所有输入只读。评测检查输出形状、dtype、设备和数值，浮点容差为 rtol=0.0002、atol=7e-06，整数输出精确比较。

8 组 workload 每组验证 10 次。全部通过后计时，逐组取中位数再求和。reward 为 `max(0, 1 - 候选总耗时 / 基线总耗时)`，正确性失败时为 0。计时包含函数调用与实现内部分配。

复跑示例 `python -B tools/judge.py 10_action_time_mlp --candidate tasks/10_action_time_mlp/solution/correct.py --device cpu --split dev`

张量使用固定种子生成，形状和边界针对上游路径设计。结果用于试制校准。公开的 holdout-preview 只演示分组，正式测评需使用独立保管的用例。

[上游实现或契约](https://github.com/huggingface/lerobot/blob/v0.4.3/src/lerobot/policies/smolvla/modeling_smolvla.py)
