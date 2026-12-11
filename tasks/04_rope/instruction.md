# Q/K 旋转位置编码

`run(q, k, positions, cos_cache, sin_cache)` 返回 `(q_rot, k_rot)`。q、k 为 FP32 [T,Hq,D]、[T,Hkv,D]，D 为偶数。positions 为 INT64 [T]，可乱序或重复；两个 FP32 表为 [P,D/2]。按位置取 c、s，每个向量的前后半段 a、b 变为 a*c-b*s、b*c+a*s。

实现 `run`，按上面的顺序传入张量，统一返回元组。所有输入只读。评测检查输出形状、dtype、设备和数值，浮点容差为 rtol=2e-06、atol=2e-06，整数输出精确比较。

8 组 workload 每组验证 10 次。全部通过后计时，逐组取中位数再求和。reward 为 `max(0, 1 - 候选总耗时 / 基线总耗时)`，正确性失败时为 0。计时包含函数调用与实现内部分配。

复跑示例 `python -B tools/judge.py 04_rope --candidate tasks/04_rope/solution/correct.py --device cpu --split dev`

张量使用固定种子生成，形状和边界针对上游路径设计。结果用于试制校准。公开的 holdout-preview 只演示分组，正式测评需使用独立保管的用例。

[上游实现或契约](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/layers/rotary_embedding/base.py)
