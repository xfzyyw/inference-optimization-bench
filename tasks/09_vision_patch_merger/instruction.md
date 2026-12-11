# VLM 视觉 Patch Merger

`run(x, gamma, beta, w1, b1, w2, b2)`。x:[4G,C]，gamma/beta:[C]，w1:[4C,4C]、b1:[4C]，w2:[O,4C]、b2:[O]，均为 FP32。逐 patch 做带仿射的 LayerNorm（eps=1e-6），每连续四个已排序 patch 拼成一行，再做 Linear→精确 GELU→Linear，返回 FP32 [G,O] 单元素元组。计算结构取自 Qwen2-VL，通道宽度为试制缩尺。

实现 `run`，按上面的顺序传入张量，统一返回元组。所有输入只读。评测检查输出形状、dtype、设备和数值，浮点容差为 rtol=0.0002、atol=0.0001，整数输出精确比较。

8 组 workload 每组验证 10 次。全部通过后计时，逐组取中位数再求和。reward 为 `max(0, 1 - 候选总耗时 / 基线总耗时)`，正确性失败时为 0。计时包含函数调用与实现内部分配。

复跑示例 `python -B tools/judge.py 09_vision_patch_merger --candidate tasks/09_vision_patch_merger/solution/correct.py --device cpu --split dev`

张量使用固定种子生成，形状和边界针对上游路径设计。结果用于试制校准。公开的 holdout-preview 只演示分组，正式测评需使用独立保管的用例。

[上游实现或契约](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py)
