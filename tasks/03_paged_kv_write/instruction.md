# 分页 KV cache 非连续写入

每个非负 slot 唯一。把该 token 的 K/V 写到各自 cache 的 [slot // 16, slot % 16]，跳过 -1。返回空元组，除目标槽外 cache 逐值保持原样，K/V 输入和映射不能改动。只评测非量化写入。

实现 `run(*args)`。输入顺序、形状、类型和数值容差见 `environment/problem/definition.json`。比较全部返回值及输入副作用。每个 workload 检查 10 轮，任一失败则 reward 为零。通过后对各 workload 取耗时中位数再求和，reward = max(0, 1 - 候选总耗时 / 基线总耗时)。

GPU 和 CPU 使用相同的逻辑用例，分别报告耗时。工作负载为试制夹具，服务规模代表性待验证。

[上游讨论](https://github.com/vllm-project/vllm/issues/56081) · [vLLM 0.28.0 实现](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/_custom_ops.py)
