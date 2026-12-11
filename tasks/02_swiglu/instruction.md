# SwiGLU gate × up

沿最后一维等分 gate 和 up。计算 SiLU(gate)，先舍入到 BF16，再乘 up，返回 BF16。输入不得修改。

实现 `run(*args)`。输入顺序、形状、类型和数值容差见 `environment/problem/definition.json`。比较全部返回值及输入副作用。每个 workload 检查 10 轮，任一失败则 reward 为零。通过后对各 workload 取耗时中位数再求和，reward = max(0, 1 - 候选总耗时 / 基线总耗时)。

GPU 和 CPU 使用相同的逻辑用例，分别报告耗时。工作负载为试制夹具，服务规模代表性待验证。

[上游讨论](https://github.com/vllm-project/vllm/issues/36066) · [vLLM 0.28.0 实现](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/layers/activation.py)
