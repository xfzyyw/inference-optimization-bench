# 残差加法 + RMSNorm + 逐 token INT8 量化

实现 `run(x, residual, weight, eps)`，返回 `(residual_out, q, scale)`。输入为 CPU 上连续的 BF16 张量，`x` 和 `residual` 的形状为 `[tokens, 2048]`，`weight` 的形状为 `[2048]`。本题 `eps=1e-6`。输入内容必须保持原样。

1. 将 `x` 和 `residual` 转 FP32 相加，再转回 BF16 得到 `residual_out`。
2. 将 `residual_out` 转 FP32。对每行计算 `rsqrt(mean(row**2) + eps)`，依次乘到该行和权重上，再将结果转为 BF16。这一步的舍入也属于本题语义。
3. 把上一步结果转 FP32。逐行计算 `scale = max(abs(row)) / 127`，全零行使用 `scale=1`。`scale` 形状为 `[tokens, 1]`，类型 FP32。
4. 每行除以自己的 scale，用最近偶数舍入到整数，限制到 `[-127, 127]`，输出 INT8 的 `q`。

`residual_out` 和 `q` 精确比较。scale 使用 `rtol=1e-5`、`atol=1e-8`。评测同时检查 shape、dtype、设备及输入副作用。每个 workload 使用 10 组重新生成的输入。任一轮失败，该提交 reward 为 0，并跳过计时。

全部通过后进行 3 次预热、10 次计时。每个 workload 先取完整调用耗时的中位数，再对 workload 求和。计时包含实现内的分配、转换和额外计算，输入生成和校验在计时之外。设候选总耗时为 C，性能基线总耗时为 B，reward 为 `max(0, 1 - C/B)`。

先用开发用例复测提交：

```powershell
python -B tests/judge.py --candidate candidate.py --split dev
```

评测端可指定不同的 `--seed` 和 `--report` 路径。CPU 校准包内的 `holdout-preview` 用例用于演示分组，正式模型比较应由评测端独立保管留出用例和种子。
