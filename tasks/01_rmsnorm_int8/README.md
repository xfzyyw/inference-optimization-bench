# 首题试制包 · vLLM #60499

本题优化残差加法、RMSNorm 和动态逐 token INT8 量化的整段执行。CPU 校准验证数值契约、判分和 reward。GPU 性能与 Agent 多轮试跑为后续验证项。

## 运行

在题包根目录运行。依赖 Python 3.9+ 和 PyTorch，实测版本是 Python 3.9.25、PyTorch 2.8.0+cu128，所有张量和运算均在 CPU。Windows 可以直接运行 Python。

```powershell
python -B tests/validate_cpu.py
python -B tests/judge.py --candidate solution/correct.py --split dev
```

第一条命令把三个已知提交分别交给同一判分器，检查预期并把结果写到 `results/`。完整报告包含逐用例失败原因、所有计时样本、中位数和分组加速比。小用例用时受环境抖动影响，汇总按全部 workload 的中位耗时之和计算。CPU 判分器直接加载提交模块，适用于本地可信代码。接真实 Agent 时应让每轮提交在独立评测环境中运行，正式留出用例和种子由评测端保管。

## 题包导航

| 位置 | 内容 |
|---|---|
| `instruction.md`、`task.toml` | 给 Agent 的题面、任务来源和运行配置 |
| `environment/problem/` | 算子定义、8 个 workload、正确性参考和 CPU 基线 |
| `tests/` | 单提交判分入口和三提交 CPU 校准 |
| `solution/` | 正确优化解、批级 scale 错误解、带冗余计算的正确慢解 |
| `results/`、`performance.toml` | 三种已知提交的 CPU 实测结果 |
| `docs/source_and_license.md` | 上游来源、契约改编与适用范围 |

后续多轮评测可以逐次调用同一 `judge.py`，由外层运行器保留每轮提交、反馈和结果。正式 GPU 评分需用同一版本的真实推理路径作为基线，保留 decode 和 prefill 的分组结果。
