# vLLM #60499 GPU 校准

校准沿用 CPU 题包的八组 workload、输入生成器和正确性种子。题包中的四组 decode-sized、三组 prefill-sized 和一组 256-token 中间组分别汇总。分组指算子单次调用的 token 规模。

## vLLM 0.28.0 原生契约

- 输入为连续的 BF16 激活和残差 `[M, 2048]`、BF16 权重 `[2048]` 和 RMSNorm epsilon `1e-6`。
- 拆分路径先调用 `_C.fused_add_rms_norm`。此次使用的 CUDA kernel 先把残差和舍入到 BF16 并写回残差，再用该结果做 FP32 平方均值、归一化和权重乘法，最后把输出舍入为 BF16 并写回激活。此处以 CUDA 实现为准，Python IR 定义采用另一条舍入路径。
- `_C.dynamic_scaled_int8_quant` 的对称动态路径为每行计算一个 FP32 scale，形状是 `[M, 1]`，并输出 INT8 `[M, 2048]`。scale 为 `absmax / 127`，编码用 `round-to-nearest-even(y * (127 / absmax))` 并饱和到 INT8。全零行使用 scale 0 和全零编码，无 zero point。
- 原生融合路径 `_C.rms_norm_dynamic_per_token_quant` 用 FP32 残差和参与 RMS，并在乘权重前先按 BF16 舍入。它更新残差、输出 INT8 和 scale。其量化辅助函数也独立于拆分路径。
- 已归档的 CPU v0.1 题包保留自己的契约。它先把残差和舍入到 BF16，再用该值算 RMSNorm，在权重乘法后做 BF16 舍入，并用 scale 1 表示全零行。GPU 校准同时记录与该契约的差异。

来源：[上游 issue](https://github.com/vllm-project/vllm/issues/60499) · [拆分路径的 RMSNorm CUDA 源码](https://github.com/vllm-project/vllm/blob/v0.28.0/csrc/libtorch_stable/layernorm_kernels.cu) · [拆分路径的 INT8 CUDA 源码](https://github.com/vllm-project/vllm/blob/v0.28.0/csrc/libtorch_stable/quantization/w8a8/int8/scaled_quant.cu) · [原生融合 CUDA 源码](https://github.com/vllm-project/vllm/blob/v0.28.0/csrc/libtorch_stable/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu)。

## 运行与计时

在仓库根目录运行：

```bash
python -B tasks/01_gpu_calibration/calibrate.py --mode native \
  --cpu-pack tasks/01_rmsnorm_int8 \
  --output tasks/01_gpu_calibration/native_cuda_recheck.json
```

原生模式使用 vLLM 0.28.0 的拆分 CUDA 路径、有残差的原生融合 CUDA 路径、按拆分路径算术编写的单次发射 Triton 融合候选，以及保留原生 RMSNorm 只替换量化的 Triton 对照。GPU 输入和输出预先分配，原地改写所需的输入恢复放在计时之外，每次调用使用独立输入槽。每种实现对每个 workload 做 CUDA Graph 预热和捕获，用 CUDA Event 计 15 个交错窗口。单次耗时为整张 graph 的时间除以调用数，再取中位数。组级加速比分母和分子分别为该组各 workload 中位耗时之和。

每个 workload 的 10 组正确性输入分别检查残差、INT8 码差、scale、零行和反量化误差。`torch_cuda.json` 是额外对照，使用原 CPU 题包的两个 PyTorch 实现放到 CUDA 上运行，延续 CPU 题包的数值契约。

## 实测结果

设备是 RTX 3050 Ti Laptop 4 GB，WSL2，vLLM 0.28.0、PyTorch 2.13.0+cu132、Triton 3.7.1。原生结果记录在 `native_cuda.json` 和 `native_cuda_repeat.json`，为两次独立进程，使用相同正确性种子。

| Workload 组 | vLLM 拆分首次 / 复测（μs） | Triton 融合首次 / 复测（μs） | 融合加速首次 / 复测 |
|---|---:|---:|---:|
| Decode-sized，1/17/64/128 | 38.10 / 38.30 | 24.27 / 24.40 | 1.57× / 1.57× |
| Prefill-sized，513/1024/4096 | 773.90 / 804.53 | 475.22 / 564.88 | 1.63× / 1.42× |
| 中间组，256 | 29.47 / 29.52 | 21.86 / 28.54 | 1.35× / 1.03× |
| 整批八组 | 841.47 / 872.35 | 521.35 / 617.82 | 1.61× / 1.41× |

- 两次正确性检查各 **124,907,520 个 INT8 码**，Triton 融合每次有 **56 个码相差 1**。残差与 scale 均一致，零行的 scale 和码均为 0，最差单轮反量化相对 L2 为 **0.0150%**。按逐码精确的规则，这个候选无法拿到正 reward。速度结果用于量化潜在收益。
- 只替换量化的 Triton 路径逐码一致。Decode 加速约 **1.02×**，prefill 为 **0.92–0.94×**。融合候选的正收益并未在这个逐码一致的对照中复现。
- vLLM 原生融合 CUDA 路径的 INT8 码差约 **5.86%**，最多 2 档。零行 scale 为 **1.1920929e-7**。这些数值采用本题的随机权重和夹具，上游报告采用其他输入设置。
- CPU v0.1 的契约不能作为 GPU 原生基线的逐码 oracle。沿用真实基线时，要么要求逐码一致并继续优化，要么先用下游 INT8 GEMM 等证据确定语义容差，再冻结 scorer。当前数据支持把本题用作融合优化校准题，尚未建立严格判据下的强优化参考解或题目难度分布。
