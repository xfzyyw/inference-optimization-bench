"""Single row per Triton CTA for the vLLM native calibration contract."""
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _kernel(x, r, w, q, s, eps, width: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, width)
    pos = row * width + col
    summed_bf16 = (
        tl.load(x + pos).to(tl.float32) + tl.load(r + pos).to(tl.float32)
    ).to(tl.bfloat16)
    tl.store(r + pos, summed_bf16)
    summed = summed_bf16.to(tl.float32)
    inv_rms = libdevice.rsqrt(tl.sum(summed * summed, 0) / width + eps)
    norm = (summed * inv_rms * tl.load(w + col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    _quantize(norm, q, s, pos, row)


@triton.jit
def _quantize(norm, q, s, pos, row):
    peak = tl.max(tl.abs(norm), 0)
    scale = tl.div_rn(peak, 127.0)
    inverse = tl.where(peak == 0, 0.0, tl.div_rn(127.0, peak))
    codes = libdevice.rint(norm * inverse)
    tl.store(q + pos, tl.minimum(tl.maximum(codes, -128.0), 127.0).to(tl.int8))
    tl.store(s + row, scale)


@triton.jit
def _quant_only(x, q, s, width: tl.constexpr):
    row = tl.program_id(0)
    pos = row * width + tl.arange(0, width)
    _quantize(tl.load(x + pos).to(tl.float32), q, s, pos, row)


def fused(x, residual, weight, eps, q, scale):
    _kernel[(x.shape[0],)](
        x, residual, weight, q, scale, eps, x.shape[1], num_warps=8, enable_fp_fusion=False
    )


def quant_only(x, q, scale):
    _quant_only[(x.shape[0],)](x, q, scale, x.shape[1], num_warps=4)
