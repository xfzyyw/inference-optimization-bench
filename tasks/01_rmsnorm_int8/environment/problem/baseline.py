"""Unfused PyTorch CPU path for latency comparison."""
import torch


def add_rmsnorm(x, residual, weight, eps):
    residual_out = x + residual
    summed = residual_out.float()
    inverse_rms = torch.rsqrt(summed.square().mean(dim=1, keepdim=True) + eps)
    return residual_out, (summed * inverse_rms * weight.float()).to(torch.bfloat16)


def quantize(normalized):
    values = normalized.float()
    peak = values.abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127, 1.0)
    q = (values / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def run(x, residual, weight, eps):
    residual_out, normalized = add_rmsnorm(x, residual, weight, eps)
    q, scale = quantize(normalized)
    return residual_out, q, scale
