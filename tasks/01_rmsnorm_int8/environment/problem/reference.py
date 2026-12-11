import torch


def run(x, residual, weight, eps):
    residual_out = (x.float() + residual.float()).to(torch.bfloat16)
    summed = residual_out.float()
    inverse_rms = torch.rsqrt(summed.square().mean(dim=1, keepdim=True) + eps)
    normalized = (summed * inverse_rms * weight.float()).to(torch.bfloat16).float()
    peak = normalized.abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127, 1.0)
    q = (normalized / scale).round().clamp(-127, 127).to(torch.int8)
    return residual_out, q, scale
