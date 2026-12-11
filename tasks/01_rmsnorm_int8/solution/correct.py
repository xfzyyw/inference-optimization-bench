import torch


def run(x, residual, weight, eps):
    residual_out = x + residual
    summed = residual_out.float()
    inverse_rms = torch.rsqrt(summed.square().mean(dim=1, keepdim=True) + eps)
    values = (summed * inverse_rms * weight.float()).to(torch.bfloat16).float()
    low, high = torch.aminmax(values, dim=1, keepdim=True)
    peak = torch.maximum(-low, high)
    scale = torch.where(peak > 0, peak / 127, 1.0)
    # The absolute peak defines the scale, so rounded codes are already in range.
    q = values.div_(scale).round_().to(torch.int8)
    return residual_out, q, scale
