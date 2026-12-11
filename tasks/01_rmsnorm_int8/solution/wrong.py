import torch


def run(x, residual, weight, eps):
    residual_out = x + residual
    summed = residual_out.float()
    inverse_rms = torch.rsqrt(summed.square().mean(dim=1, keepdim=True) + eps)
    values = (summed * inverse_rms * weight.float()).to(torch.bfloat16).float()
    # Deliberate bug: all rows use a single batch-wide scale.
    peak = values.abs().amax()
    scale = torch.where(peak > 0, peak / 127, 1.0).expand(x.shape[0], 1)
    q = (values / scale).round().clamp(-127, 127).to(torch.int8)
    return residual_out, q, scale
