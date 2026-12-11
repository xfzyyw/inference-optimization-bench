import torch
import torch.nn.functional as F


def _baseline(x, gamma, beta, w1, b1, w2, b2):
    centered = x - x.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    normal = centered * torch.rsqrt(variance + 1e-6) * gamma + beta
    merged = normal.reshape(-1, 4 * x.size(-1))
    hidden = F.gelu(merged @ w1.T + b1)
    return (hidden @ w2.T + b2,)


def run(*args):
    for _ in range(6):
        _baseline(*args)
    return _baseline(*args)
