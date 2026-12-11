import torch


def make_inputs(row, rng, device):
    b, n, hq, hk, d = (row[key] for key in ("batch", "context", "q_heads", "kv_heads", "width"))
    q = torch.randn(b, hq, 1, d, generator=rng)
    k = torch.randn(b, hk, n, d, generator=rng)
    v = torch.randn(b, hk, n, d, generator=rng)
    return tuple(x.to(device) for x in (q, k, v))
