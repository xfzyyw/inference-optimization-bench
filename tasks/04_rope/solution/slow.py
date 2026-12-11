import torch


def _baseline(q, k, positions, cos_cache, sin_cache):
    cos = cos_cache[positions].unsqueeze(1).repeat(1, 1, 2)
    sin = sin_cache[positions].unsqueeze(1).repeat(1, 1, 2)
    outputs = []
    for x in (q, k):
        left, right = x.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
        outputs.append(x * cos + rotated * sin)
    return tuple(outputs)


def run(*args):
    for _ in range(6):
        _baseline(*args)
    return _baseline(*args)
