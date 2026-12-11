import torch


def run(q, k, positions, cos_cache, sin_cache):
    cos = cos_cache.index_select(0, positions)[:, None, :]
    sin = sin_cache.index_select(0, positions)[:, None, :]
    outputs = []
    for x in (q, k):
        left, right = x.chunk(2, dim=-1)
        outputs.append(torch.cat((left * cos + right * sin, right * cos - left * sin), dim=-1))
    return tuple(outputs)
