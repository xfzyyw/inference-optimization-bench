import torch


def make_inputs(row, rng, device):
    t, k, d = row["tokens"], row["topk"], row["width"]
    out = torch.randn(t, k, d, generator=rng)
    weights = torch.randn(t, k, generator=rng).softmax(dim=1)
    weights[::7, -1] = 0
    weights[1::5] *= 0.3
    return out.to(device), weights.to(device)
