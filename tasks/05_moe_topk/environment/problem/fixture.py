import torch


def make_inputs(row, rng, device):
    t, e = row["tokens"], row["experts"]
    ranking = torch.rand(t, e, generator=rng).argsort(dim=-1)
    magnitudes = torch.linspace(-1, 1, e)
    scales = torch.logspace(-3, 1.8, t).unsqueeze(1)
    return ((magnitudes[ranking] * scales).to(device),)
