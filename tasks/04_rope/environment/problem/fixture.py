import torch


def make_inputs(row, rng, device):
    t, d = row["tokens"], row["width"]
    q = torch.randn(t, row["q_heads"], d, generator=rng)
    k = torch.randn(t, row["kv_heads"], d, generator=rng)
    positions = torch.randint(0, 257, (t,), generator=rng)
    positions[0] = 0
    if t > 1:
        positions[-1] = positions[0]
    frequencies = 10000 ** (-torch.arange(d // 2) / (d // 2))
    angles = torch.arange(257).unsqueeze(1) * frequencies
    return tuple(x.to(device) for x in (q, k, positions, angles.cos(), angles.sin()))
