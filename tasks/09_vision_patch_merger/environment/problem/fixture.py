import torch


def make_inputs(row, rng, device):
    g, c, o = (row[key] for key in ("groups", "channels", "out_width"))
    def tensor(*dims):
        return torch.randn(*dims, generator=rng)
    x = tensor(4 * g, c)
    x[0] = 0.5
    x[1::11] = x[1::11] * 1e-3 + 0.5
    items = (x, 1 + tensor(c) * 0.1, tensor(c) * 0.1,
             tensor(4 * c, 4 * c) / (4 * c) ** 0.5, tensor(4 * c) * 0.1,
             tensor(o, 4 * c) / (4 * c) ** 0.5, tensor(o) * 0.1)
    return tuple(item.to(device) for item in items)
