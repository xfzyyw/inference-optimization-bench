import torch


def make_inputs(row, rng, device):
    b, length, h = (row[key] for key in ("batch", "chunk", "width"))
    def tensor(*dims):
        return torch.randn(*dims, generator=rng)
    action = tensor(b, length, h)
    phase = torch.rand(b, 1, generator=rng) * torch.linspace(1, 128, h // 2)
    time = torch.cat((phase.sin(), phase.cos()), dim=-1)
    items = (action, time, tensor(h, 2 * h) / (2 * h) ** 0.5,
             tensor(h) * 0.1, tensor(h, h) / h ** 0.5, tensor(h) * 0.1)
    return tuple(item.to(device) for item in items)
