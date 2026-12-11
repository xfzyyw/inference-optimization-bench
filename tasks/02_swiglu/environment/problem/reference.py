import torch


def run(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    high = gate.double()
    silu = (high * torch.sigmoid(high)).to(gate.dtype)
    return ((silu.double() * up.double()).to(gate.dtype),)
