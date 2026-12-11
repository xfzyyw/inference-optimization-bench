import torch
import torch.nn.functional as F


def _baseline(action, time, w1, b1, w2, b2):
    expanded_time = time.unsqueeze(1).expand_as(action)
    joint = torch.cat((action, expanded_time), dim=-1)
    return (F.linear(F.silu(F.linear(joint, w1, b1)), w2, b2),)


def run(*args):
    for _ in range(6):
        _baseline(*args)
    return _baseline(*args)
