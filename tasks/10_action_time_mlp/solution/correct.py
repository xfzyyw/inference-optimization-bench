import torch.nn.functional as F


def run(action, time, w1, b1, w2, b2):
    action_weights, time_weights = w1.chunk(2, dim=-1)
    time_bias = F.linear(time, time_weights, b1).unsqueeze(1)
    hidden = F.linear(action, action_weights).add_(time_bias)
    return (F.linear(F.silu(hidden), w2, b2),)
