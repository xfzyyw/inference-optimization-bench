import torch.nn.functional as F


def run(x, gamma, beta, w1, b1, w2, b2):
    width = x.size(-1)
    merged = F.layer_norm(x, (width,), gamma, beta, 1e-6).reshape(-1, 4 * width)
    hidden = F.gelu(F.linear(merged, w1, b1))
    return (F.linear(hidden, w2, b2),)
