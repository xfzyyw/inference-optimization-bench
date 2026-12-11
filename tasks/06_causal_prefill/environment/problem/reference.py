import torch


def run(q, k, v):
    q, k, v = q.double(), k.double(), v.double()
    length = q.size(-2)
    i = torch.arange(length, device=q.device)
    causal = i[:, None] >= i[None, :]
    logits = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
    probabilities = logits.masked_fill(~causal, -torch.inf).softmax(dim=-1)
    return ((probabilities @ v).float(),)
