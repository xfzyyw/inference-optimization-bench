def run(q, k, v):
    q, k, v = q.double(), k.double(), v.double()
    repeats = q.size(1) // k.size(1)
    k = k.repeat_interleave(repeats, dim=1)
    v = v.repeat_interleave(repeats, dim=1)
    logits = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
    return ((logits.softmax(dim=-1) @ v).float(),)
