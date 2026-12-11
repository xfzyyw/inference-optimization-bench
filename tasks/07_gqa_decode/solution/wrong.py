def run(q, k, v):
    repeats = q.size(1) // k.size(1)
    k = k.repeat(1, repeats, 1, 1)
    v = v.repeat(1, repeats, 1, 1)
    logits = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
    return (logits.softmax(dim=-1) @ v,)
