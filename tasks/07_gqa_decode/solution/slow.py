def _baseline(q, k, v):
    repeats = q.size(1) // k.size(1)
    k = k.repeat_interleave(repeats, dim=1)
    v = v.repeat_interleave(repeats, dim=1)
    logits = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
    return (logits.softmax(dim=-1) @ v,)


def run(*args):
    for _ in range(6):
        _baseline(*args)
    return _baseline(*args)
