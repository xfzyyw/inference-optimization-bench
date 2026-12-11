def _baseline(logits):
    _, ids = logits.topk(4, dim=-1)
    scores = logits.softmax(dim=-1).gather(-1, ids)
    return scores / scores.sum(dim=-1, keepdim=True), ids


def run(*args):
    for _ in range(6):
        _baseline(*args)
    return _baseline(*args)
