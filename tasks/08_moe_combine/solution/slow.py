def _baseline(expert_outputs, weights):
    return ((expert_outputs * weights.unsqueeze(-1)).sum(dim=1),)


def run(*args):
    for _ in range(6):
        _baseline(*args)
    return _baseline(*args)
