def run(expert_outputs, weights):
    return ((expert_outputs * weights.flip(1).unsqueeze(-1)).sum(dim=1),)
