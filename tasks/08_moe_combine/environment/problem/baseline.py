def run(expert_outputs, weights):
    return ((expert_outputs * weights.unsqueeze(-1)).sum(dim=1),)
