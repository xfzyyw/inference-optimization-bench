def run(expert_outputs, weights):
    return ((expert_outputs.double() * weights.double().unsqueeze(-1)).sum(dim=1).float(),)
