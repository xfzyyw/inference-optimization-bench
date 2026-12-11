import torch


def run(expert_outputs, weights):
    return (torch.bmm(weights.unsqueeze(1), expert_outputs).squeeze(1),)
