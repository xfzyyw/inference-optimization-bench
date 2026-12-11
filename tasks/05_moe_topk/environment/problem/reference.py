def run(logits):
    sorted_logits, ids = logits.double().sort(dim=-1, descending=True)
    return sorted_logits[:, :4].softmax(dim=-1).float(), ids[:, :4]
