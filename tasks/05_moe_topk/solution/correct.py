def run(logits):
    values, ids = logits.topk(4, dim=-1)
    return values.softmax(dim=-1), ids
