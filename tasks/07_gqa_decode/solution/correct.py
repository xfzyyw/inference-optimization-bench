def run(q, k, v):
    batch, hq, _, width = q.shape
    groups = k.size(1)
    grouped = q.reshape(batch, groups, hq // groups, width)
    logits = (grouped @ k.transpose(-2, -1)) * width ** -0.5
    out = logits.softmax(dim=-1) @ v
    return (out.reshape_as(q),)
