import torch


def run(k, v, slots, k_cache, v_cache):
    # Write directly into the flattened pages using the physical slot IDs.
    valid = slots >= 0
    values = slots[valid]
    rows = torch.nonzero(valid, as_tuple=True)[0]
    k_cache.flatten(0, 1).index_copy_(0, values, k.index_select(0, rows))
    v_cache.flatten(0, 1).index_copy_(0, values, v.index_select(0, rows))
    return ()
