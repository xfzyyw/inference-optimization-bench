def run(k, v, slots, k_cache, v_cache):
    for _ in range(12):
        for row, slot in enumerate(slots.tolist()):
            if slot >= 0:
                page, offset = divmod(slot, k_cache.shape[1])
                k_cache[page, offset].copy_(k[row])
                v_cache[page, offset].copy_(v[row])
    return ()
