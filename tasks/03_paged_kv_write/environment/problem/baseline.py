def run(k, v, slots, k_cache, v_cache):
    valid = slots >= 0
    indices = slots[valid]
    page = indices // k_cache.shape[1]
    offset = indices % k_cache.shape[1]
    k_cache[page, offset] = k[valid]
    v_cache[page, offset] = v[valid]
    return ()
