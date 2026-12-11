def run(k, v, slots, k_cache, v_cache):
    valid = slots >= 0
    # Deliberate bug: row order is treated as the logical cache position.
    k_cache.flatten(0, 1)[: len(slots)][valid] = k[valid]
    v_cache.flatten(0, 1)[: len(slots)][valid] = v[valid]
    return ()
