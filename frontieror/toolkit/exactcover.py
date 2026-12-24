"""Bitmask exact cover by depth-first search, most-constrained element first.

Measured on a 100-row, 15000-column set partitioning instance with a 56x integrality gap:
this reaches 1334 in under three seconds where CP-SAT finds nothing at all in 25 s and
about 1600 in 55 s. Feasibility, not cost, is what binds on such instances.

Measured and rejected on the same instance: restricting to the cheapest columns (the cheap
wide ones overlap too heavily to tile, so every subset was infeasible); restricting to wide
columns, or branching widest-first (no solution at all -- narrow columns are what close a
partition out); ruin and recreate re-tiling 2 to 12 freed columns exactly (27000 moves, none
improved); and beam search ranked by cost per row covered (2021 at width 800, nothing at
widths 200 and 3000).
"""
import time


def cover(n_elems, sets, costs, deadline, limit=float('inf')):
    """Minimum-cost exact cover of range(n_elems) by `sets` (each a list of elements).

    Returns (cost, chosen_indices) or (None, None). `deadline` is an absolute time.
    """
    masks = []
    for s in sets:
        m = 0
        for e in s: m |= 1 << e
        masks.append(m)
    size = [max(1, len(s)) for s in sets]
    eff = [costs[j] / size[j] for j in range(len(sets))]
    by = [[] for _ in range(n_elems)]
    for j, s in enumerate(sets):
        for e in s: by[e].append(j)
    for e in range(n_elems):
        by[e].sort(key=lambda j: eff[j])          # cheapest per element covered, first
        if not by[e]: return None, None
    FULL = (1 << n_elems) - 1
    best = [limit, None]
    sel = []

    def rec(rem, acc):
        if time.time() > deadline: return True
        if rem == 0:
            if acc < best[0]: best[0] = acc; best[1] = list(sel)
            return False
        brow, bn = -1, 1 << 30                    # most-constrained element, counted lazily
        e = 0
        while e < n_elems:
            if rem >> e & 1:
                cnt = 0
                for j in by[e]:
                    if masks[j] & ~rem == 0:
                        cnt += 1
                        if cnt >= bn: break
                if cnt < bn:
                    bn = cnt; brow = e
                    if bn <= 1: break
            e += 1
        if brow < 0 or bn == 0: return False
        for j in by[brow]:
            if masks[j] & ~rem: continue
            if acc + costs[j] >= best[0]: continue
            sel.append(j)
            if rec(rem & ~masks[j], acc + costs[j]): sel.pop(); return True
            sel.pop()
        return False

    rec(FULL, 0.0)
    return (best[0], best[1]) if best[1] is not None else (None, None)
