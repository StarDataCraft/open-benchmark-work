"""Cost-bounded exact-cover search for set partitioning.

The LP relaxation is worthless here -- its bound is 11.75 against a reference of 657,
an integrality gap of 56x -- so LP-guided methods (diving, branch-and-bound) have
nothing to steer by, and 179 LP dives in a row fail to reach a cover at all. What is
left is the combinatorial structure: 100 rows, columns about 12 rows wide, so a cover
is roughly 8 columns deep. Rows are bitmasks in machine integers; the search takes the
uncovered row with fewest usable columns (most-constrained first), tries its columns
cheapest-first, and prunes on cost against the best cover found.
"""
import time, random

def prepare(cost, cols, nrows):
    masks = []
    for cl in cols:
        m = 0
        for r in cl: m |= 1 << r
        masks.append(m)
    rowcols = [[] for _ in range(nrows)]
    for j, m in enumerate(masks):
        for r in cols[j]: rowcols[r].append(j)
    for r in range(nrows):
        rowcols[r].sort(key=lambda j: cost[j])
    return masks, rowcols

def search(cost, masks, rowcols, nrows, deadline, best_cost=float('inf'),
           rng=None, width=0, max_nodes=None):
    full = (1 << nrows) - 1
    best = [best_cost, None]
    nodes = [0]
    widths = [len(c) for c in rowcols]
    def rec(covered, cur, chosen):
        if covered == full:
            if cur < best[0]: best[0], best[1] = cur, list(chosen)
            return
        nodes[0] += 1
        if (nodes[0] & 1023) == 0 and time.time() > deadline: raise TimeoutError
        if max_nodes and nodes[0] > max_nodes: raise TimeoutError
        # most-constrained uncovered row
        br, bn, bl = -1, 1 << 30, None
        rem = full & ~covered
        r = 0
        while rem:
            if rem & 1:
                opts = [j for j in rowcols[r] if not (masks[j] & covered)]
                if len(opts) < bn:
                    br, bn, bl = r, len(opts), opts
                    if bn <= 1: break
            rem >>= 1; r += 1
        if bl is None or bn == 0: return
        if rng and width and len(bl) > width:
            head = bl[:width]
            rng.shuffle(head)
            bl = head + bl[width:]
        for j in bl:
            c2 = cur + cost[j]
            if c2 >= best[0]: break                     # cheapest-first: rest are worse
            chosen.append(j)
            rec(covered | masks[j], c2, chosen)
            chosen.pop()
    try:
        rec(0, 0.0, [])
    except (TimeoutError, RecursionError):
        pass
    return best[0], best[1], nodes[0]
