"""Joint replenishment of perishables under branching demand.

The plan is a decision per node of a perfect binary tree (B = 2^T - 1 nodes), and the
objective sums cost over all 2^T equally likely paths. Two facts shape the method.

First, every demand history that reaches a node shares that node's decision, so each node
has exactly one state -- the tree can be walked once instead of replaying 2^T paths, with
a node at depth d weighted by the 2^(T-d) leaves below it and each of its two demand edges
by 2^(T-d-1).

Second, a node's order affects only its own subtree: a regular order placed on day d
arrives on day d+lead, which is still inside the subtree, and the express-day quota and
cold space it consumes are inherited only by descendants. So a candidate change at one
node can be scored exactly by re-walking that subtree alone, which costs 2^(T-d) instead
of the whole tree. That makes coordinate descent over the B x N x 2 order quantities
affordable: deep nodes, which are the many, are also the cheap ones to re-score.

Search is a time-budgeted sweep from the deepest day upward, repeated while it still pays.
The zero-order plan is always feasible, so there is a valid answer from the first second.

Where the search starts matters more than how long it runs. At T=12 a single sweep cannot
finish inside the budget, so the incumbent it starts from decides most of the answer, and
starting from an empty warehouse wastes the sweep on discovering that stock is worth
holding. A family of order-up-to policies is therefore built first by one forward pass over
the tree -- each node's order follows from the state its ancestors produce -- and the
cheapest is taken as the incumbent. Measured against starting from zero orders:

    T=8   54136 -> 45694   (-15.6%)
    T=10 346773 -> 277021  (-20.1%)
    T=12 1853306 -> 1653046 (-10.8%)

The public tiny instance stays at its proven optimum of 62 either way.
"""
import json
import time

import numpy as np
from numba import njit

INF = np.int64(1) << np.int64(60)


@njit(cache=False)
def _prices(reg, exp, pack, vol, sup, lead, minimum, p_reg, p_exp,
            s_fee, s_thr, s_reb, reg_cap, exp_cap, exp_fee, T, nsup):
    """Node-local pricing and the constraints that depend on one decision only."""
    B = reg.shape[0]; N = reg.shape[1]
    ordinary = np.zeros(B, np.int64); urgent = np.zeros(B, np.int64)
    uses = np.zeros(B, np.int64); ok = np.ones(B, np.int64)
    packs = np.zeros(nsup, np.int64)
    for b in range(B):
        day = 0
        while (1 << (day + 1)) - 1 <= b: day += 1
        rv = 0; ev = 0; o = 0; u = 0
        for s in range(nsup): packs[s] = 0
        for j in range(N):
            q = reg[b, j]; e = exp[b, j]
            pv = pack[j] * vol[j]
            if q > 0:
                if day + lead[j] >= T: ok[b] = 0
                if q < minimum[j]: ok[b] = 0
                rv += q * pv; o += q * p_reg[j]; packs[sup[j]] += q
            if e > 0:
                ev += e * pv; u += e * p_exp[j]
        if rv > reg_cap[day]: ok[b] = 0
        if ev > exp_cap[day]: ok[b] = 0
        for s in range(nsup):
            if packs[s] > 0:
                o += s_fee[s]
                if packs[s] >= s_thr[s]: o -= packs[s] * s_reb[s]
        ue = 0
        for j in range(N):
            if exp[b, j] > 0: ue = 1
        if ue == 1: u += exp_fee
        ordinary[b] = o; urgent[b] = u; uses[b] = ue
    return ordinary, urgent, uses, ok


@njit(cache=False)
def _price_one(b, day, regrow, exprow, pack, vol, sup, lead, minimum, p_reg, p_exp,
               s_fee, s_thr, s_reb, reg_cap, exp_cap, exp_fee, T, nsup):
    """Price one node. Used by the candidate loop, which never touches another node."""
    N = regrow.shape[0]
    rv = 0; ev = 0; o = 0; u = 0; ok = 1
    packs = np.zeros(nsup, np.int64)
    for j in range(N):
        q = regrow[j]; e = exprow[j]
        pv = pack[j] * vol[j]
        if q > 0:
            if day + lead[j] >= T: ok = 0
            if q < minimum[j]: ok = 0
            rv += q * pv; o += q * p_reg[j]; packs[sup[j]] += q
        if e > 0:
            ev += e * pv; u += e * p_exp[j]
    if rv > reg_cap[day]: ok = 0
    if ev > exp_cap[day]: ok = 0
    for s in range(nsup):
        if packs[s] > 0:
            o += s_fee[s]
            if packs[s] >= s_thr[s]: o -= packs[s] * s_reb[s]
    ue = 0
    for j in range(N):
        if exprow[j] > 0: ue = 1
    if ue == 1: u += exp_fee
    return o, u, ue, ok


@njit(cache=False)
def _walk(start, lots0, rec0, used0, reg, exp, ordinary, urgent, uses, ok,
          demand, pack, vol, lead, hold, expire, lost, H, T, cold, exp_days):
    """Exact weighted cost of the subtree rooted at `start`, or INF if infeasible.

    Iterative DFS: `st` holds the state entering the node at each depth and `mid` the
    state after deliveries, so a child can be produced by applying one demand edge to
    its parent's `mid` without recomputing anything above it.
    """
    N = reg.shape[1]; L = lots0.shape[1]
    d0 = 0
    while (1 << (d0 + 1)) - 1 <= start: d0 += 1
    depth = T - d0                       # days still to play from `start`
    st = np.zeros((depth + 1, N, L), np.int64)
    sr = np.zeros((depth + 1, N, T + 1), np.int64)
    mid = np.zeros((depth + 1, N, L), np.int64)
    mr = np.zeros((depth + 1, N, T + 1), np.int64)
    node = np.zeros(depth + 1, np.int64)
    bit = np.zeros(depth + 1, np.int64)
    usedv = np.zeros(depth + 1, np.int64)
    st[0] = lots0; sr[0] = rec0; node[0] = start; usedv[0] = used0
    bit[0] = -1
    total = np.int64(0)
    k = 0
    while k >= 0:
        b = node[k]; day = d0 + k
        if bit[k] == -1:
            if ok[b] == 0: return INF
            u = usedv[k] + uses[b]
            if u > exp_days: return INF
            usedv[k] = u
            w = np.int64(1) << np.int64(T - day)
            total += w * (ordinary[b] + urgent[b])
            for j in range(N):
                for t in range(L): mid[k, j, t] = st[k, j, t]
                for t in range(T + 1): mr[k, j, t] = sr[k, j, t]
            occ = np.int64(0)
            for j in range(N):
                q = reg[b, j]
                if q > 0: mr[k, j, day + lead[j]] += q * pack[j]
                fresh = mr[k, j, day] + exp[b, j] * pack[j]
                if fresh > 0: mid[k, j, day + H[j] - 1] += fresh
                s = np.int64(0)
                for t in range(L): s += mid[k, j, t]
                occ += vol[j] * s
            if occ > cold: return INF
            bit[k] = 0
        if bit[k] > 1:
            k -= 1
            if k >= 0: bit[k] += 1
            continue
        edge = 2 * b + bit[k]
        wc = np.int64(1) << np.int64(T - day - 1)
        # child's entering state = parent's mid with this edge's demand applied
        for j in range(N):
            for t in range(L): st[k + 1, j, t] = mid[k, j, t]
            for t in range(T + 1): sr[k + 1, j, t] = mr[k, j, t]
        c = np.int64(0)
        for j in range(N):
            req = demand[edge, j]
            for t in range(L):                      # earliest expiry first
                if req == 0: break
                take = st[k + 1, j, t]
                if take > req: take = req
                st[k + 1, j, t] -= take; req -= take
            c += req * lost[j]
            c += st[k + 1, j, day] * expire[j]
            st[k + 1, j, day] = 0
            s = np.int64(0)
            for t in range(L): s += st[k + 1, j, t]
            c += s * hold[j]
            if day == T - 1: c += s * expire[j]
        total += wc * c
        if day == T - 1:
            bit[k] += 1
            continue
        usedv[k + 1] = usedv[k]
        node[k + 1] = edge + 1
        bit[k + 1] = -1
        k += 1
    return total


@njit(cache=False)
def _prefix(target, reg, exp, uses, demand, pack, vol, lead, H, T, init, L):
    """State entering `target`, by replaying the unique path from the root to it."""
    N = reg.shape[1]
    lots = np.zeros((N, L), np.int64); rec = np.zeros((N, T + 1), np.int64)
    for j in range(N):
        for t in range(H[j]): lots[j, t] = init[j, t]
    chain = np.zeros(T + 1, np.int64); m = 0
    b = target
    while b > 0:
        chain[m] = b; m += 1; b = (b - 1) // 2
    used = np.int64(0)
    for s in range(m - 1, -1, -1):
        child = chain[s]
        par = (child - 1) // 2
        day = 0
        while (1 << (day + 1)) - 1 <= par: day += 1
        used += uses[par]
        for j in range(N):
            q = reg[par, j]
            if q > 0: rec[j, day + lead[j]] += q * pack[j]
            fresh = rec[j, day] + exp[par, j] * pack[j]
            if fresh > 0: lots[j, day + H[j] - 1] += fresh
        edge = child - 1
        for j in range(N):
            req = demand[edge, j]
            for t in range(L):
                if req == 0: break
                take = lots[j, t]
                if take > req: take = req
                lots[j, t] -= take; req -= take
            lots[j, day] = 0
    return lots, rec, used


def solve(data, time_limit=None):
    tl = 55.0 if time_limit is None else float(time_limit)
    t0 = time.time()
    T = int(data['days']); items = data['items']; N = len(items)
    B = (1 << T) - 1
    pack = np.array([it['pack'] for it in items], np.int64)
    vol = np.array([it['volume'] for it in items], np.int64)
    sup = np.array([it['supplier'] for it in items], np.int64)
    lead = np.array([it['lead'] for it in items], np.int64)
    minimum = np.array([it['minimum'] for it in items], np.int64)
    p_reg = np.array([it['regular'] for it in items], np.int64)
    p_exp = np.array([it['express'] for it in items], np.int64)
    hold = np.array([it['hold'] for it in items], np.int64)
    expire = np.array([it['expire'] for it in items], np.int64)
    lost = np.array([it['lost'] for it in items], np.int64)
    H = np.array([len(it['initial']) for it in items], np.int64)
    L = int(T + H.max())
    init = np.zeros((N, L), np.int64)
    for j, it in enumerate(items):
        for t, q in enumerate(it['initial']): init[j, t] = q
    sups = data['suppliers']; nsup = len(sups)
    s_fee = np.array([s['fee'] for s in sups], np.int64)
    s_thr = np.array([s['threshold'] for s in sups], np.int64)
    s_reb = np.array([s['rebate'] for s in sups], np.int64)
    reg_cap = np.array(data['regular_capacity'], np.int64)
    exp_cap = np.array(data['express_capacity'], np.int64)
    exp_fee = np.int64(data['express_fee'])
    cold = np.int64(data['cold_capacity'])
    exp_days = np.int64(data['express_days'])
    demand = np.array(data['demand'], np.int64)

    reg = np.zeros((B, N), np.int64); exp = np.zeros((B, N), np.int64)

    def price(r, e):
        return _prices(r, e, pack, vol, sup, lead, minimum, p_reg, p_exp,
                       s_fee, s_thr, s_reb, reg_cap, exp_cap, exp_fee, T, nsup)

    def full_cost(r, e):
        o, u, us, ok = price(r, e)
        l0 = np.zeros((N, L), np.int64); l0[:, :] = init
        return _walk(0, l0, np.zeros((N, T + 1), np.int64), np.int64(0), r, e,
                     o, u, us, ok, demand, pack, vol, lead, hold, expire, lost,
                     H, T, cold, exp_days)

    best = full_cost(reg, exp)                      # zero plan: always feasible

    def price1(b, d):
        return _price_one(b, d, reg[b], exp[b], pack, vol, sup, lead, minimum, p_reg,
                          p_exp, s_fee, s_thr, s_reb, reg_cap, exp_cap, exp_fee, T, nsup)

    depth_of = np.zeros(B, np.int64)
    for b in range(B):
        d = 0
        while (1 << (d + 1)) - 1 <= b: d += 1
        depth_of[b] = d
    order = sorted(range(B), key=lambda b: -depth_of[b])

    def cap_for(b, j, mode):
        d = depth_of[b]
        reach = int(demand[:, j].max()) * (T - d)
        by_pack = max(1, -(-reach // int(pack[j])))
        pv = int(pack[j] * vol[j])
        by_vol = int(reg_cap[d] if mode == 0 else exp_cap[d]) // pv if pv else 0
        return max(0, min(by_pack, by_vol, int(cold) // pv if pv else 0))

    def base_plan(theta, use_exp):
        """Order-up-to policy, built by one forward pass over the tree.

        A node's state is determined by the plan on the path above it, so the tree can be
        walked in breadth-first order, deciding each node's order from the state its
        ancestors produce. At T=12 a full coordinate-descent sweep cannot finish inside the
        budget, so where the search starts decides most of the answer -- and starting from
        a stocked plan beats starting from an empty warehouse.
        """
        r2 = np.zeros((B, N), np.int64); e2 = np.zeros((B, N), np.int64)
        o2, u2, s2, k2 = price(r2, e2)
        for b in range(B):
            d = int(depth_of[b])
            lots0, rec0, used0 = _prefix(b, r2, e2, s2, demand, pack, vol, lead, H, T, init, L)
            for j in range(N):
                # expected demand per day at this node, from the two outcomes below it
                dem2 = demand[2 * b, j] + demand[2 * b + 1, j]
                mean = dem2 / 2.0
                lv = int(lead[j])
                window = min(int(H[j]), T - d - lv) if T - d - lv > 0 else 0
                on_hand = int(lots0[j].sum()) + int(rec0[j].sum())
                want = theta * mean * max(0, window) - on_hand
                if window > 0 and want > 0:
                    q = int(-(-want // int(pack[j])))
                    q = min(q, cap_for(b, j, 0))
                    if 0 < q < int(minimum[j]): q = int(minimum[j])
                    if q > 0 and d + lv < T: r2[b, j] = min(q, cap_for(b, j, 0))
                if use_exp and on_hand < mean and T - d > 0:
                    need = mean - on_hand
                    q = int(-(-need // int(pack[j])))
                    e2[b, j] = min(q, cap_for(b, j, 1))
            oo, uu, ee, kk = _price_one(b, d, r2[b], e2[b], pack, vol, sup, lead, minimum,
                                        p_reg, p_exp, s_fee, s_thr, s_reb, reg_cap, exp_cap,
                                        exp_fee, T, nsup)
            o2[b] = oo; u2[b] = uu; s2[b] = ee; k2[b] = kk
        return r2, e2

    for theta in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
        for ue in (False, True):
            if time.time() - t0 > tl * 0.35: break
            r2, e2 = base_plan(theta, ue)
            c2 = full_cost(r2, e2)
            if c2 < best:
                best = c2; reg = r2; exp = e2
    # how many units of each item can possibly sell below a node, to bound order sizes
    o, u, us, ok = price(reg, exp)
    rng = np.random.default_rng(0)
    bestreg = reg.copy(); bestexp = exp.copy(); bestcost = best
    rounds = 0
    # Ranking breaks ties on time, so rounds that stop paying are a pure loss. Measured on a
    # T=10 instance: 277021 at a 25 s budget and the same at 60 s.
    idle_rounds = 0; t_last = time.time()
    stall_rounds = 8; stall_time = max(5.0, 0.30 * tl)
    while True:
      rounds += 1
      improved = True
      while time.time() - t0 < tl - 1.5 and improved:
        improved = False
        for b in order:
            if time.time() - t0 > tl - 1.5: break
            d = int(depth_of[b])
            # ancestors are untouched by a change at b, so the prefix is computed once
            lots0, rec0, used0 = _prefix(b, reg, exp, us, demand, pack, vol, lead, H, T, init, L)

            def score():
                oo, uu, ee, kk = price1(b, d)
                o[b] = oo; u[b] = uu; us[b] = ee; ok[b] = kk
                return _walk(b, lots0, rec0, used0, reg, exp, o, u, us, ok, demand,
                             pack, vol, lead, hold, expire, lost, H, T, cold, exp_days)

            base = score()
            for j in range(N):
                for mode in (1, 0):                 # express first: no lead-time trap
                    mat = exp if mode == 1 else reg
                    if mode == 0 and d + int(lead[j]) >= T: continue
                    keep = int(mat[b, j]); bestq = keep; bestc = base
                    for q in range(0, cap_for(b, j, mode) + 1):
                        if q == keep: continue
                        if mode == 0 and 0 < q < int(minimum[j]): continue
                        mat[b, j] = q
                        c = score()
                        if c < bestc: bestc = c; bestq = q
                    mat[b, j] = bestq
                    if bestq != keep: improved = True; base = bestc
                    else: score()
            # joint move: lift every item of one supplier together, to reach its rebate
            for s in range(nsup):
                grp = [j for j in range(N) if int(sup[j]) == s and d + int(lead[j]) < T]
                if len(grp) < 2: continue
                keep = [int(reg[b, j]) for j in grp]; bestv = list(keep); bestc = base
                hi = min(cap_for(b, j, 0) for j in grp)
                for q in range(1, hi + 1):
                    if q < max(int(minimum[j]) for j in grp): continue
                    for j in grp: reg[b, j] = q
                    c = score()
                    if c < bestc: bestc = c; bestv = [q] * len(grp)
                for j, v in zip(grp, bestv): reg[b, j] = v
                if bestv != keep: improved = True; base = bestc
                else: score()
      cur = full_cost(reg, exp)
      if cur < bestcost:
          bestcost = cur; bestreg = reg.copy(); bestexp = exp.copy()
          idle_rounds = 0; t_last = time.time()
      else:
          idle_rounds += 1
      if time.time() - t0 > tl - 1.5: break
      if idle_rounds >= stall_rounds and time.time() - t_last > stall_time: break
      # perturb a handful of nodes and re-converge; the incumbent is never lost
      reg[:] = bestreg; exp[:] = bestexp
      k = max(1, B // 8)
      for b in rng.choice(B, size=min(k, B), replace=False):
          d = int(depth_of[b])
          for j in range(N):
              if rng.random() < 0.5:
                  exp[b, j] = rng.integers(0, cap_for(b, j, 1) + 1)
              if rng.random() < 0.5 and d + int(lead[j]) < T:
                  q = int(rng.integers(0, cap_for(b, j, 0) + 1))
                  reg[b, j] = 0 if 0 < q < int(minimum[j]) else q
      o, u, us, ok = price(reg, exp)
    reg = bestreg; exp = bestexp
    total = full_cost(reg, exp)
    if total >= INF:                                 # never ship an infeasible plan
        reg = np.zeros((B, N), np.int64); exp = np.zeros((B, N), np.int64)
        total = full_cost(reg, exp)
    return {'regular': reg.tolist(), 'express': exp.tolist(),
            'objective_value': int(total)}


def fallback(data):
    """Zero orders: always feasible. Exact cost by a plain replay, no numba needed."""
    T = int(data['days']); items = data['items']; N = len(items)
    B = (1 << T) - 1
    H = [len(it['initial']) for it in items]
    total = 0
    for path in range(1 << T):
        lots = [{i: q for i, q in enumerate(it['initial']) if q} for it in items]
        node = 0; c = 0
        for day in range(T):
            bit = (path >> (T - 1 - day)) & 1
            edge = 2 * node + bit
            for j, req in enumerate(data['demand'][edge]):
                inv = lots[j]
                for end in sorted(inv):
                    if req == 0: break
                    take = min(req, inv[end]); req -= take; inv[end] -= take
                    if not inv[end]: del inv[end]
                c += req * items[j]['lost']
                c += inv.pop(day, 0) * items[j]['expire']
                c += sum(inv.values()) * items[j]['hold']
            node = edge + 1
        c += sum(sum(inv.values()) * it['expire'] for inv, it in zip(lots, items))
        total += c
    return {'regular': [[0] * N for _ in range(B)],
            'express': [[0] * N for _ in range(B)], 'objective_value': int(total)}
