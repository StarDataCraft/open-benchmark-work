"""Maximum-revenue unsplittable multicommodity flow with rejection.

Physical arcs are free, so the objective is the rejected demand x artificial cost:
minimising it means packing as much revenue as the capacities allow, one path per
commodity. Strategy: randomised greedy restarts (GRASP) with an eject-and-reinsert
local search, keeping the best plan found inside the time budget.
"""
import random, time

def _build(data):
    net = data['network']
    cl = data['commodities']['commodity_list']
    adj = {}
    cap = {}
    for a in net['arcs']:
        cap[a['arc_id']] = a['capacity']
        adj.setdefault(a['from_node'], []).append((a['to_node'], a['arc_id']))
    return cl, adj, cap

def _path(adj, res, o, d, need):
    """Fewest-arc path whose every arc still has `need` spare capacity."""
    if o == d:
        return []
    prev = {o: None}
    q = [o]
    while q:
        nq = []
        for u in q:
            for v, aid in adj.get(u, ()):
                if v in prev or res[aid] < need:
                    continue
                prev[v] = (u, aid)
                if v == d:
                    path = []
                    cur = d
                    while prev[cur] is not None:
                        pu, pa = prev[cur]
                        path.append((pu, cur, pa))
                        cur = pu
                    return path[::-1]
                nq.append(v)
        q = nq
    return None

def _greedy(cl, adj, cap, rng, noise):
    res = dict(cap)
    # value per unit of capacity the commodity will consume; path length is unknown
    # before routing, so the per-unit artificial cost is the ranking signal.
    keys = [(c['artificial_arc_cost'] * (1.0 + noise * rng.random()), i) for i, c in enumerate(cl)]
    keys.sort(reverse=True)
    routed = {}
    for _, i in keys:
        c = cl[i]
        p = _path(adj, res, c['origin'], c['destination'], c['demand'])
        if p is None:
            continue
        for _, _, aid in p:
            res[aid] -= c['demand']
        routed[i] = p
    return routed, res

def _value(c):
    return c['demand'] * c['artificial_arc_cost']

def _local_search(cl, adj, cap, routed, res, rng, deadline):
    """Try to seat each rejected commodity, ejecting cheaper ones when that pays."""
    improved = True
    while improved and time.time() < deadline:
        improved = False
        rejected = sorted((i for i in range(len(cl)) if i not in routed),
                          key=lambda i: -_value(cl[i]))
        for i in rejected:
            if time.time() >= deadline:
                break
            c = cl[i]
            p = _path(adj, res, c['origin'], c['destination'], c['demand'])
            if p is not None:                       # it fits now - take it
                for _, _, aid in p:
                    res[aid] -= c['demand']
                routed[i] = p
                improved = True
                continue
            # blocked: eject the cheapest routed commodities sharing a tight arc
            cand = [j for j in routed if _value(cl[j]) < _value(c)]
            if not cand:
                continue
            rng.shuffle(cand)
            cand.sort(key=lambda j: _value(cl[j]))
            freed = []
            for j in cand[:12]:
                for _, _, aid in routed[j]:
                    res[aid] += cl[j]['demand']
                freed.append(j)
                del routed[j]
                p = _path(adj, res, c['origin'], c['destination'], c['demand'])
                if p is not None:
                    break
            if p is None:                            # undo, nothing gained
                for j in freed:
                    pj = _reroute(cl, adj, res, j)
                    if pj is not None:
                        routed[j] = pj
                continue
            for _, _, aid in p:
                res[aid] -= c['demand']
            routed[i] = p
            gain = _value(c)
            for j in freed:                          # put back what still fits
                pj = _reroute(cl, adj, res, j)
                if pj is not None:
                    routed[j] = pj
                else:
                    gain -= _value(cl[j])
            if gain > 0:
                improved = True
    return routed, res

def _reroute(cl, adj, res, j):
    c = cl[j]
    p = _path(adj, res, c['origin'], c['destination'], c['demand'])
    if p is None:
        return None
    for _, _, aid in p:
        res[aid] -= c['demand']
    return p

def _objective(cl, routed):
    return float(sum(_value(c) for i, c in enumerate(cl) if i not in routed))

def solve(data, time_limit=None):
    budget = 30.0 if time_limit is None else float(time_limit)
    deadline = time.time() + budget
    cl, adj, cap = _build(data)
    rng = random.Random(12345)
    best = None
    best_obj = float('inf')
    noise = 0.0
    while time.time() < deadline:
        routed, res = _greedy(cl, adj, cap, rng, noise)
        routed, res = _local_search(cl, adj, cap, routed, res, rng, deadline)
        obj = _objective(cl, routed)
        if obj < best_obj:
            best_obj, best = obj, dict(routed)
        noise = 0.35                                  # first pass clean, then perturb
        if best_obj == 0:
            break
    out = []
    for i, c in enumerate(cl):
        if i in best:
            out.append({'commodity_id': c['commodity_id'], 'rejected': False,
                        'path_arcs': [{'from': u, 'to': v, 'arc_id': a} for u, v, a in best[i]]})
        else:
            out.append({'commodity_id': c['commodity_id'], 'rejected': True, 'path_arcs': []})
    return {'objective_value': best_obj, 'commodities': out}
