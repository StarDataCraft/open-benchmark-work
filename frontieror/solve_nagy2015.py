"""VRP with divisible deliveries and pickups.

Each customer has a delivery and a pickup request, each served whole but possibly on
different visits, so the problem is routed over 2n expanded nodes. A vehicle leaves the
depot carrying only delivery goods and returns carrying only pickups, which forces every
route to serve all its deliveries before any pickup -- modelled as a phase dimension that
counts pickups already made and must be zero at every delivery node. With that ordering
the load bound reduces to two independent capacities, one per leg.
"""
import time
import numpy as np
from ortools.constraint_solver import routing_enums_pb2, pywrapcp

def _parts(data):
    cs = data['customers']
    n = len(cs)
    dm = np.array(data['distance_matrix'], dtype=np.int64)
    deliv = np.zeros(n + 1, dtype=np.int64); pick = np.zeros(n + 1, dtype=np.int64)
    for c in cs:
        deliv[c['id']] = c['delivery_demand']; pick[c['id']] = c['pickup_demand']
    return n, dm, deliv, pick, int(data['vehicle_capacity'])


def _stall_stop(routing, budget, min_solutions=6, idle_fraction=0.35, floor=5.0):
    """Finish the search once it has clearly flatlined, and report whether it did.

    Ranking breaks ties on a normalised time, and ties are the rule near the top of this
    leaderboard, so a budget spent after the last improvement is a pure loss. On this
    instance the last improvement lands at 3.1 s of 50; stopping on a stall takes the run
    from 50 s to 22 s with the objective unchanged at 13397.

    Guided local search accepts worse solutions on purpose, so the guard is the idle
    stretch, not the number of solutions seen -- after the last improvement only about a
    dozen more are reported, which is why a high count threshold never fires.
    """
    st = {'best': None, 'since': 0, 't_last': time.time(), 'fired': False}
    idle = max(floor, idle_fraction * budget)

    def cb():
        v = routing.CostVar().Max()
        if st['best'] is None or v < st['best']:
            st['best'] = v; st['since'] = 0; st['t_last'] = time.time(); return
        st['since'] += 1
        if st['since'] >= min_solutions and time.time() - st['t_last'] > idle:
            st['fired'] = True
            routing.solver().FinishCurrentSearch()

    routing.AddAtSolutionCallback(cb)
    return st

def _attempt(data, tl, combined):
    t0 = time.time()
    n, dm, deliv, pick, C = _parts(data)
    N = 2 * n + 1                                    # 0 depot, 1..n delivery, n+1..2n pickup
    cust = np.zeros(N, dtype=np.int64)
    cust[1:n + 1] = np.arange(1, n + 1)
    cust[n + 1:] = np.arange(1, n + 1)
    # the lower bound on routes is not enough: at the bound the first-solution
    # heuristics find nothing at all (126 vehicles -> no solution, 160 -> 13397),
    # because single demands run to 194 against a capacity of 200 and the packing is
    # nearly tight. Spare vehicles cost nothing: unused ones stay at the depot.
    need = int(max(np.ceil(deliv.sum() / C), np.ceil(pick.sum() / C)))
    veh = int(need * 1.35) + 10
    mgr = pywrapcp.RoutingIndexManager(N, veh, 0)
    r = pywrapcp.RoutingModel(mgr)
    def dist(a, b):
        return int(dm[cust[mgr.IndexToNode(a)], cust[mgr.IndexToNode(b)]])
    cb = r.RegisterTransitCallback(dist)
    r.SetArcCostEvaluatorOfAllVehicles(cb)
    if combined:
        # Combined cargo on board, which is what the statement asks: a vehicle leaves holding
        # its route's deliveries, drops delivery goods and takes on pickups along the way, and
        # the total must never exceed C. Deliveries and pickups may interleave freely -- nothing
        # requires linehauls first. The start cumul is left free and pinned by making the end
        # cumul equal the pickups collected.
        #
        # The restricted model that forced all deliveries before all pickups was validated on
        # one instance, where it happened to cost nothing (13397 against 13413). Across the
        # public set it costs a great deal: 0.8712 against 0.9515 on instance 2 and 0.8166
        # against 0.8919 on instance 4.
        def _load(i):
            nd = mgr.IndexToNode(i)
            if nd == 0: return 0
            c = int(cust[nd])
            return -int(deliv[c]) if nd <= n else int(pick[c])
        lcb = r.RegisterUnaryTransitCallback(_load)
        r.AddDimensionWithVehicleCapacity(lcb, 0, [C] * veh, False, 'Load')
        pcb = r.RegisterUnaryTransitCallback(
            lambda i: int(pick[cust[mgr.IndexToNode(i)]]) if mgr.IndexToNode(i) > n else 0)
        r.AddDimensionWithVehicleCapacity(pcb, 0, [C] * veh, True, 'Pick')
        load = r.GetDimensionOrDie('Load'); pk = r.GetDimensionOrDie('Pick')
        sv = r.solver()
        for v in range(veh):
            sv.Add(load.CumulVar(r.End(v)) == pk.CumulVar(r.End(v)))
        # The one ordering rule the formulation does impose, and the only one: no arc from a
        # customer's backhaul node straight to its own linehaul node. The two are co-located, so
        # that arc would be a degenerate second stop at the same place. It is constraint 15 in
        # the checker, and leaving it out makes the answer infeasible on three of five public
        # instances -- which is how much narrower it is than "all deliveries before all pickups".
        for cst in range(1, n + 1):
            sv.Add(r.NextVar(mgr.NodeToIndex(n + cst)) != mgr.NodeToIndex(cst))
    else:
        # The restricted model: all deliveries before all pickups on a route. It asks for
        # more than the statement does and costs real score where mixing pays, but its first
        # solution comes in about a second where the free model needs tens of seconds, so it
        # is what guarantees an answer at a small budget.
        dcb = r.RegisterUnaryTransitCallback(
            lambda i: int(deliv[cust[mgr.IndexToNode(i)]]) if 1 <= mgr.IndexToNode(i) <= n else 0)
        r.AddDimensionWithVehicleCapacity(dcb, 0, [C] * veh, True, 'Deliv')
        pcb = r.RegisterUnaryTransitCallback(
            lambda i: int(pick[cust[mgr.IndexToNode(i)]]) if mgr.IndexToNode(i) > n else 0)
        r.AddDimensionWithVehicleCapacity(pcb, 0, [C] * veh, True, 'Pick')
        fcb = r.RegisterUnaryTransitCallback(lambda i: 1 if mgr.IndexToNode(i) > n else 0)
        r.AddDimension(fcb, 0, N, True, 'Phase')
        ph = r.GetDimensionOrDie('Phase')
        for node in range(1, n + 1):
            ph.CumulVar(mgr.NodeToIndex(node)).SetMax(0)

    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.SAVINGS
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromSeconds(int(max(1, tl - (time.time() - t0) - 3)))
    _stall = _stall_stop(r, float(tl))
    sol = r.SolveWithParameters(p)
    if sol is None:
        return {'objective_value': float('inf'), 'routes': [], 'routes_detailed': []}
    routes, detailed, total = [], [], 0
    for v in range(veh):
        i = r.Start(v)
        if r.IsEnd(sol.Value(r.NextVar(i))): continue
        seq, det = [0], [{'node': 0, 'role': 'depot', 'customer': 0, 'quantity': 0}]
        prev = 0
        while not r.IsEnd(i):
            nd = mgr.IndexToNode(i)
            if nd != 0:
                seq.append(int(nd))
                c = int(cust[nd])
                if nd <= n:
                    det.append({'node': int(nd), 'role': 'linehaul', 'customer': c,
                                'quantity': int(deliv[c])})
                else:
                    det.append({'node': int(nd), 'role': 'backhaul', 'customer': c,
                                'quantity': int(pick[c])})
                total += int(dm[cust[prev], c]); prev = nd
            i = sol.Value(r.NextVar(i))
        total += int(dm[cust[prev], 0])
        seq.append(0); det.append({'node': 0, 'role': 'depot', 'customer': 0, 'quantity': 0})
        routes.append(seq); detailed.append(det)
    return {'objective_value': float(total), 'routes': routes, 'routes_detailed': detailed,
            '_vehicles_used': len(routes), '_vehicles_offered': veh}


def solve(data, time_limit=None):
    """Guarantee an answer first, then try for a better one.

    The model the statement actually describes -- combined cargo on board, deliveries and
    pickups interleaving freely -- is worth 5% on average, but its first solution takes tens
    of seconds, and at a 6, 10 or 25 s budget it produces nothing at all, which scores zero.
    The restricted model answers in about a second. So the restricted one runs first for a
    small slice, and the free one gets the rest; the better feasible answer ships.
    """
    tl = 60.0 if time_limit is None else float(time_limit)
    t0 = time.time()
    safe = _attempt(data, max(1.0, min(0.30 * tl, 12.0)), combined=False)
    left = tl - (time.time() - t0) - 0.3
    best = safe if safe and safe['objective_value'] < float('inf') else None
    if left > 4.0:
        free = _attempt(data, left, combined=True)
        if free and free['objective_value'] < float('inf') and (
                best is None or free['objective_value'] < best['objective_value']):
            best = free
    if best is None:
        best = {'objective_value': float('inf'), 'routes': [], 'routes_detailed': []}
    return best


def fallback(data):
    out = _attempt(data, 10.0, combined=False)
    return out or {'objective_value': float('inf'), 'routes': [], 'routes_detailed': []}
