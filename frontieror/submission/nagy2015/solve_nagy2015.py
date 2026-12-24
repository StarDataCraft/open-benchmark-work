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

def solve(data, time_limit=None):
    tl = 60.0 if time_limit is None else float(time_limit)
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
    dcb = r.RegisterUnaryTransitCallback(
        lambda i: int(deliv[cust[mgr.IndexToNode(i)]]) if 1 <= mgr.IndexToNode(i) <= n else 0)
    r.AddDimensionWithVehicleCapacity(dcb, 0, [C] * veh, True, 'Deliv')
    pcb = r.RegisterUnaryTransitCallback(
        lambda i: int(pick[cust[mgr.IndexToNode(i)]]) if mgr.IndexToNode(i) > n else 0)
    r.AddDimensionWithVehicleCapacity(pcb, 0, [C] * veh, True, 'Pick')
    # phase: counts pickups already served; must still be 0 at every delivery node
    fcb = r.RegisterUnaryTransitCallback(lambda i: 1 if mgr.IndexToNode(i) > n else 0)
    r.AddDimension(fcb, 0, N, True, 'Phase')
    ph = r.GetDimensionOrDie('Phase')
    for node in range(1, n + 1):
        ph.CumulVar(mgr.NodeToIndex(node)).SetMax(0)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.SAVINGS
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromSeconds(int(max(1, tl - (time.time() - t0) - 3)))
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
