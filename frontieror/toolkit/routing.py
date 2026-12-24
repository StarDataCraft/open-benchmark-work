"""OR-Tools routing, with the settings that were learned rather than guessed.

Three things cost real time to find out:

1. **Give the fleet slack.** At the theoretical lower bound on vehicles, every first-solution
   heuristic returns nothing at all -- not a poor answer, nothing. On a 199-customer instance
   126 vehicles found no solution and 160 found 13397 immediately. Spare vehicles cost
   nothing: unused ones stay at the depot. Use ceil(bound * 1.35) + 10.

2. **A model that looks infeasible usually is not.** A dial-a-ride model returned status 3
   in zero seconds, which reads as infeasible; the cause was the first-solution heuristic
   failing on tight time windows, not the model. Adding a high-penalty disjunction per
   request let it start, and no node is dropped in the final answer. Always add the escape
   hatch, then check afterwards that nothing was actually dropped.

3. **SAVINGS, then guided local search.** On the same instance SAVINGS reached 13397 while
   PATH_CHEAPEST_ARC reached 13547 and PARALLEL_CHEAPEST_INSERTION 13819. Changing the
   metaheuristic or the vehicle count moved nothing: all SAVINGS configurations landed on
   13397 exactly, which is a plateau of the local search rather than a budget problem.

Also worth knowing: do not add a constraint the statement does not impose. That same
instance was modelled with all deliveries before all pickups; the statement asks only that
combined cargo on board stay within capacity. Modelling it correctly scored 13413 against
the restricted model's 13397 -- the freer model is harder to search -- so the restriction
stayed, but only once it was known to be a choice.
"""
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

DROP_PENALTY = 10 ** 9


def fleet_size(lower_bound, slack=1.35, extra=10):
    return int(lower_bound * slack) + extra


def default_params(seconds, first='SAVINGS', meta='GUIDED_LOCAL_SEARCH'):
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = getattr(routing_enums_pb2.FirstSolutionStrategy, first)
    p.local_search_metaheuristic = getattr(routing_enums_pb2.LocalSearchMetaheuristic, meta)
    p.time_limit.FromSeconds(int(max(1, seconds)))
    return p


def add_escape_hatch(routing, manager, nodes, penalty=DROP_PENALTY):
    """Let the search start even when the first-solution heuristic cannot place everything.

    Call `dropped()` on the answer afterwards: a solution that drops a node is not a
    solution, so it must be reported rather than shipped.
    """
    for nd in nodes:
        routing.AddDisjunction([manager.NodeToIndex(nd)], penalty)


def dropped(routing, manager, solution, nodes):
    out = []
    for nd in nodes:
        idx = manager.NodeToIndex(nd)
        if solution.Value(routing.NextVar(idx)) == idx: out.append(nd)
    return out


def routes_of(routing, manager, solution, n_vehicles):
    out = []
    for v in range(n_vehicles):
        i = routing.Start(v)
        if routing.IsEnd(solution.Value(routing.NextVar(i))): continue
        seq = []
        while not routing.IsEnd(i):
            seq.append(manager.IndexToNode(i))
            i = solution.Value(routing.NextVar(i))
        seq.append(manager.IndexToNode(i))
        out.append(seq)
    return out
