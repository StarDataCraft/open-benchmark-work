"""Build edge-case instances for the fields a public instance leaves unexercised.

The public instance is one sample. Anything optional in the schema may be absent from it
and present in the private ones, and a solver that was only ever run on the public instance
has not been tested on those paths at all. On this benchmark that gap was worth a whole
problem: hoffman1993's base constraints are null in public, and the solver was reading them
with field names that do not exist.

Cases worth building for any problem: a feature switched off entirely (no express days), a
dimension at its minimum (shelf life 1, fleet of one, capacity of one), a parameter that
makes a whole decision illegal (lead time past the horizon), more than one of something the
public instance has one of (three suppliers), a resource bound that actually binds, and
events at the very last permitted moment.

Keep an eye on whether the instance you built is feasible at all: a cold-storage bound below
the initial stock makes one that no plan can satisfy, and that reads as a solver failure.
"""
import json
import random


def stocksim(T=6, N=3, H=3, lead=1, express_days=2, nsup=1, seed=0, cold=40):
    r = random.Random(seed)
    items = [dict(initial=[0] * (H - 1) + [r.randint(0, 2)], pack=2, volume=1, supplier=j % nsup,
                  lead=lead, minimum=1, regular=3, express=6, hold=1, expire=2, lost=12)
             for j in range(N)]
    need = sum(sum(it['initial']) * it['volume'] for it in items)
    return dict(days=T, cold_capacity=max(cold, need + 2), regular_capacity=[30] * T,
                express_capacity=[12] * T, express_days=express_days, express_fee=2,
                suppliers=[dict(fee=2, threshold=3, rebate=1) for _ in range(nsup)], items=items,
                demand=[[r.randint(0, 4) for _ in range(N)] for _ in range(2 * ((1 << T) - 1))])


def shuttle(M=3, cap=5, J=3, R=5, T=40, seed=0, arrivals_at_deadline=False):
    r = random.Random(seed)
    routes = []
    for _ in range(R):
        k = r.randint(1, min(3, J)); stops = r.sample(range(J), k); rt = []; c = 0
        for _ in stops: c += r.randint(2, 6); rt.append(c)
        routes.append(dict(stops=stops, ride_times=rt, duration=c + r.randint(2, 5)))
    seen = set()
    for rt in routes: seen.update(rt['stops'])
    for j in range(J):                      # every stop must be reachable by some route
        if j not in seen:
            routes[0]['stops'].append(j)
            routes[0]['ride_times'].append(routes[0]['ride_times'][-1] + 3)
            routes[0]['duration'] += 4
    times = [0, T] if arrivals_at_deadline else [0]
    return dict(fleet_size=M, capacity=cap, wait_weight=2, ride_weight=1, last_departure=T,
                arrivals=[dict(time=t, counts=[r.randint(0, 2) for _ in range(J)]) for t in times],
                routes=routes)


CASES = {
    'stock_no_express':       lambda: stocksim(express_days=0, seed=1),
    'stock_shelf_life_one':   lambda: stocksim(H=1, seed=2),
    'stock_lead_beyond':      lambda: stocksim(T=5, N=2, lead=5, seed=3),
    'stock_three_suppliers':  lambda: stocksim(N=6, nsup=3, seed=4),
    'stock_tight_cold':       lambda: stocksim(cold=0, seed=5),
    'wang_fleet_one':         lambda: shuttle(M=1, cap=4, R=4, seed=11),
    'wang_capacity_one':      lambda: shuttle(cap=1, seed=12),
    'wang_arrival_deadline':  lambda: shuttle(M=4, cap=6, seed=13, arrivals_at_deadline=True),
    'wang_single_stop':       lambda: shuttle(M=2, J=2, R=3, T=30, seed=14),
}

if __name__ == '__main__':
    import sys, os
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(out, exist_ok=True)
    for name, build in CASES.items():
        json.dump(build(), open(os.path.join(out, name + '.json'), 'w'))
        print('wrote', name)
