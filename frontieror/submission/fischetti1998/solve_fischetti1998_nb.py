"""Orienteering: pick the subset of cities whose prizes sum highest, subject to a
closed-tour travel-time budget.

The routing library's insertion is driven by travel cost rather than prize and tops out
near 0.81 of the reference even though it fills the budget exactly: it picks the wrong
cities, not bad tours. This is an iterated local search that inserts by prize per unit of
extra travel, shortens with 2-opt to free budget, inserts again, and perturbs by removing
a random run of cities. Plainness is deliberate -- Or-opt (0.933), removing the least
efficient cities instead of a random run (0.929) and restarts from scratch (0.938) all
measured worse than this (0.955) inside 60 s.

Restricting insertion positions and 2-opt partners to each city's K nearest neighbours was
tried too, and rejected. It is 10x faster per iteration (3300 against 320 a second at
n=500) and looked like a win in isolation -- mean 0.9466 against 0.9353 over three seeds --
but through the real harness it scores 0.9385 against this kernel's 0.9530, reproducibly.
The isolated comparison was unfair: it gave the full-scan baseline fewer iterations than the
solver actually gives it. The restriction caps reachable quality, because a high-prize
distant city can never be inserted, and the full scan is still improving at the iteration
counts the budget allows rather than saturating. Kept in op_numba2.py as a recorded result.

The hot loop is numba-jitted rather than C: the sandbox runs `python solve.py` from a
read-only folder, so a binary built elsewhere cannot be shipped.
"""
import time
import numpy as np
from op_numba import run

def _matrix(data):
    n = data['n']
    prizes = np.zeros(n + 1, dtype=np.int64)
    for k, v in data['prizes'].items():
        prizes[int(k)] = int(v)
    T = np.zeros((n + 1, n + 1), dtype=np.int64)
    for k, v in data['travel_times'].items():
        i, j = k.strip('()').split(',')
        i, j = int(i), int(j)
        T[i, j] = T[j, i] = int(v)
    return n, prizes, T

def _pack(order, prizes, T, best, blen, n):
    tour = [order[int(best[k])] for k in range(blen)]
    tour = tour + [tour[0]]
    visited = tour[:-1]
    edges = [[tour[k], tour[k + 1]] for k in range(len(tour) - 1)]
    return {'objective_value': float(sum(int(prizes[v]) for v in visited)),
            'visited_nodes': [int(v) for v in visited],
            'edges': [[int(a), int(b)] for a, b in edges],
            'tour': [int(v) for v in tour]}

def solve(data, time_limit=None):
    tl = 56.0 if time_limit is None else float(time_limit)
    t0 = time.time()
    n, prizes, T = _matrix(data)
    depot = int(data.get('depot', 1))
    budget = int(data['t0'])
    order = [depot] + [v for v in range(1, n + 1) if v != depot]
    P = np.ascontiguousarray(prizes[order]).astype(np.int64)
    M = np.ascontiguousarray(T[np.ix_(order, order)]).astype(np.int64)
    run(P, M, n, budget, 1, 12345)                         # pays the JIT once
    # Calibrate, then make ONE long run: each call to run() starts its own search from
    # scratch, so splitting the budget into chunks throws away the progress of each.
    t1 = time.time()
    cal = 200
    sc, blen, best = run(P, M, n, budget, cal, 12345)
    rate = cal / max(1e-6, time.time() - t1)
    out = _pack(order, prizes, T, best, blen, n)
    left = tl - (time.time() - t0) - 0.3
    if left > 0.5:
        # Plan for 70% of what the rate says fits. The risk is not the margin at the end
        # but the rate itself: a short probe can over-estimate it, and the single long run
        # then overruns, which scores zero. Under-planning costs about half a percent.
        iters = max(100, int(rate * left * 0.7))
        sc2, blen2, best2 = run(P, M, n, budget, iters, 12345)
        if sc2 > out['objective_value']:
            out = _pack(order, prizes, T, best2, blen2, n)
    return out
