"""Orienteering: pick the subset of cities whose prizes sum highest, subject to a
closed-tour travel-time budget.

The routing library's insertion heuristics are driven by travel cost, not by prize, and
top out near 0.81 of the reference here even though they fill the budget exactly: they
pick the wrong cities, not bad tours. This uses an iterated local search that inserts by
prize per unit of extra travel, shortens with 2-opt to free budget, inserts again, and
perturbs by removing a random run of cities. The hot loop is in C (op.c).
"""
import os, subprocess, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'op')

def _matrix(data):
    n = data['n']
    prizes = np.zeros(n + 1, dtype=np.int64)
    for k, v in data['prizes'].items(): prizes[int(k)] = int(v)
    T = np.zeros((n + 1, n + 1), dtype=np.int64)
    for k, v in data['travel_times'].items():
        i, j = k.strip('()').split(',')
        i, j = int(i), int(j); T[i, j] = T[j, i] = int(v)
    return n, prizes, T

def solve(data, time_limit=None):
    tl = 60.0 if time_limit is None else float(time_limit)
    t0 = time.time()
    n, prizes, T = _matrix(data)
    depot = int(data.get('depot', 1))
    budget = int(data['t0'])
    order = [depot] + [v for v in range(1, n + 1) if v != depot]   # depot first
    P = prizes[order]; M = T[np.ix_(order, order)]
    tmp = tempfile.mkdtemp(); path = os.path.join(tmp, 'in.txt')
    with open(path, 'w') as f:
        f.write(f'{n} {budget}\n')
        f.write(' '.join(map(str, P.tolist())) + '\n')
        np.savetxt(f, M, fmt='%d')
    left = max(1.0, tl - (time.time() - t0) - 1.5)
    r = subprocess.run([BIN, path, str(left)], capture_output=True, text=True,
                       timeout=left + 30)
    lines = r.stdout.strip().split('\n')
    sc, ln, iters = lines[0].split()
    idxs = [int(v) for v in lines[1].split()]
    tour = [order[i] for i in idxs] + [order[idxs[0]]]
    visited = tour[:-1]
    edges = [[tour[k], tour[k + 1]] for k in range(len(tour) - 1)]
    return {'objective_value': float(sum(int(prizes[v]) for v in visited)),
            'visited_nodes': visited, 'edges': edges, 'tour': tour,
            '_iters': int(iters), '_used': int(sum(T[a][b] for a, b in edges)), '_budget': budget}
