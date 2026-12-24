"""Orienteering hot loop, JIT-compiled.

The sandbox runs `python solve.py` in a read-only folder with no network, so a C binary
built here cannot be shipped. numba gives the same inner loop at close to C speed, with
the JIT paid once at import.
"""
import numpy as np
from numba import njit

@njit(cache=False, fastmath=True)
def _fill(tour, tlen, used, score, in_tour, P, T, n, budget, noisy, seed):
    s = seed
    while True:
        bi = -1; bp = -1; bv = -1.0
        for c in range(n):
            if in_tour[c] or P[c] <= 0:
                continue
            for p in range(tlen):
                a = tour[p]; b = tour[(p + 1) % tlen]
                d = T[a, c] + T[c, b] - T[a, b]
                if used + d > budget:
                    continue
                dd = d if d > 0 else 0.5
                v = P[c] / dd
                if noisy:
                    s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
                    v *= 1.0 + 0.30 * ((s >> 33) % 1000) / 1000.0
                if v > bv:
                    bv = v; bi = c; bp = p
        if bi < 0:
            break
        for k in range(tlen, bp + 1, -1):
            tour[k] = tour[k - 1]
        tour[bp + 1] = bi
        tlen += 1
        used += T[tour[bp], bi] + T[bi, tour[(bp + 2) % tlen]] - T[tour[bp], tour[(bp + 2) % tlen]]
        score += P[bi]; in_tour[bi] = True
    return tlen, used, score, s

@njit(cache=False, fastmath=True)
def _two_opt(tour, tlen, used, T):
    improved = True
    while improved:
        improved = False
        for i in range(tlen - 1):
            a = tour[i]; b = tour[i + 1]
            for j in range(i + 2, tlen):
                c = tour[j]; d = tour[(j + 1) % tlen]
                if a == d:
                    continue
                delta = T[a, c] + T[b, d] - T[a, b] - T[c, d]
                if delta < 0:
                    x = i + 1; y = j
                    while x < y:
                        t = tour[x]; tour[x] = tour[y]; tour[y] = t
                        x += 1; y -= 1
                    used += delta; improved = True
    return used

@njit(cache=False, fastmath=True)
def _length(tour, tlen, T):
    u = 0
    for i in range(tlen):
        u += T[tour[i], tour[(i + 1) % tlen]]
    return u

@njit(cache=False, fastmath=True)
def run(P, T, n, budget, iters, seed):
    tour = np.zeros(n + 1, dtype=np.int64)
    best = np.zeros(n + 1, dtype=np.int64)
    in_tour = np.zeros(n, dtype=np.bool_)
    tour[0] = 0; tlen = 1; used = 0; score = 0; in_tour[0] = True
    s = seed
    tlen, used, score, s = _fill(tour, tlen, used, score, in_tour, P, T, n, budget, False, s)
    used = _two_opt(tour, tlen, used, T); used = _length(tour, tlen, T)
    tlen, used, score, s = _fill(tour, tlen, used, score, in_tour, P, T, n, budget, False, s)
    bscore = score; blen = tlen; bused = used
    for k in range(tlen):
        best[k] = tour[k]
    it = 0
    while it < iters:
        it += 1
        tlen = blen; used = bused; score = bscore
        for k in range(blen):
            tour[k] = best[k]
        for c in range(n):
            in_tour[c] = False
        for k in range(tlen):
            in_tour[tour[k]] = True
        s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        kk = 3 + (s >> 33) % 12
        if kk >= tlen - 1:
            kk = tlen - 2 if tlen > 3 else 1
        s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        span = tlen - kk
        st = 1 + ((s >> 33) % (span if span > 1 else 1))
        m = 0
        for i in range(tlen):
            if i < st or i >= st + kk:
                tour[m] = tour[i]; m += 1
            else:
                score -= P[tour[i]]; in_tour[tour[i]] = False
        tlen = m
        used = _length(tour, tlen, T)
        used = _two_opt(tour, tlen, used, T); used = _length(tour, tlen, T)
        tlen, used, score, s = _fill(tour, tlen, used, score, in_tour, P, T, n, budget, True, s)
        used = _two_opt(tour, tlen, used, T); used = _length(tour, tlen, T)
        tlen, used, score, s = _fill(tour, tlen, used, score, in_tour, P, T, n, budget, False, s)
        if score > bscore:
            bscore = score; blen = tlen; bused = used
            for k in range(tlen):
                best[k] = tour[k]
    return bscore, blen, best
