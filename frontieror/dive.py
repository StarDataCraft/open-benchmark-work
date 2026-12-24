"""LP-based diving for set partitioning.

The LP relaxation of a set partitioning problem is tight, and each LP here has at most
100 rows, so it solves in milliseconds. A dive repeatedly solves the LP on what is left,
fixes the column the LP most wants, deletes the rows it covers and every column that
overlaps them, and recurses. Randomising the choice and restarting turns one dive into
a search. General-purpose MIP search does poorly on this: HiGHS finds nothing feasible
in a minute and CP-SAT only reaches 1666 against a reference of 657.
"""
import time, random
import numpy as np
import highspy

def lp_solve(cost, cols, rows_left, cand):
    """LP over columns `cand`, covering exactly the rows in `rows_left`."""
    rmap = {r: i for i, r in enumerate(sorted(rows_left))}
    nr = len(rmap)
    if nr == 0: return [], 0.0
    n = len(cand)
    h = highspy.Highs()
    h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1)
    h.addVars(n, np.zeros(n), np.ones(n))
    h.changeColsCost(n, np.arange(n, dtype=np.int32),
                     np.array([cost[j] for j in cand], dtype=float))
    rowsof = [[] for _ in range(nr)]
    for k, j in enumerate(cand):
        for r in cols[j]:
            if r in rmap: rowsof[rmap[r]].append(k)
    starts, idx = [], []
    for i in range(nr):
        starts.append(len(idx)); idx.extend(rowsof[i])
    h.addRows(nr, np.ones(nr), np.ones(nr), len(idx),
              np.array(starts, dtype=np.int32), np.array(idx, dtype=np.int32), np.ones(len(idx)))
    h.run()
    st = h.getModelStatus()
    if 'ptimal' not in str(st): return None, None
    return np.array(h.getSolution().col_value), h.getObjectiveValue()

def dive(cost, cols, nrows, rng, greedy_p=1.0, deadline=None):
    rows_left = set(range(nrows))
    cand = [j for j in range(len(cols)) if cols[j]]
    chosen = []
    while rows_left:
        if deadline and time.time() > deadline: return None
        x, _ = lp_solve(cost, cols, rows_left, cand)
        if x is None: return None
        # prefer what the LP wants, with a cost-per-row tiebreak
        score = np.array([x[k] - 1e-9 * cost[j] / max(1, len(cols[j])) for k, j in enumerate(cand)])
        if rng.random() > greedy_p:
            top = np.argsort(-score)[:5]
            k = int(top[rng.randrange(len(top))])
        else:
            k = int(np.argmax(score))
        j = cand[k]
        chosen.append(j)
        covered = set(cols[j])
        rows_left -= covered
        cand = [c for c in cand if not (set(cols[c]) & covered)]
        cand = [c for c in cand if set(cols[c]) <= rows_left or not rows_left]
        if rows_left and not cand: return None
    return chosen
