"""Search patterns that measured better than the obvious alternatives.

`ranked_restarts` is the one worth remembering. Which construction rule wins depends on the
instance -- on a shuttle-routing problem the rule that maximises riders moved per
vehicle-minute ignores cost entirely and still beat the cost-aware rules 49428 to 56254
where waiting was weighted heavily, and lost on another instance of the same problem.
Fixed choices swung 5-11% either way. Running every rule once, ranking them by what they
actually produced, and spending the restarts on the best two or three was best or
near-best on each instance tried.

The other lesson in here is negative and cost two attempts to learn: splitting a budget
across restarts of a search that keeps improving is worse than one long run (0.9559 for
one run against 0.9369 for 32 on an orienteering instance). Restarts pay when a
construction is cheap and its outcome varies; they do not pay for an iterated local search
that is still climbing when the budget ends.
"""
import time


def ranked_restarts(rules, construct, score, deadline, rng, pool_size=3, weight_best=3):
    """Run each rule once, rank by result, then spend what is left on the best few.

    `construct(rule, rng)` returns a candidate or None (None = not feasible, not usable).
    `score(cand)` returns a number to minimise.
    """
    best = None; best_v = float('inf'); scored = {}
    for rule in rules:
        c = construct(rule, None)
        if c is None: continue
        v = score(c)
        if rule not in scored or v < scored[rule]: scored[rule] = v
        if v < best_v: best, best_v = c, v
    if not scored:                                   # nothing feasible yet: keep trying
        pool = list(rules)
    else:
        rank = sorted(scored, key=lambda r: scored[r])
        pool = rank[:1] * weight_best + rank[1:pool_size]
    while time.time() < deadline:
        c = construct(pool[rng.randrange(len(pool))], rng)
        if c is None: continue
        v = score(c)
        if v < best_v: best, best_v = c, v
    return best, best_v


def ruin_and_recreate(start, score, ruin, recreate, deadline, rng, give_up_after=None):
    """Remove part of a solution and rebuild that part exactly. Keep only improvements.

    Worth trying, and worth abandoning quickly: on a set partitioning instance 27000 moves
    removing 2 to 12 columns and re-tiling the freed rows exactly improved nothing at all,
    which is itself the useful finding -- the incumbent was locally optimal in a strong
    sense and the budget was better spent elsewhere.
    """
    cur, cur_v = start, score(start)
    tried = improved = 0
    while time.time() < deadline:
        tried += 1
        part = ruin(cur, rng)
        cand = recreate(cur, part, rng)
        if cand is None: continue
        v = score(cand)
        if v < cur_v:
            cur, cur_v = cand, v; improved += 1
        elif give_up_after and tried >= give_up_after and improved == 0:
            break
    return cur, cur_v, tried, improved


def stall_watch(budget, min_events=6, idle_fraction=0.35, floor=5.0):
    """Track whether a search has flatlined, so it can be stopped before the budget ends.

    The ranking breaks ties on a normalised time and ties are the rule near the top of a
    leaderboard, so time spent after the last improvement costs the tie-break and buys
    nothing. Measured at a 60 s budget, with every objective unchanged:

        routing (OR-Tools guided local search)   54.2 s -> 28.4 s
        set partitioning (depth-first dive)      56.8 s -> 32.0 s
        perishables (perturb and reconverge)     54.9 s -> 28.5 s

    The guard is the idle stretch, not the event count. A guided local search accepts worse
    solutions on purpose, and after the last improvement it reports only about a dozen more,
    so a high count threshold never fires at all. And the rule must be able to not fire:
    on three of the eight problems the search is still improving when the budget ends, and
    there it stays quiet and the full budget is used.

        w = stall_watch(budget)
        ...
        if w.update(objective): ...      # returns True when it is time to stop
    """
    idle = max(floor, idle_fraction * budget)

    class _W:
        def __init__(self):
            self.best = None; self.since = 0; self.t_last = time.time(); self.fired = False

        def update(self, value):
            if self.best is None or value < self.best:
                self.best = value; self.since = 0; self.t_last = time.time()
                return False
            self.since += 1
            if self.since >= min_events and time.time() - self.t_last > idle:
                self.fired = True
            return self.fired

    return _W()
