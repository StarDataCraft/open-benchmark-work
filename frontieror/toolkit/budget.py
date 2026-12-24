"""Time-budget discipline. This is what decides whether a run scores at all.

Two failures, both met in practice, both silent at the full budget:

  1. A run still going when the limit hits scores zero even if it already wrote its answer.
  2. An output missing or truncating a required field is rejected outright, so a worse
     complete answer always beats a better partial one.

The second is the dangerous one, because it looks like a quality problem and is not. Two
solvers scored zero on every private instance by running the mandatory part of the output
after the search, on whatever time was left, and breaking out of that loop when it ran out.
"""
import time


class Budget:
    """Wall-clock budget with a reservation for the output that must always be produced.

        b = Budget(time_limit)
        b.reserve_from_probe(lambda: build_one(unit), n_units, factor=1.35)
        while b.search_time_left():      # search only inside what is left
            ...
        for u in units:                  # then always build every unit
            build_one(u) if b.exact_time_left() else cheap(u)
    """

    def __init__(self, time_limit, tail=0.3):
        self.t0 = time.time()
        self.tl = float(time_limit)
        self.tail = float(tail)          # kept for serialising the answer
        self.reserved = 0.0

    def elapsed(self):
        return time.time() - self.t0

    def left(self):
        return self.tl - self.elapsed()

    def reserve(self, seconds):
        self.reserved = max(self.reserved, float(seconds))
        return self.reserved

    def reserve_from_probe(self, build_one, n_units, factor=1.35, extra=0.0):
        """Time one unit of the mandatory output, reserve what all of them will need."""
        t = time.time()
        build_one()
        per = time.time() - t
        return self.reserve(per * n_units * factor + extra)

    def search_time_left(self):
        return self.left() - self.reserved - self.tail > 0

    def search_deadline(self):
        return self.t0 + self.tl - self.reserved - self.tail

    def exact_time_left(self, margin=0.0):
        """True while there is room for the exact version of one more unit."""
        return self.left() > self.tail + margin


def calibrated_iterations(run, probe_iters, seconds):
    """Calibrate a rate, then make ONE long run.

    Splitting a budget into chunks restarts a search that cannot resume, and costs about
    1.7% on an orienteering instance. Letting a chunked loop watch the clock instead is
    worse still: it removed the 1% run-to-run spread but scored below both ends of it and
    overran the limit once, because a doubling chunk can carry one chunk past the deadline.
    """
    t = time.time()
    out = run(probe_iters)
    rate = probe_iters / max(1e-6, time.time() - t)
    return out, max(1, int(rate * seconds))
