"""Solver skeleton.

Fill in `_feasible` first and `solve` second. `_feasible` is not optional: it is what
stops a hard instance from scoring zero, and on the first real submission two of six
solvers scored zero precisely because they had nothing to fall back on.

Budget discipline:
  - decide early what the mandatory part of the output costs (the part the checker needs
    for every scenario, every customer, every period) and reserve that time before
    spending any of it on search;
  - never break out of the loop that builds a mandatory field. Fill the rest cheaply
    instead.
"""
import time


def _feasible(data):
    """Return a complete, valid solution by the simplest construction that always works.

    Cheap and dependable beats good. This is what ships when the search finds nothing.
    """
    raise NotImplementedError


def solve(data, time_limit=None):
    tl = 55.0 if time_limit is None else float(time_limit)
    t0 = time.time()
    best = _feasible(data)                 # a valid answer exists from the first second
    # ... search, replacing `best` only with something verified complete and better ...
    while time.time() - t0 < tl - 1.0:
        break
    return best


def fallback(data):
    return _feasible(data)
