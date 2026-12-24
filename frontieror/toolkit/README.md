# Toolkit

Components extracted from solvers that were measured, not written on spec. Each carries the
measurement that justifies its defaults, because the defaults are the part that was expensive
to learn.

| module | what it is | the finding behind it |
|---|---|---|
| `budget.py` | wall-clock budget with a reservation for output that must always be produced | two solvers scored zero on every private instance by running the mandatory part of their output after the search and breaking out when time ran out |
| `exactcover.py` | bitmask exact cover, most-constrained element first | reaches 1334 in under 3 s on a set partitioning instance where CP-SAT finds nothing in 25 s; seven alternatives measured worse |
| `routing.py` | OR-Tools routing defaults and the drop escape hatch | at the vehicle lower bound every first-solution heuristic returns nothing; a model that looks infeasible usually has a heuristic problem, not a model problem |
| `search.py` | ranked restarts, ruin and recreate | which construction rule wins depends on the instance, and fixed choices swung 5-11%; ranking by what the rules actually produced was best or near-best everywhere |

Each module self-tests: run it directly, or see the calls at the bottom of the commit that
added it. `exactcover` and `routing` were checked against the instances they came from.

Read `../LESSONS.md` first. The single most useful habit in it is running every entry point
at 6, 10 and 25 s as well as 60: a private instance larger than the public one looks, from
inside the solver, exactly like a shorter budget, and that test found three failures that
were invisible at the full budget.
