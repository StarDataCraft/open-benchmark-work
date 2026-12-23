# FrontierOR Challenge — practice harness

Preparation on the public FrontierOR benchmark (180 literature-grounded OR tasks, CC-BY-4.0,
`frontieror/FrontierOR` on Hugging Face) ahead of Stage 1. Each task ships the organisers'
own `feasibility_check.py`, a Gurobi reference solution and its runtime log, so a solver can
be scored offline exactly the way the contest scores it: feasibility by the official checker,
then the ratio of the objective to the frozen reference.

`harness.py` does that scoring. The Main track runs submissions in a 2 vCPU / 4 GB sandbox
with no network and open-source dependencies only, which is the same budget used here.

## barnhart2000 — unsplittable multicommodity flow with rejection

Physical arcs are free, so the objective is the rejected `demand x artificial_arc_cost`:
minimising it means packing as much revenue as the capacities allow, one path per commodity.

| Approach | tiny | large_1 | time (large_1) |
|---|---|---|---|
| Greedy by per-unit revenue | 1.141 | 1.088 | < 0.1 s |
| GRASP + eject-and-reinsert | 1.000 | 1.076 | 30 s |
| **Path-based set packing (CP-SAT)** | **1.000** | **1.004** | 59 s |
| Gurobi reference (proven optimal) | 1.000 | 1.000 | 699 s |

Ratios are objective / reference; lower is better, 1.000 is the proven optimum.

What made the difference is the formulation, not the search. The arc-based model is what
makes this slow to prove optimal; restricting each commodity to a handful of near-shortest
paths turns it into a small packing MIP over the arc capacities, and CP-SAT closes almost
all of the gap in a minute.

A tuning result worth keeping: widening the candidate path set makes things **worse**, not
better — slack 2 / 8 paths scores 1.0065 at 20 s, while slack 4 / 24 paths scores 1.0180 at
90 s. The extra columns can only help the restricted optimum, but they grow the model faster
than they earn, and the search has less time to find a good incumbent. Coverage is not free.

The remaining gap is the price of restricting the columns at all: at slack 3 the solver's own
lower bound settles at 4958 against a true optimum of 4951, so the optimum uses a path the
restriction excludes. Closing that properly means generating columns dynamically (pricing on
reduced costs), which is the branch-and-price method the source paper uses.
