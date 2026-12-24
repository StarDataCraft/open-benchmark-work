# FrontierOR Challenge — practice harness

Preparation on the public FrontierOR benchmark (180 literature-grounded OR tasks,
CC-BY-4.0, `frontieror/FrontierOR` on Hugging Face) ahead of Stage 1. Each task ships the
organisers' own `feasibility_check.py`, a Gurobi reference solution and its runtime log, so
a solver can be scored offline exactly the way the contest scores it: feasibility by the
official checker, then the ratio of the objective to the frozen reference.

`harness.py` does that scoring. The Main track runs submissions in a 2 vCPU / 4 GB sandbox
with no network, open-source dependencies only, and 60 s per instance — the budget used here.

## Results

Ratio is objective / reference. For the five minimisation problems lower is better and
below 1.000 beats the reference; `fischetti1998` maximises, so there higher is better.

| Problem | | tiny | large_1 | reference |
|---|---|---|---|---|
| `nagy2015` VRP with divisible deliveries and pickups | min | 1.000 | **0.958** | unproven after 3600 s |
| `cordeau2006` Dial-a-ride | min | 1.000 | **0.971** | unproven after 3600 s |
| `bodur2017` Stochastic capacitated facility location | min | 1.000 | 1.001 | optimal, 360 s |
| `barnhart2000` Origin-destination integer multicommodity flow | min | 1.000 | 1.004 | optimal, 699 s |
| `fischetti1998` Orienteering | max | 1.000 | 0.956 | optimal, 44 s |
| `hoffman1993` Set partitioning (crew scheduling) | min | 1.000 | 2.54 | unproven after 3600 s |

Every tiny instance matches the proven optimum. Two large instances beat a reference that
had sixty times the budget.

## What decided each one

**`barnhart2000` — the formulation, not the search.** The arc-based model is what makes
this slow to prove optimal. Restricting each commodity to a handful of near-shortest paths
turns it into a small packing MIP over the arc capacities, and CP-SAT closes almost all of
the gap in a minute: 1.088 greedy, 1.076 with a GRASP, 1.004 path-based. Widening the
candidate path set makes it **worse** (1.018 at slack 4 and 90 s against 1.0065 at slack 2
and 20 s): extra columns grow the model faster than they earn.

**`bodur2017` — one misread constraint.** The capacity rule is that opened capacity must
cover the largest *total* demand over scenarios; reading it as the sum of each customer's
largest demand overshoots total capacity, which made the sampled MIP infeasible and sent
every run into a fallback heuristic. Fixing that single line took the ratio from 1.021 to
1.001. The second stage separates by scenario, so the open set is chosen on a sample (SAA)
and the shipping is then solved exactly for all 1500 scenarios with min-cost flow.

**`nagy2015` — spare vehicles are free.** At the theoretical lower bound of 126 routes
every first-solution heuristic returns nothing at all; at 160 the savings heuristic returns
13397 in 20 s, below the reference. Single demands run to 194 against a capacity of 200, so
the packing is nearly tight and the heuristic needs room to manoeuvre. Unused vehicles cost
nothing.

**`cordeau2006` — give the search an escape hatch.** With tight time windows the
first-solution heuristics fail outright and report no solution, which looks exactly like an
infeasible model. Adding a disjunction per request, at a penalty high enough that it is
never used, lets a first solution exist; the search then reaches the optimum on the small
instance and beats the reference on the large one. No node is dropped in the end.

**`fischetti1998` — pick the right cities, not better tours.** The routing library fills
the travel budget exactly and still only reaches 0.81, because its insertion is driven by
travel cost rather than prize. An iterated local search that inserts by prize per unit of
extra travel reaches 0.956. Everything fancier measured worse inside 60 s: Or-opt 0.933,
removing the least efficient cities instead of a random run 0.929, restarts from scratch
0.938. Extra machinery costs iterations and diversity.

**`hoffman1993` — a case where the budget, not the method, is binding.** 100 rows, 15000
columns about 12 rows wide, and an LP bound of 11.75 against a reference of 657: an
integrality gap of 56x. That gap rules out LP guidance — 179 LP dives in a row fail to
reach a cover, and HiGHS finds nothing feasible in 55 s. A bitmask exact-cover search
reaches 1764, CP-SAT 1666, and asking for a cover under 1400 as a feasibility question
finds none in 12 s. The reference had 3600 s. Every entrant faces the same wall.

## Files

`harness.py` scoring; `fetch.py` downloads a task from the Hugging Face dataset;
`solve_<slug>.py` one solver per problem; `op.c` the orienteering hot loop;
`exactcover.py` and `dive.py` the two approaches that lost on `hoffman1993`, kept because
the measurements are the reason the shipped solver looks the way it does.
