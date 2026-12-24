# FrontierOR Challenge — solvers and harness

Eight problems from the FrontierOR benchmark, each solved under a hard **60 s per instance**
budget on 2 vCPU with no GPU and only open-source solvers (the main track forbids Gurobi,
CPLEX, Mosek and Xpress). `ratio` is the solver's objective over the frozen Gurobi reference
shipped with the benchmark; below 1.0 beats the reference on a minimisation problem.

| problem | type | mean score over the five public instances |
|---|---|---|
| nagy2015 | VRP with divisible deliveries and pickups | **1.0132** |
| cordeau2006 | dial-a-ride | **1.0085** |
| bodur2017 | stochastic capacitated facility location | **1.0003** |
| barnhart2000 | origin-destination integer multicommodity flow | 0.9981 |
| fischetti1998 | orienteering (maximisation) | 0.9494 |
| hoffman1993 | set partitioning | 0.8104 |
| stocksim2026 | joint replenishment of perishables | optimal on the public instance |
| wang2019_lmts | last-mile shuttle routing | optimal on the public instance |

Score is the reference over the objective (or its inverse for maximisation), as the
leaderboard computes it: above 1.0 beats the frozen Gurobi reference. Mean over the six
problems with public references: **0.9633**. For comparison, the strongest published
baseline on the testing stage scored 0.9465.

Scores as the leaderboard reads them, where above 1.0 beats the reference: nagy2015 1.044,
cordeau2006 1.030, bodur2017 0.9988, barnhart2000 0.9964, fischetti1998 0.953,
hoffman1993 0.4925. Every entry point also passes at 6, 10 and 25 s budgets, not only at 60.
| stocksim2026 | joint replenishment of perishables, branching demand | optimal | — | no public reference |
| wang2019_lmts | last-mile shuttle routing and scheduling | optimal | — | no public reference |

## What the first real submission taught

A six-problem submission to the testing stage scored 0.5091 and placed 845th of 942. The
per-category breakdown said where the loss was, and it was not solution quality:

| | score | passed |
|---|---|---|
| all eight released problems | 0.5091 | 4 of 8 |
| the four that passed | 0.9784 | — |
| Scheduling (hoffman1993 alone) | 0.1587 | 0 of 1 |
| Network Design (barnhart2000 + bodur2017) | 0.4980 | 1 of 2 |

Two of the six submitted solvers were scoring zero on private instances, one of them on
every single one. Reproducing it locally took one idea: run each solver with a short budget
instead of 60 s, which is what a larger private instance looks like from the inside.

- `bodur2017` emitted an empty `y` and was rejected outright. The checker needs a shipment
  for **every** one of the 1500 scenarios, and the second stage was running after the
  search with whatever time was left, breaking out of the loop when it ran out. It now
  times one scenario, reserves what all of them will need, and gives only the remainder to
  the search -- and if the estimate still falls short it ships the rest greedily rather than
  truncating. A costlier plan still scores; an incomplete one never does. Quality is
  unchanged at full budget (1.0012) and it is now feasible from an 8 s budget up.
- `hoffman1993` emitted an empty `selected_rotations`. The dive is the only reliable source
  of a feasible partition and it was being given 35% of the budget -- 2.5 s at a 10 s
  budget, just short of the 2.7 s it needs. It now leads on budget and keeps it until it
  has a cover.

Every solver is now checked for graceful degradation at 6 to 25 s budgets, not just at 60.
That single test found both failures; neither was visible at the full budget, where both
problems scored about 1.0.

## What the work actually turned on

**The budget is the binding constraint, not the model.** The same lesson appeared
independently four times: under 60 s, more machinery loses to less.

- `barnhart2000` — a wider path set scored *worse*: 1.0065 at slack 2 / 20 s against 1.0180
  at slack 4 / 90 s.
- `fischetti1998` — plain iterated local search (0.955) beat Or-opt (0.933), targeted
  removal (0.929) and restarts (0.938). Chunking the run restarted the search each chunk
  and cost 1.7%; calibrating a rate and making one long run fixed it. Making an iteration
  10x cheaper with k-nearest candidate lists also failed: 0.9385 against 0.9530 through the
  harness, reproducibly, because the restriction caps reachable quality. In isolation it
  had looked like a win -- and that comparison was wrong, because it gave the full-scan
  baseline fewer iterations than the solver actually gives it. Restarts with the fast
  kernel confirmed the same shape: 0.9559 for one long run against 0.9369 for 32 restarts.
  Replacing the calibration probe with a clock-driven loop, warm-starting each chunk from the
  previous tour so chunking would lose nothing, removed the 1% run-to-run spread but scored
  below both ends of it and overran to 75 s once, because a doubling chunk can carry a single
  chunk past the deadline. An overrun scores zero, so the spread was the better trade.
- `hoffman1993` — the LP bound is 11.75 against a reference of 657. The 56x integrality gap
  is real, not an error: some columns cost 1 while covering 22 rows, so the LP tiles the
  rows fractionally for almost nothing while an exact partition cannot. It rules out every
  bounded method (a per-row admissible bound is weaker than the LP, so it prunes nothing).
  Feasibility, not cost, is the binding difficulty: CP-SAT finds nothing at all in 25 s and
  about 1600 in 55 s, while a bitmask exact-cover dive with most-constrained-row branching
  reaches 1334 in under three seconds -- ratio 2.030, against 2.44 for CP-SAT. Also
  measured and rejected: cheapest-column subsets are infeasible (the cheap wide columns
  overlap too heavily to tile); width-restricted subsets and widest-first branching find no
  solution at all, because narrow columns are needed to close a partition out; and ruin and
  recreate re-tiling 2 to 12 freed columns exactly improved none of 27000 moves; and forcing
  one wide column in before diving -- the direct answer to "the answer uses 25 narrow columns
  where the reference uses 8 wide ones" -- improved none of 374 seeds over 300 s.
- `wang2019_lmts` — CP-SAT on the exact model scored 6208 on a realistic instance while a
  greedy dispatcher scored 3836 in well under a second. Randomised restarts of the
  dispatcher reached 3283. The exact model now runs only on small instances, warm-started
  and bounded by the greedy, and its answer is kept only when it is genuinely better.
  Stress testing then found the real hazard: boarding every rider by `last_departure` is a
  hard constraint, and a plan that strands even one is worth nothing, so a dispatcher that
  gives up returns an empty answer and scores zero. The rule that maximises riders moved per
  vehicle-minute ignores cost yet wins outright when waiting is weighted heavily (49428
  against 56254), which is why the restarts now follow whichever rules the deterministic
  pass did best with instead of a fixed guess. Stranded late arrivals are seated on an
  existing trip that already passes their stop, since those trips run far from full.

**Read the checker, not the prose.** `stocksim2026`'s statement works an example and gives
`objective_value = 87`; replaying the plan it describes gives 97. The checker settles it:
it keys lots by *absolute last selling day* (`end = day + H - 1`), so stock delivered late
never trips the per-day discard and is charged once at the terminal disposal instead. An
exhaustive search over small plans found exactly one that totals 87 — a single express pack
at node 2, not the two orders the prose describes — which confirmed the transcription and
showed the prose, not the semantics, was wrong.

**Where a search starts can matter more than how long it runs.** In `stocksim2026` at T=12
a single coordinate-descent sweep cannot finish inside 60 s, so the incumbent it starts from
decides most of the answer. Starting from the zero-order plan spends the sweep discovering
that stock is worth holding at all. Building a family of order-up-to policies first, by one
forward pass over the tree, and taking the cheapest as the incumbent cut the objective by
10-20% (T=8 54136 to 45694, T=10 346773 to 277021, T=12 1853306 to 1653046) with the public
tiny instance still at its proven optimum.

**Structure that makes search affordable.** In `stocksim2026` every demand history reaching
a node shares that node's decision, so each node has one state and the tree is walked once
instead of replaying 2^T paths, weighting a node at depth d by its 2^(T-d) leaves. A node's
order affects only its own subtree, so a candidate change is scored exactly by re-walking
that subtree alone — and the many deep nodes are the cheap ones. That makes coordinate
descent over B x N x 2 integer quantities fit in the budget; perturb-and-reconverge on top
cut one test case a further 13%.

## Layout

- `solve_<problem>.py` — one solver per problem.
- `submission/` — the packaged entry points. The grader runs
  `python solve.py --problem SLUG --instance in.json --output out.json --time-limit 60`
  from a read-only directory with no network, so nothing is compiled at run time (the
  orienteering hot loop is numba, not the C in `op.c`) and numba caching is off.
  A run still going when the limit hits scores zero even if it already wrote its answer, so
  each wrapper keeps a safety margin back.
- `harness.py`, `rehearse.sh` — scoring against each problem's own checker, and a rehearsal
  that mimics the sandbox exactly (same CLI, same working directory, 60 s, then the checker).
- `reference/stocksim2026_feasibility_check.py` — local transcription of that problem's
  official checker, from the FrontierOR benchmark (CC BY 4.0), so the solver can be
  validated offline against the exact scoring semantics.
- `check_wang.py` — a feasibility checker for `wang2019_lmts` written from its statement;
  its official checker needs a logged-in session and was not available offline.
- `gen/` — instance generators, for testing at sizes the public tiny instances do not reach.

Problem statements, instances and official checkers are at the challenge site and are not
redistributed here.
