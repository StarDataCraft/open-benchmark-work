# FrontierOR Challenge — solvers and harness

Eight problems from the FrontierOR benchmark, each solved under a hard **60 s per instance**
budget on 2 vCPU with no GPU and only open-source solvers (the main track forbids Gurobi,
CPLEX, Mosek and Xpress). `ratio` is the solver's objective over the frozen Gurobi reference
shipped with the benchmark; below 1.0 beats the reference on a minimisation problem.

| problem | type | tiny | large_1 | reference status |
|---|---|---|---|---|
| nagy2015 | VRP with divisible deliveries and pickups | 1.000 | **0.958** | unproven after 3600 s |
| cordeau2006 | dial-a-ride | 1.000 | **0.971** | unproven after 3600 s |
| bodur2017 | stochastic capacitated facility location | 1.000 | 1.0012 | optimal, 360 s |
| barnhart2000 | origin-destination integer multicommodity flow | 1.000 | 1.004 | optimal, 699 s |
| fischetti1998 | orienteering (maximisation) | 1.000 | 0.940-0.953 | optimal, 44 s |
| hoffman1993 | set partitioning | 1.000 | 2.030 | unproven after 3600 s |
| stocksim2026 | joint replenishment of perishables, branching demand | optimal | — | no public reference |
| wang2019_lmts | last-mile shuttle routing and scheduling | optimal | — | no public reference |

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
  recreate re-tiling 2 to 12 freed columns exactly improved none of 27000 moves.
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
