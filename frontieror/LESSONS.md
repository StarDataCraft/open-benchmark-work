# What this competition rewards, learned by measurement

Written after one real submission scored 0.5091 (845th of 942) and the per-category
breakdown showed that almost none of the loss was solution quality.

## 1. A complete answer beats a better one

The scoring is absolute about validity. A private instance whose result is missing,
truncated or late counts as zero, and zeros dominate any average. On that submission two of
six solvers were scoring zero on private instances, one of them on every single one, while
both scored about 1.0 on the public instance at the full budget.

Both failed the same way: they ran the mandatory part of the output *after* the search, on
whatever time was left, and broke out of the loop when it ran out.

**Rule.** Work out what the mandatory output costs — the part the checker needs for *every*
scenario, customer or period — time one unit of it, reserve the whole of it, and give the
search only what remains. If the estimate still falls short, fill the rest by the cheapest
construction that is valid. Never break out of a loop that builds a required field.

## 2. Test at short budgets, not just the real one

A private instance larger than the public one looks, from inside the solver, exactly like a
shorter budget on a small one. Running each entry point at 6, 10 and 25 s as well as 60
found both zero-scoring failures in minutes. Neither was visible at 60 s.

`preflight.sh` does this for one problem and scores every run with the problem's own
checker. Run it before every submission.

Keep the safety margin proportional (`min(4.0, 0.15 * time_limit)`): a fixed 4 s margin
tuned for a 60 s budget eats most of a small one.

## 3. Read the checker, not the prose

`stocksim2026`'s statement works an example and states an objective of 87; replaying the
plan it describes gives 97. The checker settles it — and an exhaustive search over small
plans found the single plan that really does total 87, confirming the checker and showing
the prose wrong in two separate ways.

Conversely, `nagy2015`'s statement imposes a *combined cargo* limit and says nothing about
serving deliveries before pickups. The model had that restriction anyway, invented rather
than required.

**Rule.** Get the checker, transcribe it, and validate the solver against it offline.
Re-read the statement for constraints you have added that it never asked for.

## 3b. Audit the fields the public instance never exercises

The public instance is one sample, and anything optional in the schema may be absent from it
and present in the private ones. Diffing each problem's `instance_schema.json` against its
public instance took minutes and found one unexercised field in eight problems --
`hoffman1993`'s `base_constraints`, null in public.

It was being read with field names that do not exist (`rotation_indices`, `weights`) against
a structure that is a dict of `D_matrix.rows`, `lower_bounds_d1` and `upper_bounds_d2`. On
any instance that has them the solver would have raised, fallen back to an answer that
ignores them, and been rejected. Nothing in the public instance could ever catch it, and the
category score was 0.1587 with 0 of 1 passed.

The constraints are now parsed properly, enforced inside the dive (positive weights mean a
partial total above an upper bound can never come back down, so it prunes) and in CP-SAT,
and gated on the same `has_base_constraints` flag the checker gates on. Verified on two
synthetic instances: with loose bounds the solver still returns the unconstrained optimum of
1334, and with bounds tight enough to exclude it, it returns a different cover at 2132 whose
base totals satisfy them.

**Rule.** Before trusting a solver, diff the schema against the instance you tested on, and
build a synthetic instance for every field the public one leaves empty.

## 3c. Use every public instance, not the first one

The benchmark dataset carries five large instances per problem with frozen references; the
challenge site publishes only the tiny one, and the fetch script had taken only the first
large one. Every tuning decision had therefore been validated on a single sample, and three
of six solvers were much worse than they looked:

| problem | on instance 1 | mean over all five, before | after |
|---|---|---|---|
| set partitioning | 0.4925 | 0.5104, failing outright on two | 0.8104 |
| VRP | 1.0440 | 0.9604 | 1.0137 |
| multicommodity flow | 0.9964 | 0.9604 | 0.9981 |

Each failure was a decision that happened to be right on instance 1 alone:

- Set partitioning fails at high density, where the dive finds no cover at all. A randomised
  greedy finds one in under a second there and reaches the reference exactly -- but only if
  it picks at random; ordering candidates by cost per row, which is what makes the dive
  work, makes it fail on exactly those instances.
- The VRP carried an invented constraint, all deliveries before all pickups, checked on the
  one instance where it costs nothing (13397 against 13413). The real rule is far narrower:
  no arc from a customer's backhaul node straight to its own linehaul node.
- The multicommodity flow had the right knob turned the wrong way. Lengthening candidate
  paths is worse everywhere, which had been measured; taking *more of the shortest* paths is
  much better, which had not. Eight candidates per commodity against forty: 0.9391 to 0.9988.

`evalall.sh` runs one problem over every public instance and scores each against its
reference. Run it before believing any tuning result.

## 4. Under a tight budget, less machinery wins

Measured independently, seven times:

| problem | plain | elaborate |
|---|---|---|
| barnhart2000 | slack 2 / 20 s: 1.0065 | slack 4 / 90 s: 1.0180 |
| fischetti1998 | plain ILS 0.955 | Or-opt 0.933, targeted removal 0.929, restarts 0.938 |
| fischetti1998 | full scan 0.9530 | k-nearest lists, 10x faster per iteration: 0.9385 |
| fischetti1998 | one long run 0.9559 | 32 restarts 0.9369 |
| hoffman1993 | depth-first dive 1334 | CP-SAT 1603, beam search 2021 |
| hoffman1993 | all columns | cheapest-column or width-restricted subsets: infeasible |
| wang2019_lmts | greedy dispatcher 3836 | CP-SAT on the exact model 6208 |

The exact model earns its place only where it is small. Elsewhere it belongs behind a
heuristic, warm-started and bounded by it, and kept only when genuinely better.

## 5. Where a search starts can matter more than how long it runs

In `stocksim2026` at T=12 one coordinate-descent sweep cannot finish inside the budget, so
the incumbent decides most of the answer. Replacing the zero-order start with the best of a
family of order-up-to policies cut the objective by 10-20%.

## 6. Compare like with like

The k-nearest orienteering kernel looked like a clear win in isolation and lost through the
harness, because the isolated test gave the full-scan baseline fewer iterations than the
solver actually gives it. The same mistake had been made once before, on a decoder margin
question. **Any claimed improvement is measured through the real entry point, at the real
budget, against the real incumbent, and on more than one seed.**

## 6b. Ties are broken on time, so stop when the search stops paying

Teams are ranked by stage score and then by a normalised time, lower first. Near the top of
this leaderboard the scores sit within 0.002 of each other, so in practice the tie-break is
what separates teams. Time for an infeasible instance counts as the full limit, which is
one more reason a complete answer matters more than a good one.

Three of the eight solvers were spending most of their budget after their last improvement.
Instrumenting one showed the shape: the routing search reports 127 solutions and improves on
113 of them, all within the first 3.1 seconds of a 50 second run.

Stopping on a stall, with every objective unchanged:

| solver | before | after |
|---|---|---|
| routing, OR-Tools guided local search | 54.2 s | 28.4 s |
| set partitioning, depth-first dive | 56.8 s | 32.0 s |
| perishables, perturb and reconverge | 54.9 s | 28.5 s |

Two details decide whether this works. The guard must be the **idle stretch**, not the
number of events: a guided local search accepts worse solutions deliberately, and after its
last improvement it reports only about a dozen more, so a high count threshold never fires.
And the rule must be able to **not** fire -- on the other three problems the search is still
improving when the budget ends, and there it stays quiet.

OR-Tools' own `improvement_limit_parameters` was tried first and is not a substitute: it
never fired on the problem that wastes 47 of 50 seconds, and on the problem that genuinely
needs its budget it stopped at 7 s with a 3% worse answer.

## 6c. When a run can overrun, under-plan it

The orienteering solver calibrates an iteration rate from a short probe and then makes one
long run. The rate is the risk, not the margin at the end: a probe taken under different
load can over-estimate it by a factor, and then the single long run overruns the limit and
scores zero. The same instance finished anywhere between 28 s and 57 s of a 60 s limit.

Planning for 70% of what the rate says fits costs about 1.4% of score (mean 0.944 to 0.930)
and takes the worst observed run from 57 s to 36 s. An overrun costs the whole instance, so
a 1.4% certain loss buys out a risk worth far more than that -- and the shorter run helps
the time tie-break as well.

Three other ways to handle this budget were tried and all measured worse: a clock-driven
chunked loop warm-started from the previous chunk (below its own spread, and overran once to
75 s); doubling the iteration count until the clock stops it, which is exact because run(2N)
repeats run(N) but spends half the budget repeating work (0.914-0.931 against 0.928-0.953);
and raising the wrapper's safety margin, which costs the same score and protects less,
because it does not address a rate estimate that is wrong by a factor.

## 7. Sandbox facts worth not rediscovering

- `/work/algorithm` is read-only: nothing compiles at run time, and numba caching must be
  off (`cache=False`).
- No network. Python 3.12 with numpy, scipy, pandas, networkx, ortools, pulp, highspy,
  pyomo; extra packages are declared in the submission form.
- Commercial solvers are forbidden on the main track.
- A run still going at the limit scores zero even if it has already written its answer.
- Time limits are 10 s, 60 s or 5 min depending on the problem's class, so a solver must
  degrade gracefully at 10 s and not only at 60.
- An instance score is the reference over the objective (minimisation) or its inverse,
  capped at 2, so beating the reference pays up to double. A problem's score is the mean
  over its private instances and a round's is the mean over its problems, with missing
  problems counting zero.
- Feasibility is checked to about 1e-5, and the reported objective must match the
  recomputed one to about 0.5%.
