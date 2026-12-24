# Open benchmark work

Code for four public benchmarks in machine learning, physics and operations research.
Everything here is my own; no challenge data is included, and none of it is redistributable
while those challenges run.

A theme runs through all of it, and it was measured rather than assumed: **under a tight
budget, plainer beats more elaborate**, and **a complete answer beats a better one**. The
second cost the most to learn. See `frontieror/LESSONS.md`.

## `qec-decoder/` — exact maximum-likelihood decoder (Open Quantum Challenge, Season 2)

Rotated surface code, d=5, 5 rounds, circuit-level depolarizing noise p=0.005.

| Decoder | Logical error rate (same 10,000 shots) |
|---|---|
| MWPM (PyMatching) | 0.01408 |
| BP + OSD-CS order 20 | 0.01015 |
| **Exact ML coset-sum DP** | **0.00850** |

Maximum-likelihood decoding by exact coset summation, as a dynamic program over detectors.
Each error mechanism is a binary include/exclude decision, so nothing caps how many share a
detector and the recursion is exact rather than beam- or subset-truncated. Identical states
merge and their mass is summed with log-sum-exp. See `qec-decoder/README.md`.

## `admet-phare/` — ADMET property prediction (OpenADMET x Phare Bio blind challenge)

Five endpoints over antibiotic-relevant chemical space. Macro-averaged RAE 0.7508 and
hERG-tier MCC 0.4956, against 0.9464 for a median baseline.

The result that mattered was the validation design: the blinded test set is separated in
chemical space (Taylor-Butina clustering, ECFP4, Tanimoto >= 0.35), so a random K-fold split
is far too easy and anything tuned on it is tuned for the wrong problem. `cvsplit.py` and
`foldcheck.py` build a cross-validation whose fold-to-fold similarity matches the real
split to within 0.002. See `admet-phare/model_report.md` for the full method, the ablations,
and three negative results worth knowing: adding the censored measurements the organisers
excluded makes things substantially worse; weighting training compounds by how isolated
they are, to move the training distribution toward the test set, makes things monotonically
worse; and three further fingerprint families buy 0.0007 for triple the training time.

One positive result came from re-checking a claim the report itself had made. An L1
objective fits the conditional median, and on a logit target the fitted ensemble comes out
*compressed*, not over-confident -- stretching it back about the training median is worth
1.4% on `PPB_fu`, and the coefficient survives nested selection.

## `frontieror/` — eight operations-research problems under a 60 s budget (FrontierOR Challenge)

Routing, scheduling, network design, set partitioning, stochastic facility location and two
problems with no published reference, each solved on 2 vCPU with open-source solvers only.
Two beat the frozen Gurobi references that an hour had not proven optimal.

The instructive part was not the solvers. A first submission scored 0.5091 and placed 845th
of 942, and the per-category breakdown showed that almost none of the loss was solution
quality: two of six solvers were scoring **zero** on private instances, one of them on every
single one, by producing an output the checker rejects as incomplete. Both were invisible at
the full 60 s budget, where both scored about 1.0. Running every entry point at 6, 10 and 25 s
as well -- which is what a larger private instance looks like from inside a solver -- found
them in minutes. `preflight.sh` now does that automatically, `toolkit/budget.py` carries the
discipline that prevents it, and `LESSONS.md` records what was measured.

## `fermi-hubbard/` — exact diagonalization (Open Quantum Challenge, Season 1)

All nine challenge systems solved exactly in under a second.

## Running any of it

Each folder's scripts expect the challenge data downloaded from its own source; paths are
at the top of each script. Dependencies: `numpy scipy pandas scikit-learn lightgbm rdkit
pyarrow` for `admet-phare/`, `numpy scipy stim pymatching ldpc` for `qec-decoder/`, and
`numpy scipy ortools highspy numba` for `frontieror/`.
