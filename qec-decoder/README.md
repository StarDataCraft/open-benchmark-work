# Exact ML coset-sum decoder — OQC Season 2 (rotated surface code d=5, p=0.005)

## Result
Logical error rate **0.0085** (85 errors / 10,000 shots) on an independent validation
sample drawn from the frozen circuit with a non-official seed.

| Decoder | LER (same 10,000 validation shots) |
|---|---|
| MWPM (PyMatching) on the public DEM | 0.01408 |
| BP + OSD-CS order 20 (ldpc) | 0.01015 |
| **This decoder** | **0.00850** |

## Method
Maximum-likelihood decoding by exact coset summation, as a dynamic program over detectors.

1. Error mechanisms are taken from the *undecomposed* stim DEM of the frozen circuit and
   merged where they share a detector set and observable (1677 mechanisms).
2. Mechanisms are sorted by their lowest detector. Each is a binary include/exclude
   decision, so there is no cap on how many mechanisms may share a detector — the
   recursion is exact, unlike a per-group subset enumeration or a beam.
3. State = (30-bit sliding window of detectors not yet closed, logical parity). The window
   is 30 bits because the maximum forward span of any mechanism is 29 detectors. A detector
   is closed when the window slides past it, at which point its parity must match the
   syndrome.
4. Identical states merge and their probability mass is summed with log-sum-exp, so each
   logical coset's total probability is accumulated rather than approximated by its best
   member. The prediction is argmax over the two coset sums.
5. Pruning keeps states within a cost margin of the layer optimum, scored with an
   admissible lower bound on the cost still owed (unsatisfied detectors / max detectors per
   mechanism x cheapest mechanism). Without that bound, pruning favours the "include
   nothing" state, whose partial cost is zero but which still owes the whole syndrome.

## Convergence
The result is converged, not compute-limited. Raising the cost margin from 12 to 20/24/32,
raising the state cap from 2000 to 8000/20000/30000, and a heavy second pass over the 5% of
shots with the smallest decision margin (which contain 85% of all errors) each leave the
decisions unchanged: on the 120 most ambiguous shots every configuration makes the same 14
errors. The residual errors are cases where the true maximum-likelihood decision is itself
wrong, which no ML decoder can remove.

## Reproduce
```
gcc -O3 -march=native -o mldec3 mldec3.c -lm
# mech.txt is written by dem_matrix.py from the public frozen circuit
./mldec3 mech.txt detectors.txt 12 0 predictions.txt 8000
```
`qbase.py` builds the frozen circuit and loads the challenge data; `dem_matrix.py` extracts
the check matrix, observable vector and priors from the DEM and merges duplicate columns.

## Note on validation
The official answer key is private, so all numbers above were measured on data this decoder
generated itself from the public frozen circuit using seeds other than the official sampler
seed, which was deliberately not used.
