# Open benchmark work

Code for two public machine-learning / physics benchmarks. Everything here is my own; no
challenge data is included, and none of it is redistributable while those challenges run.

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

Five endpoints over antibiotic-relevant chemical space. Macro-averaged RAE 0.7530 and
hERG-tier MCC 0.4956, against 0.9464 for a median baseline.

The result that mattered was the validation design: the blinded test set is separated in
chemical space (Taylor-Butina clustering, ECFP4, Tanimoto >= 0.35), so a random K-fold split
is far too easy and anything tuned on it is tuned for the wrong problem. `cvsplit.py` and
`foldcheck.py` build a cross-validation whose fold-to-fold similarity matches the real
split to within 0.002. See `admet-phare/model_report.md` for the full method, the ablations,
and a negative result worth knowing: adding the censored measurements the organisers
excluded makes things substantially worse.

## `fermi-hubbard/` — exact diagonalization (Open Quantum Challenge, Season 1)

All nine challenge systems solved exactly in under a second.

## Running any of it

Each folder's scripts expect the challenge data downloaded from its own source; paths are
at the top of each script. Dependencies: `numpy scipy pandas scikit-learn lightgbm rdkit
pyarrow` for `admet-phare/`, and `numpy scipy stim pymatching ldpc` for `qec-decoder/`.
