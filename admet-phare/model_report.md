# Phare Bio ADMET Blind Challenge — Model Report

**Submission date:** 2026-12-23 · **Tracks:** Regression (4 endpoints) + Classification (hERG_Tier)

## Summary

| Endpoint | Scored on | Metric | CV score |
|---|---|---|---|
| HLM_CLint | log10 | RAE | 0.8563 |
| MDCK-MDR1_Papp | log10 | RAE | 0.7352 |
| PPB_fu | log10 | RAE | 0.5663 |
| RPTEC_Cytotoxicity | linear | RAE | 0.8454 |
| **Macro average** | | **MA-RAE** | **0.7508** |
| hERG_Tier | 3-class | MCC | 0.4956 |

Reference points under the same cross-validation: predicting the training median gives
MA-RAE 0.9464; an untuned LightGBM with the default squared-error objective gives 0.7842.

## 1. The validation design is the main result

The blinded test set is **not** a random split of the same chemical space. Measured as
maximum Morgan-r2 Tanimoto similarity from each test compound to the nearest training
compound:

| | mean | median | share < 0.4 | share >= 0.9 |
|---|---|---|---|---|
| Test to train (real) | 0.393 | 0.375 | 57.8% | 0.0% |
| Train to train (leave-one-out) | 0.537 | 0.518 | — | 2.4% |

The test set was deliberately separated in chemical space. A random K-fold split lets a
model see neighbours at similarity 0.521 on average — far easier than the 0.393 it will
actually face — so random-CV scores are systematically optimistic and any choice tuned on
them is tuned for the wrong problem.

I therefore built a **distance-matched cross-validation**: average-linkage hierarchical
clustering on the full 6,509 x 6,509 Tanimoto matrix, cut at distance 0.65, with clusters
assigned greedily to five balanced folds. This reproduces the real split closely:

| | mean | median | share < 0.4 |
|---|---|---|---|
| Target (real test to train) | 0.393 | 0.375 | 57.8% |
| This CV (threshold 0.65) | 0.391 | 0.385 | 57.7% |
| Random K-fold | 0.521 | 0.500 | 27.5% |

Every decision below was made against this CV. Fold assignment is deterministic given the
threshold and seed.

## 2. Matching the loss to the metric

RAE is a *relative absolute error*, sum|y - yhat| / sum|y - ybar|. The optimal point
prediction is therefore the conditional **median**, not the mean. Switching the LightGBM
objective from squared error to L1 improved every endpoint:

| Endpoint | L2 | L1 |
|---|---|---|
| HLM_CLint | 0.8721 | 0.8599 |
| MDCK-MDR1_Papp | 0.7847 | 0.7374 |
| PPB_fu | 0.6085 | 0.5984 |
| RPTEC_Cytotoxicity | 0.8717 | 0.8494 |
| Macro | 0.7842 | 0.7613 |

## 3. Target transformations for bounded endpoints

`PPB_fu` is a fraction unbound on (0, 1) and `RPTEC_Cytotoxicity` is a percentage on
(0, 100). Training on a logit transform respects those bounds; because the scoring
transform (log10 or identity) is monotone, the back-transformed median is still the
quantity being scored.

| Endpoint | Training target | RAE |
|---|---|---|
| PPB_fu | log10 | 0.5943 |
| PPB_fu | **logit** | **0.5774** |
| RPTEC_Cytotoxicity | linear | 0.8487 |
| RPTEC_Cytotoxicity | log10(y+1) | 0.8465 |
| RPTEC_Cytotoxicity | sqrt | 0.8471 |
| RPTEC_Cytotoxicity | **logit(y/100)** | **0.8454** |

## 3b. The predictions come out too compressed, not too spread

An L1 objective fits the conditional median, and on a logit target the fitted ensemble
comes out compressed toward the centre. Stretching it back about the training median,
p -> c + s(p - c), is worth 1.4% on `PPB_fu`:

| s | 0.95 | 1.00 | 1.05 | 1.10 | 1.15 | 1.20 |
|---|---|---|---|---|---|---|
| PPB_fu RAE | 0.5831 | 0.5752 | 0.5724 | 0.5701 | **0.5663** | 0.5672 |

The coefficient is well determined: choosing it on four folds and scoring on the fifth
picks 1.125 to 1.175 every time and still gives 0.5673, so the gain survives honest
selection rather than coming from tuning on the same data.

The same test says no for the other three endpoints -- `MDCK-MDR1_Papp` and
`RPTEC_Cytotoxicity` come out slightly worse under nested selection -- so only `PPB_fu` is
stretched. This corrects the direction stated in an earlier version of this report: the
model is not over-confident at the extremes, it is under-confident.

## 4. A negative result: censored measurements hurt

The `raw` config adds censored readings that the `default` config drops: +1,628 for
HLM_CLint, +664 for PPB_fu, +811 for RPTEC_Cytotoxicity, +360 for MDCK-MDR1_Papp. The
intuition that more data helps is wrong here.

I implemented EM-style Tobit regression: censored points are initialised at the assay
limit, and after each fit a left-censored target is updated to min(prediction, limit) and
a right-censored one to max(prediction, limit). Censored rows were restricted to folds
outside the validation fold, so cluster separation was preserved.

| Endpoint | uncensored only | + censored (EM) |
|---|---|---|
| HLM_CLint | 0.8599 | 0.8746 |
| MDCK-MDR1_Papp | 0.7374 | 0.9918 |
| PPB_fu | 0.5984 | 0.5993 |
| RPTEC_Cytotoxicity | 0.8494 | 0.8510 |
| Macro | **0.7613** | 0.8292 |

The MDCK collapse shows the mechanism: its 360 left-censored readings sit at log10 Papp
= -3.03 while the measured median is +1.17, so adding them drags the whole prediction
surface down. The challenge scores only uncensored test measurements, so this is pure
bias rather than a variance trade-off. Censored data was dropped.

## 4b. Two more things that did not work

**Weighting training compounds by how isolated they are.** The test set sits in sparse
regions of chemical space, so upweighting training compounds in small clusters should move
the training distribution toward it. It does the opposite: macro 0.7552 at weight 1,
0.7565 at exponent 0.25, 0.7609 at 0.5, monotonically worse. Under domain shift the model
needs all the data it can get, and downweighting dense regions throws away real signal.

**Three more fingerprint families.** Adding atom-pair, topological torsion and RDKit
path-based fingerprints (+4,900 columns) moved the macro from 0.7552 to 0.7545 while
tripling training time. Three of four endpoints improved by about 0.002 each. That is
below the noise the hidden scoring subset will add, and not worth the cost.

## 5. Features and model

**Features (3,437 after removing constant and all-missing columns):** all RDKit 2D
descriptors, Morgan count fingerprints at radius 2 (2,048) and radius 3 (1,024), and MACCS
keys (167). All 9,298 molecules parsed without failure.

Full fingerprints beat descriptors-plus-MACCS alone at every setting tested (macro 0.7600
vs 0.7636), so fingerprints carry signal that survives the domain shift.

**Final model**, per endpoint: the mean of three LightGBM L1 regressors —
two with 1,800 trees at learning rate 0.015, 15 leaves, min_child_samples 40,
colsample 0.3 (seeds 0 and 1), and one with 600 trees at 0.04, 31 leaves,
min_child_samples 20, colsample 0.4. Subsample 0.8, reg_lambda 1.0 throughout.

Model-family diversity was tested and largely rejected: a Huber regressor on descriptors
reached 0.9180 on HLM_CLint and diverged on PPB_fu (bounded target), and Tanimoto-kNN
medians reached only 0.8522 at best. A greedy blend kept mostly LightGBM variants.

**Classification:** a three-class LightGBM with per-class probability weights (1.0, 0.9,
1.3) tuned on out-of-fold predictions. MCC 0.4956, against 0.4863 for an unweighted
argmax and 0.4825 for routing a predicted % inhibition through tuned tier cut-offs.
`hERG_Inhibition` is training-only and was used only in that comparison, not as a feature.

## 6. Reproducibility and compliance

Public challenge data only; no external or proprietary training data. Two CPU cores, no
GPU; full pipeline about 50 minutes. Stack: RDKit 2026.09.3, LightGBM 4.7.0,
scikit-learn 1.9.1. Both submissions carry predictions for all 2,789 compounds in the
blinded file's own row order, with no missing or non-finite values, strictly positive
values for the three log10-scored endpoints, and all three tier classes present.

## 7. Known limitations

The hERG class weights and the `PPB_fu` expansion coefficient were chosen on out-of-fold
predictions, which carries mild optimism; the expansion was re-checked by nested selection
and survives it. The three endpoints left unstretched will still under-call genuine
extremes, which is the right trade for an absolute-error metric but a real limitation. Interim and final ranking is on a
hidden compound subset, so the live leaderboard score is a noisy proxy and should not be
tuned against.
