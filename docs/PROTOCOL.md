# Evaluation Protocol and Pre-registered Decision Rules (`v2`)

Two claims in this study depend on procedure rather than on code: that every result follows one
evaluation protocol, and that every decision stage had its pass mark written down **before** the
runs. This document states both so that a reader can check them.

---

## 1. Evaluation protocol

Every number in [RESULTS.md](RESULTS.md) follows this protocol unless the text says otherwise.

* **Inference.** A 384 px window slides over the whole image with 96 px overlap and Gaussian
  blending. Test-time augmentation averages the eight flips and 90° rotations. Diagnostic tests that
  score many altered copies of each image run **without TTA**, which is stated with each result.
* **Binarization.** The fused map is thresholded at 0.5, with no rescaling of the probability map.
* **Metrics.** Dice, clDice, AUC, precision, sensitivity, specificity, IoU and accuracy, all
  computed **inside the FOV mask at the original image resolution**.
* **Averaging.** Metrics are computed per image and averaged over images. The **LODO mean** is the
  mean of the four per-dataset means, so each held-out dataset counts equally regardless of size.
  Where the mean over all 113 images is used instead, this is stated.
* **Seeds.** A "3-seed mean" averages three independent trainings. No seed is ever selected after
  the fact.
* **Paired tests.** Two variants are compared image by image with the Wilcoxon signed-rank test. The
  count of images on which each variant is better is reported with every test.
* **Multiple comparisons.** About ten comparisons were made on the same images, so *p* above 0.01 is
  treated as inconclusive and headline claims use a Bonferroni threshold of 0.005.

These choices make the numbers here **lower than, and not comparable with, published single-dataset
results**, which are often computed over the whole image, at a tuned threshold, on a dataset's own
test split.

### Splits (`make_splits.py`, split seed 0)

| Protocol | Folds | Test set | Purpose |
| :--- | :-: | :--- | :--- |
| LODO | 4 | all images of one held-out dataset (20–45) | cross-dataset generalization (main test) |
| cv5 | 5 | 21–23 images, stratified by dataset and HRF condition | in-distribution accuracy |
| legacy | 1 | the original 11 images | continuity with the `v1` prototype |
| all | — | no internal test; 100 train, 13 validation | training for the external FIVES test |

Validation images (about 10%, at least one per dataset) always come from the training side and are
used only to pick the checkpoint. Both eyes of a CHASE_DB1 child stay in the same split. Leakage
checks confirmed that no file name, file content or patient appears in two splits of any fold.

### Three practices that were avoided

Tuning hyper-parameters on test folds; picking the best seed; reporting the best checkpoint by test
score. The recipe was fixed once and then run.

---

## 2. Pre-registered decision rules

Before every stage that made a decision, the pass mark was written into the project's internal
protocol document with its date, and was not changed afterwards. A small summary script then applied
the rule mechanically and recorded the outcome — pass, fail or partial — with the stage. Analyses
that were **not** planned in advance are reported as exploratory and are never used to make a
decision.

| Stage | Fixed | Rule |
| :--- | :--- | :--- |
| 2 | before runs | `hybrid` > `rgb` in every seed with seed SD ≪ gap; paired *p* < 0.005; dataset pattern repeats; cv5 at least level |
| Darkening | before full run | reproduces FIVES only if `hybrid` − `rgb` falls at every step and is negative at level 38 and darker, in all 3 seeds |
| 4 | 2026-11-06 | `enh3` seed-1 LODO mean ≥ `rgb` seed 1 + 0.008 (0.7949) |
| 4b | 2026-11-09 | `enh3` 3-seed LODO mean ≥ `rgb` 3-seed mean + 0.008 |
| Thresholds | 2026-11-09 | ≥ +0.005 over the fixed 0.5 for both `enh3` and `hybrid`, no dataset drop > 0.01 |
| 5 | 2026-11-09 | FIVES 3-seed mean: ≥ 0.771 fixes; 0.748–0.770 partial; < 0.748 stops the V3 line |
| Label style | 2026-11-10 | supported if (a) centreline recall stable while sensitivity falls, and (b) width ratio falls by ≥ 0.15, for all models |
| Degradation | 2026-11-11 | reproduced if (a) `hybrid` − `rgb` ≤ −0.02 in each seed, (b) `enh3` between them, (c) the loss comes through missed vessels |
| 6 | 2026-11-12 | R1 LODO ≥ 0.7933; R2 robustness within 0.010 of `hybrid`; R3 FIVES ≥ 0.7406 (exploratory) |
| 6b | 2026-11-13 | C1 FIVES ≥ 0.7706 and above `rgb` in ≥ 2 seeds; C2 LODO ≥ 0.7851; C3 robustness within 0.010 of `hybrid` |
| Paired tests | 2026-11-13 | four comparisons named in advance, each in every seed and on the 3-seed per-image mean; level 0.005; median differences with 95% intervals and the share of images favouring each model |
| Where Weber wins | 2026-11-13 | **exploratory**; the list of image properties was fixed before computing and all 45 tests are reported |
| 7 | 2026-11-26 | Q1 `hybrid_weber` − `rgb` on RAV and Fundus-AVSeg: ≥ +0.005 on both replicated, within ±0.005 on both no difference; Q2 `hybrid` vs `rgb`: ≥ 0 on both labels, ≤ −0.01 on both images, else mixed. Outcome: no difference; mixed |
| Width W0 | 2026-11-27 | D1 oracle FIVES gain ≥ +0.02 for all variants; D2 5-image calibration recovers ≥ 75%; D3 `hybrid_weber` − `rgb` at calibrated width within ±0.005 = width. Outcome: go, yes, width |
| Width W1 | 2026-11-27 | P Spearman ρ ≥ 0.9 per seed; R1 ≥ +0.003 over 5-image post-hoc `rgb` on LODO and FIVES; R2 training-median width ≥ −0.003 vs `rgb`; R3 centreline recall ≥ −0.01. Outcome: fail (P met, R1 −0.060 LODO, −0.024 FIVES) |

### Outcome branches written with rule 6b

Fixed on 2026-11-13, before seeds 2 and 3 were trained:

* C1, C2 and C3 all hold → `hybrid_weber` becomes the final model.
* C1 and C3 hold without C2 → the trade-off is confirmed and **one** follow-up is allowed, chosen on
  LODO only (blur scales relative to eye size).
* C1 fails → the Weber line stops and Part 1 is frozen.

The outcome was the first branch. The follow-up was therefore not run.

---

## 3. What "pre-registered" does and does not buy here

The rules fix the pass mark, not the interpretation. Three limits apply to every confirmed result in
this repository:

1. **FIVES is not independent after stage 3.** It supplied the hypothesis, the design input for
   EnhancementV3 and the ablation target before it supplied the confirmation. Every FIVES number
   after stage 3 is exploratory in that sense.
2. **The 6b rules compared three-seed means.** The paired per-image tests that followed show those
   margins do not survive a stricter reading; see [RESULTS.md](RESULTS.md) §3D.
3. **Three seeds cannot test training variability formally.** They can only show whether a direction
   repeats.
