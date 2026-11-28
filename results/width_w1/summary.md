# Width test W1

`rgb_wcond`, seeds seed1, seed2, seed3, no TTA, threshold 0.5. Calibration: 50 draws of 5 images per seed (random seed 0), the same draws for both sides. Rule in PROTOCOL.md ("Width test W1").

## Precondition P: predicted width follows w (LODO held-out images)

| Seed | Spearman ρ | Mean predicted diameter (px) at w = 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8 |
|---|---|---|
| seed1 | 1.000 | 3.72 / 4.26 / 4.78 / 5.29 / 6.20 / 7.22 / 8.12 / 8.91 / 9.55 |
| seed2 | 1.000 | 3.73 / 4.35 / 4.95 / 5.55 / 6.59 / 7.59 / 8.74 / 9.79 / 10.60 |
| seed3 | 1.000 | 4.07 / 4.44 / 4.90 / 5.35 / 6.40 / 7.62 / 8.72 / 9.61 / 10.43 |

## Per dataset (3-seed means)

| Dataset | rgb k=0 | rgb post-hoc (5 img) | wcond 5-img w | − post-hoc | wcond train-median w | − rgb k=0 | cl_recall wcond / rgb | wcond Dice-chosen w | wcond + post-hoc k | mean chosen w |
|---|---|---|---|---|---|---|---|---|---|---|
| CHASE_DB1 | 0.7803 | 0.8020 | 0.6841 | -0.1179 | 0.7714 | -0.0089 | 0.8793 / 0.8419 | 0.7999 | 0.7387 | 5.44 |
| DRIVE | 0.8040 | 0.8039 | 0.7991 | -0.0048 | 0.7480 | -0.0560 | 0.7216 / 0.7576 | 0.7994 | 0.7992 | 4.93 |
| HRF | 0.7664 | 0.7649 | 0.6823 | -0.0827 | 0.7749 | +0.0086 | 0.6332 / 0.7530 | 0.7803 | 0.7457 | 2.17 |
| STARE | 0.7558 | 0.7549 | 0.7187 | -0.0362 | 0.7299 | -0.0260 | 0.7899 / 0.8012 | 0.7253 | 0.7147 | 4.99 |
| AVSEG | 0.8965 | 0.8954 | 0.8884 | -0.0070 | 0.8839 | -0.0126 | 0.9076 / nan | 0.8958 | 0.8945 | 4.75 |
| FIVES | 0.7698 | 0.8077 | 0.7841 | -0.0236 | 0.7783 | +0.0085 | 0.7391 / 0.7392 | 0.7824 | 0.7822 | 6.06 |
| RAV | 0.8304 | 0.8270 | 0.7995 | -0.0275 | 0.7956 | -0.0348 | 0.8554 / nan | 0.8038 | 0.7966 | 4.17 |

## Decision (LODO = mean of the 4 held-out datasets)

- P: met (ρ = 1.000, 1.000, 1.000)
- LODO: R1 wcond − rgb post-hoc -0.0604 (not met); R2 wcond(train median) − rgb k=0 -0.0206 (not met); R3 centreline recall -0.0324 (not met)
- FIVES: R1 wcond − rgb post-hoc -0.0236 (not met); R2 wcond(train median) − rgb k=0 +0.0085 (met); R3 centreline recall -0.0002 (met)

**FAIL: post-hoc width calibration on 5 images is the recommended method**

FIVES informed earlier designs and W0, so it is not an independent test. RAV and Fundus-AVSeg are reported only; W0 found no width mismatch there.
