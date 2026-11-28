# Width test W0

Frozen models, no TTA, threshold 0.5. k > 0 dilates the prediction by a disc of radius k pixels, k < 0 erodes it. Oracle = k with the best 3-seed mean Dice (chosen with the scored labels). Calibrated = k chosen on 5 random images per seed, scored on the rest, 50 draws; its baseline is k = 0 on the same rest. Rule in PROTOCOL.md ("Width test W0").

| Dataset | Variant | Seeds | Dice k=0 | Oracle k* | Dice k* | Oracle gain | Calibrated gain | Share of oracle | Calibrated Dice | Most chosen k |
|---|---|---|---|---|---|---|---|---|---|---|
| CHASE_DB1 | rgb | 3 | 0.7803 | -1 | 0.8020 | +0.0217 | +0.0217 | 100% | 0.8020 | -1 |
| CHASE_DB1 | clahe | 3 | 0.7806 | -1 | 0.8056 | +0.0250 | +0.0250 | 100% | 0.8057 | -1 |
| CHASE_DB1 | hybrid | 3 | 0.7970 | -1 | 0.8194 | +0.0224 | +0.0225 | 100% | 0.8195 | -1 |
| CHASE_DB1 | enh3 | 3 | 0.7657 | -1 | 0.7914 | +0.0257 | +0.0257 | 100% | 0.7915 | -1 |
| CHASE_DB1 | hybrid_weber | 3 | 0.7806 | -1 | 0.8125 | +0.0318 | +0.0318 | 100% | 0.8125 | -1 |
| DRIVE | rgb | 3 | 0.8040 | +0 | 0.8040 | +0.0000 | +0.0000 | - | 0.8039 | +0 |
| DRIVE | clahe | 3 | 0.7909 | +0 | 0.7909 | +0.0000 | -0.0004 | - | 0.7904 | +0 |
| DRIVE | hybrid | 3 | 0.7899 | +0 | 0.7899 | +0.0000 | -0.0008 | - | 0.7891 | +0 |
| DRIVE | enh3 | 3 | 0.7938 | +0 | 0.7938 | +0.0000 | -0.0006 | - | 0.7932 | +0 |
| DRIVE | hybrid_weber | 3 | 0.7868 | +0 | 0.7868 | +0.0000 | +0.0000 | - | 0.7868 | +0 |
| HRF | rgb | 3 | 0.7664 | +0 | 0.7664 | +0.0000 | -0.0015 | - | 0.7649 | +0 |
| HRF | clahe | 3 | 0.7900 | +0 | 0.7900 | +0.0000 | -0.0015 | - | 0.7887 | +0 |
| HRF | hybrid | 3 | 0.8053 | +0 | 0.8053 | +0.0000 | -0.0019 | - | 0.8034 | +0 |
| HRF | enh3 | 3 | 0.8043 | +0 | 0.8043 | +0.0000 | -0.0015 | - | 0.8028 | +0 |
| HRF | hybrid_weber | 3 | 0.7919 | +0 | 0.7919 | +0.0000 | -0.0015 | - | 0.7904 | +0 |
| STARE | rgb | 3 | 0.7558 | +0 | 0.7558 | +0.0000 | -0.0017 | - | 0.7549 | +0 |
| STARE | clahe | 3 | 0.7339 | +0 | 0.7339 | +0.0000 | -0.0051 | - | 0.7294 | +0 |
| STARE | hybrid | 3 | 0.7770 | +0 | 0.7770 | +0.0000 | -0.0035 | - | 0.7738 | +0 |
| STARE | enh3 | 3 | 0.7984 | +0 | 0.7984 | +0.0000 | -0.0061 | - | 0.7928 | +0 |
| STARE | hybrid_weber | 3 | 0.7853 | -1 | 0.7944 | +0.0091 | +0.0038 | 42% | 0.7893 | -1 |
| AVSEG | rgb | 3 | 0.8965 | +0 | 0.8965 | +0.0000 | -0.0011 | - | 0.8954 | +0 |
| AVSEG | clahe | 3 | 0.8897 | +0 | 0.8897 | +0.0000 | -0.0013 | - | 0.8884 | +0 |
| AVSEG | hybrid | 3 | 0.8936 | +0 | 0.8936 | +0.0000 | +0.0006 | - | 0.8941 | +0 |
| AVSEG | enh3 | 3 | 0.8964 | +0 | 0.8964 | +0.0000 | -0.0013 | - | 0.8951 | +0 |
| AVSEG | hybrid_weber | 3 | 0.8986 | +0 | 0.8986 | +0.0000 | -0.0005 | - | 0.8982 | +0 |
| FIVES | rgb | 3 | 0.7698 | +2 | 0.8072 | +0.0374 | +0.0379 | 101% | 0.8077 | +2 |
| FIVES | clahe | 3 | 0.7708 | +1 | 0.8060 | +0.0352 | +0.0358 | 102% | 0.8067 | +1 |
| FIVES | hybrid | 3 | 0.7415 | +2 | 0.7864 | +0.0449 | +0.0440 | 98% | 0.7856 | +2 |
| FIVES | enh3 | 3 | 0.7659 | +1 | 0.8023 | +0.0364 | +0.0358 | 98% | 0.8018 | +1 |
| FIVES | hybrid_weber | 3 | 0.7809 | +1 | 0.8124 | +0.0315 | +0.0299 | 95% | 0.8109 | +1 |
| RAV | rgb | 3 | 0.8304 | +0 | 0.8304 | +0.0000 | -0.0035 | - | 0.8270 | +0 |
| RAV | clahe | 3 | 0.8340 | +0 | 0.8340 | +0.0000 | -0.0014 | - | 0.8327 | +0 |
| RAV | hybrid | 3 | 0.8391 | +0 | 0.8391 | +0.0000 | -0.0014 | - | 0.8378 | +0 |
| RAV | enh3 | 3 | 0.8392 | +0 | 0.8392 | +0.0000 | -0.0029 | - | 0.8364 | +0 |
| RAV | hybrid_weber | 3 | 0.8368 | +0 | 0.8368 | +0.0000 | -0.0027 | - | 0.8342 | +0 |

## Spread between variants (best − worst)

| Dataset | at k = 0 | at oracle k* | at calibrated k |
|---|---|---|---|
| CHASE_DB1 | 0.0313 | 0.0280 | 0.0280 |
| DRIVE | 0.0171 | 0.0171 | 0.0171 |
| HRF | 0.0389 | 0.0389 | 0.0385 |
| STARE | 0.0646 | 0.0646 | 0.0634 |
| AVSEG | 0.0090 | 0.0090 | 0.0098 |
| FIVES | 0.0394 | 0.0260 | 0.0253 |
| RAV | 0.0088 | 0.0088 | 0.0108 |

## Decisions (FIVES)

- D1, oracle gain ≥ +0.02 for all five: rgb +0.0374, clahe +0.0352, hybrid +0.0449, enh3 +0.0364, hybrid_weber +0.0315 → **go: W1 is worth doing**
- D2, calibration recovers ≥ 75% of the oracle gain for all five: rgb 101%, clahe 102%, hybrid 98%, enh3 98%, hybrid_weber 95% → **yes: post-hoc calibration is a strong baseline W1 must beat**
- D3, `hybrid_weber` − `rgb` at calibrated k: +0.0031 (at k = 0: +0.0111) → **explained by width**

Dice here is without TTA, so k = 0 values are slightly below the TTA numbers in the stage reports.
