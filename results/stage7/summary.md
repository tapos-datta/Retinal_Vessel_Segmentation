# Stage 7: independent external test (RAV, Fundus-AVSeg)

Frozen `all` models, seeds 1-3, 8-fold TTA, threshold 0.5, FOV-masked Dice at original resolution.
Seed mean = mean over seeds of the per-seed image-mean Dice.

## Mean Dice (3 seeds)

| Model | RAV | sd seeds | − rgb | Wilcoxon p | AVSEG | sd seeds | − rgb | Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rgb` | 0.8352 | 0.0035 |  |  | 0.9005 | 0.0043 |  |  |
| `hybrid` | 0.8439 | 0.0045 | +0.0087 | 7.8e-12 | 0.8966 | 0.0066 | -0.0039 | 0.0025 |
| `clahe` | 0.8385 | 0.0018 | +0.0033 | 0.0029 | 0.8926 | 0.0035 | -0.0078 | 1.4e-08 |
| `enh3` | 0.8425 | 0.0037 | +0.0073 | 1.2e-13 | 0.8988 | 0.0020 | -0.0017 | 0.1 |
| `hybrid_weber` | 0.8399 | 0.0025 | +0.0047 | 3.5e-05 | 0.9007 | 0.0019 | +0.0003 | 0.95 |

## Decision (pre-registered rule)

- Q1 `hybrid_weber` − `rgb`: RAV +0.0047, AVSEG +0.0003 → **no difference**
- Q2 `hybrid` − `rgb`: RAV +0.0087, AVSEG -0.0039 → **mixed**

Caveat: RAV labels were made by correcting the output of a model trained on public datasets, so they may lean towards public-dataset conventions.

## AVSEG by condition (image mean over seeds)

| Group | n | `rgb` | `hybrid` | `clahe` | `enh3` | `hybrid_weber` | hw − rgb | hybrid − rgb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| normal | 40 | 0.8956 | 0.8919 | 0.8876 | 0.8942 | 0.8968 | +0.0012 | -0.0036 |
| glaucoma | 20 | 0.9035 | 0.9016 | 0.9002 | 0.9050 | 0.9066 | +0.0032 | -0.0019 |
| diabetic_retinopathy | 20 | 0.8967 | 0.8935 | 0.8872 | 0.8946 | 0.8971 | +0.0004 | -0.0032 |
| amd | 20 | 0.9111 | 0.9039 | 0.9007 | 0.9060 | 0.9063 | -0.0048 | -0.0072 |

## AVSEG by quality (image mean over seeds)

| Group | n | `rgb` | `hybrid` | `clahe` | `enh3` | `hybrid_weber` | hw − rgb | hybrid − rgb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| High-quality | 83 | 0.9008 | 0.8969 | 0.8932 | 0.8986 | 0.9012 | +0.0004 | -0.0039 |
| Low-quality | 17 | 0.8990 | 0.8949 | 0.8898 | 0.8996 | 0.8986 | -0.0005 | -0.0041 |

## RAV by device (image mean over seeds)

| Group | n | `rgb` | `hybrid` | `clahe` | `enh3` | `hybrid_weber` | hw − rgb | hybrid − rgb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TOPCON TRC-50EX + DXC-950P | 71 | 0.8340 | 0.8479 | 0.8412 | 0.8484 | 0.8429 | +0.0088 | +0.0139 |
| TOPCON 3D OCT-2000 FA Plus | 61 | 0.8438 | 0.8531 | 0.8491 | 0.8505 | 0.8504 | +0.0066 | +0.0093 |
| TOPCON 3D OCT-1000 MARK II | 28 | 0.8649 | 0.8599 | 0.8533 | 0.8541 | 0.8548 | -0.0101 | -0.0050 |
| TOPCON DRI OCT Triton plus - Fundus | 10 | 0.8124 | 0.8365 | 0.8330 | 0.8313 | 0.8331 | +0.0207 | +0.0242 |
| TOPCON DRI OCT Triton plus | 8 | 0.7570 | 0.7788 | 0.7715 | 0.7720 | 0.7724 | +0.0154 | +0.0218 |
| TOPCON 3D OCT-1000 | 8 | 0.8803 | 0.8621 | 0.8584 | 0.8697 | 0.8567 | -0.0236 | -0.0182 |
| TOPCON TRC-50VT - Analog Fundus Camera | 7 | 0.6033 | 0.6178 | 0.6202 | 0.6183 | 0.6100 | +0.0067 | +0.0146 |
| TOPCON TRC-50IX + D7100 | 7 | 0.9073 | 0.9065 | 0.8971 | 0.9079 | 0.9081 | +0.0008 | -0.0008 |
| TOPCON TRC-50DX + D7100 | 6 | 0.8926 | 0.8954 | 0.8876 | 0.8981 | 0.8956 | +0.0030 | +0.0028 |
