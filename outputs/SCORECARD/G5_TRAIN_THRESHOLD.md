# G5 slide detector — Train-locked Youden

## Score (deployable, Mohamed 2026-11-18)
**pred G5 / all tissue** (blank-skip tile proxy when `tissue_px` not stored). No GT mask.

Legacy (do not use for deployment): pred G5 on annotated / `ann_px`.

## How the interval is calculated
Subset1 and Subset2: one slide is one core. Sensitivity and specificity use an exact binomial interval on slides. AUC resamples slides (10,000 draws, seed 0).

Subset3: 67 slides are 12 specimens. Draw the 12 specimens with replacement and keep every scanner slide of each drawn specimen. 10,000 draws, seed 0.
- AUC and specificity use the 2.5 and 97.5 percentiles of those draws.
- Sensitivity does not. The 22 positive slides are 4 specimens, and every one of those slides was called G5, so every draw has sensitivity 1. Report 4/4 specimens with an exact binomial interval.

Subset2 AUC is 1.000 on 3 positive cores. That bootstrap stays at 1.000 to 1.000 and is not reported.

## Zero-shot R3 ep6 — tissue score
Train cutoff 0.00352. Train pool: 275 slides, 47 G5, AUC 0.802, sensitivity 0.766, specificity 0.711.

| | What to report |
|--|--|
| S1 Test | 10/12 slides (0.52 to 0.98); 26/33 slides (0.61 to 0.91). AUC 0.932 (0.833 to 1.000). |
| S2 Test | AUC 1.000, 3 positive cores. No interval. |
| S3 Test | 22/22 slides (4/4 specimens, 0.40 to 1.00); 24/45 slides (8 specimens, 0.28 to 0.77). AUC 0.760 (0.607 to 0.872). |

S3 slide counts stay 22/22 and 24/45. The old slide intervals were sensitivity 0.846–1.000 and specificity 0.379–0.683. Those treat the 67 slides as independent.

## SICAP-FT e6 — tissue score
Train cutoff 0.00125. Train pool AUC 0.860, sensitivity 0.957, specificity 0.662.
S3 sensitivity and specificity use the same specimen rule as above. S3 AUC below is the point value; a specimen interval was not saved for this model.

| | AUC | Sensitivity | Specificity |
|--|--|--|--|
| S1 Test | 0.924 | 11/12 (0.615–0.998) | 23/33 (0.513–0.844) |
| S2 Test | 1.000 | 3/3 (0.292–1.000) | 8/13 (0.316–0.861) |
| S3 Test | 0.859 | 4/4 specimens (0.398–1.000) | 22/45 (0.133–0.850) |

JSON: `evaluation/aggc2022/g5_slide_detect/{zs,sicap}_tissue_trainlocked.json`
AUC intervals: `zs_tissue_trainlocked_auc_ci.json`
