# G5 slide detector — Train-locked Youden

## Score (deployable, Mohamed 2026-11-18)
**pred G5 / all tissue** (blank-skip tile proxy when `tissue_px` not stored). No GT mask.

Legacy (do not use for deployment): pred G5 on annotated / `ann_px`.

## Zero-shot R3 ep6 — tissue score

| | n | G5 | AUC | TrainThr sens/spec |
|--|--:|--:|--:|--|
| **Train pool S1+S2+S3** | 275 | 47 | 0.802 | thr=0.00352 → 0.766 / 0.711 |
| S1 Test | 45 | 12 | **0.932** | 0.833 / 0.788 |
| S2 Test | 16 | 3 | **1.00** | 1.00 / 0.615 |
| S3 Test | 67 | 22 | **0.760** | 1.00 / 0.533 |

S2 has 3 positive cores, so an AUC interval of 1.000 to 1.000 is not useful. Counts at the same Train cutoff, exact binomial 95% intervals (Clopper–Pearson):

| | sensitivity | specificity |
|--|--|--|
| S1 Test | 10/12 (0.516–0.979) | 26/33 (0.611–0.910) |
| S2 Test | 3/3 (0.292–1.000) | 8/13 (0.316–0.861) |
| S3 Test | 22/22 (0.846–1.000) | 24/45 (0.379–0.683) |

S3’s interval counts slides. Those 67 slides are 12 specimens.

(Mohamed quoted ~0.93 / 1.00 / 0.78 — same ballpark; small gap = tissue mask definition.)

## SICAP-FT e6 — tissue score

| | AUC | TrainThr sens/spec |
|--|--:|--|
| Train pool | 0.860 | thr=0.00125 → 0.957 / 0.662 |
| S1 Test | 0.924 | 0.917 / 0.697 |
| S2 Test | 1.00 | 1.00 / 0.615 |
| S3 Test | 0.859 | 1.00 / 0.489 |

JSON: `evaluation/aggc2022/g5_slide_detect/{zs,sicap}_tissue_trainlocked.json`
