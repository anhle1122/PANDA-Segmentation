# Paper decisions (Omar)

## 2026-11-11 — AGGC primary model

**Locked:** Zero-shot PANDA R3 ep6 is the **primary** model in the paper.

- Checkpoint: `outputs/checkpoints/uni2_upernet_raw_opt3_omar6_round3_ep7ref/epoch_006_cancer_0.3488.pth`
- Reason: never trained on SICAP or AGGC; native-raw results show SICAP fine-tuning neither helped nor hurt AGGC much; S1 ZS did not beat the 0.621 SICAP number Omar hoped ZS would beat.
- SICAP-FT (`epoch_006_cancer_0.6893.pth`) → **supplement** only.

Quote (Omar → Anh):
> i expected the zero shot model to beat 0.621 on S1 at native but it didnt. so with everything at native raw it seems fine tuning on SICAP neither helped nor hurt AGGC significantly. lets keep the zero shot model as the primary model in the paper since it didn’t see both datasets and SICAP fine tuning can go in supp or something

## 2026-11-11 — G5 framing (Omar)

In the paper, frame G5 as:

- **Under-called by about one grade on whole mounts**; **over-called on biopsy cores**
- **Pixel Dice** on AGGC Test native raw: about **0.03–0.39** (S3 floor ~0.03–0.04, S1 ~0.38–0.39)
- **Slide-level presence** still detectable: AUC about **0.83–0.94** (Train-locked thr for sens/spec)
- Same checkpoint on **PANDA+**: G5 Dice **0.696** (~0.68 as Omar rounded)
- Clinical note: a one-grade miss on G5 still matters (**4+4 vs 4+5**)

Primary model for this story remains zero-shot R3 ep6.

## 2026-12-03 — What Mohamed said to report

Primary model stays zero-shot R3 ep6. It was chosen on PANDA+. Switching the paper model to R2 now would be picking on the AGGC Test set.

Report these claims:

- **AGGC.** Relabeling helps. Locked ep14 to R2 is positive, and the 95% interval stays above 0, on all 3 Test subsets and on Subset1 and Subset2 Train. That step is larger than ep57 to locked. Subset3 Train was the missing check; it is now in and agrees (+0.085, 0.073 to 0.096, 26 specimens). R2 to R3 is mixed, so one relabel round is enough. The main AGGC number is Test, radius 0. Train is the supplement.
- **ep57 to locked** is the training-configuration step. Do not call it a LoRA isolation. The epoch-57 file is not an all-zero LoRA checkpoint; the details are in the 2026-12-12 note.
- **Same comparison, labels only.** R2 was trained from scratch in its own run, not from the locked weights. Locked ep14 and R2 ep14 use the same trainer and the same epoch index. Only the labels differ.
- **SICAP.** R2 does not change cancer Dice and raises false cancer from about 49% to 66%. R3 comes back to about 50% and cancer Dice is +0.037. Patient bootstrap and R3 ISUP are the missing intervals, not a change to this claim.
- **PANDA+.** Cancer Dice 0.64 to 0.70 to 0.72 is an improvement. About a third of benign pixels are called cancer by every model. R3 is the lowest, 27%. PANDA+ has only cancer slides. The paired slide bootstrap and the PANDA val count on the 95 benign slides are the uncertainty, not a different claim.
- **Normal closing** is not the official number. One radius, locked on R3 Train (radius 24), applied to ep57, locked ep14, R2, and R3. Official score stays radius 0.
- **G5 detector.** Report the Train-locked tissue score with CIs, then freeze.

## 2026-12-12 — What Omar said to report

Main result: the first relabel helped AGGC on all 6 train/test sets with only the labels changed. R3, the more specific model, is the second story. Journal is CMPB. Draft after the ep57 PANDA val row lands (job **7043005**).

- **Direct locked ep14 → R3.** Do not add the two stepwise intervals. This is the paper model against the matched original-mask model. Paired mean of per-slide weighted F1, 10,000 draws, seed 0. Subset3 resamples specimens. All six intervals stay above 0: Test +0.067 (0.050 to 0.083), +0.091 (0.071 to 0.116), +0.058 (0.032 to 0.084); Train +0.061 (0.049 to 0.074), +0.089 (0.077 to 0.101), +0.061 (0.045 to 0.077). SICAP, 21 patients: cancer Dice +0.037 (0.000 to 0.071); false cancer +0.7 percentage points (−8.7 to +12.8), which includes 0. PANDA+ per-slide cancer Dice: all 48 +0.035 (0.000 to 0.070); clean 30 +0.040 (0.007 to 0.077). Those are unweighted slide means. Pooled PANDA+ cancer Dice is 0.643 → 0.721 (all 48) and 0.597 → 0.712 (clean 30).
- **SICAP false cancer.** R3 reverses the R2 jump (65.5% → 49.6%) but does not go below the original models (ep57 39.6%, locked 48.9%, R3 49.6%). R3 is the lowest false-cancer model on AGGC and on PANDA+.
- **ep57 vs locked is training configuration.** Epoch-57 `lora_B` is not all zeros: 24 tensors, max absolute value 0.106. `lora_A` max absolute value 0.122. The weights moved. They moved only after the resume. Job **5443101** trained this run through epoch 36 with the grade loss on 4 patches, LoRA out of the optimizer, and the 1×1 projection inside `no_grad` (`logs/train_opt3_slidebag_5443101.out` has no `WIRING_OK` line). Job **5445588** resumed at epoch 37, and job **5452266** wrote epoch 57, both with `lora_params_in_optimizer=1179648`, `proj_outside_no_grad=1`, and `WIRING_OK live=64 (not micro=4)`. Locked ep14 (job **5445276**, `resume=none`) had those three lines from epoch 1 and is scored at epoch 14. Same original masks. The step is not a LoRA on/off test.
- **G5.** Train cutoff 0.00352. S1 stays a slide binomial: 10/12 slides (0.52 to 0.98) and 26/33 slides (0.61 to 0.91). S2 is AUC 1.000 with 3 positive cores, and no interval. S3 writes both units in one cell: 22/22 slides (4/4 specimens, 0.40 to 1.00) and 24/45 slides (8 specimens, 0.28 to 0.77). The 0.40 to 1.00 interval is the exact binomial on 4/4 specimens. The 0.28 to 0.77 interval is the specimen bootstrap of specificity (0.277 to 0.771).
- **Kappa, locked ep14 to R3.** Paired slide bootstrap, 10,000 draws, seed 0. Grades 0–5. PANDA val (472, clinical): 0.386 to 0.621, difference +0.235 (0.157 to 0.315). PANDA+ (48, expert mask): 0.566 to 0.714, difference +0.148 (0.051 to 0.265). Clean 30, same bootstrap: 0.547 to 0.821, difference +0.274 (0.107 to 0.446).
