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
- **ep57 to locked** is the trainer change. LoRA was already training in ep57. Do not call that step a LoRA isolation. Mohamed's note still compares the relabel gain with that earlier step.
- **Same comparison, labels only.** R2 was trained from scratch in its own run, not from the locked weights. Locked ep14 and R2 ep14 use the same trainer and the same epoch index. Only the labels differ.
- **SICAP.** R2 does not change cancer Dice and raises false cancer from about 49% to 66%. R3 comes back to about 50% and cancer Dice is +0.037. Patient bootstrap and R3 ISUP are the missing intervals, not a change to this claim.
- **PANDA+.** Cancer Dice 0.64 to 0.70 to 0.72 is an improvement. About a third of benign pixels are called cancer by every model. R3 is the lowest, 27%. PANDA+ has only cancer slides. The paired slide bootstrap and the PANDA val count on the 95 benign slides are the uncertainty, not a different claim.
- **Normal closing** is not the official number. One radius, locked on R3 Train (radius 24), applied to ep57, locked ep14, R2, and R3. Official score stays radius 0.
- **G5 detector.** Report the Train-locked tissue score with CIs, then freeze.
