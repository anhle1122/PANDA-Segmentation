**Update (2026-12-17 09:10 PST):** Omar: S3 G5 cells name slides and specimens together; S2 is AUC 1.000 with 3 positive cores and no interval; abstract needs locked→R3 kappa CI. S3 sensitivity 22/22 slides (4/4 specimens, exact binomial 0.398 to 1.000). S3 specificity 24/45 slides (8 specimens, bootstrap 0.277 to 0.771). Kappa, paired slides, 10,000, seed 0: PANDA val 0.386→0.621, +0.235 (0.157 to 0.315). PANDA+ 48: 0.566→0.714, +0.148 (0.051 to 0.265). Clean 30: 0.547→0.821, +0.274 (0.107 to 0.446).

**Update (2026-12-12 10:20 PST):** Direct locked ep14 → R3, same bootstrap as the stepwise tables (10,000, seed 0, S3 by specimen, SICAP by patient, PANDA+ by slide). Not the sum of the two steps. AGGC paired mean wF1: S1/S2/S3 Test +0.067 (0.050 to 0.083), +0.091 (0.071 to 0.116), +0.058 (0.032 to 0.084, 12 specimens); Train +0.061 (0.049 to 0.074), +0.089 (0.077 to 0.101), +0.061 (0.045 to 0.077, 26 specimens). SICAP cancer Dice +0.037 (0.000 to 0.071); nc→cancer +0.007 (−0.087 to +0.128). PANDA+ slide-mean cancer Dice +0.035 (0.000 to 0.070) on all 48 and +0.040 (0.007 to 0.077) on clean 30. ep57 `lora_B` 24/24 nonzero, max abs 0.106 (`epoch_057_cancer_0.3852.pth`). Process through epoch 36 is job 5443101 (grade loss on 4 patches, LoRA not in the optimizer, projection inside no_grad). Epoch 57 was written by job 5452266 after the corrected resume (5445588 at epoch 37): `lora_params_in_optimizer=1179648`, `proj_outside_no_grad=1`, `WIRING_OK live=64`. Locked ep14 is job 5445276, cold start, those three lines from epoch 1. Call ep57→locked training configuration. G5 Test at thr 0.00352, exact binomial: S1 10/12 and 26/33; S2 3/3 and 8/13; S3 22/22 and 24/45. ep57 PANDA val ISUP job **7043005** (L40S). Wording and tables: `outputs/SCORECARD/PAPER_DECISIONS.md`.

**Update (2026-12-06 11:21 PST):** Radius 24 Test closing finished 2026-12-03 22:18–22:23 (jobs 6985041–6985044). Official → closed wF1 S1/S2/S3: R3 0.609→0.655, 0.533→0.583, 0.539→0.573; R2 0.620→0.658, 0.518→0.568, 0.573→0.601; ep57 0.494→0.537, 0.470→0.520, 0.437→0.472; locked 0.531→0.580, 0.444→0.499, 0.475→0.514. Grades unchanged. R2 PANDA val (6985071) calls cancer on 95/95 metadata-ISUP-0 slides.

**Update (2026-12-03 21:40 PST):** SICAP official patient bootstrap (21 patients, 10,000): cancer Dice ep57→locked −0.002 (−0.013 to +0.014), locked→R2 +0.001 (−0.026 to +0.027), R2→R3 +0.035 (+0.003 to +0.072). False-cancer rate +0.093, +0.166, −0.159, all three intervals exclude 0 except the cancer steps before R3. R3 ISUP 12/31. PANDA+ pooled cancer 0.642/0.702/0.721 (all 48) and 0.597/0.674/0.712 (clean 30). Per-slide mean bootstrap all 48: locked→R2 +0.060 (0.020 to 0.102), R2→R3 −0.025 (−0.063 to +0.007). Clean 30: +0.056 (0.005 to 0.111), −0.017 (−0.067 to +0.027).

**Update (2026-12-03 21:32 PST):** Mohamed's paper claims recorded in `outputs/SCORECARD/PAPER_DECISIONS.md`. R2 `training_log.csv` epoch 1 cancer Dice 0.246 (locked ep14 is 0.388), cold start, same trainer, epoch 14 vs epoch 14. S3 Train paired wF1 locked→R2 +0.085 (0.073 to 0.096, 26 specimens). G5 tissue-score AUC bootstrap (10,000, S3 by specimen): S1 0.932 (0.833–1.000), S2 1.000 (1.000–1.000), S3 0.760 (0.607–0.872). JSON `outputs/evaluation/aggc2022/g5_slide_detect/zs_tissue_trainlocked_auc_ci.json`. Radius 24 Test-only closing is **6985041–6985044**. SICAP official per-slide CM **6985065–6985068**, patient bootstrap **6985072**. PANDA+ leak split locked **6985069**, R2 **6985070**, paired bootstrap **6985073**. R2 PANDA val ISUP **6985071**.

**Update (2026-12-03 20:40 PST):** Normal-closing wide sweep: locked ep14 **6876159** completed (radius 32, S1+S2 Train only). Test Normal Dice S1 0.428→0.782, S2 0.471→0.823, S3 0.406→0.689. R3/R2/ep57 **6876156–6876158** TIMEOUT at 2 days during Subset3 Train radius 96. Train mean wF1 peaks at radius 24 for all three (R3 0.619, R2 0.612, ep57 0.514) and falls after that. Test apply at radius 24 queued **6984887–6984889**. Locked S3 Train eval **6874564** completed 2026-12-01 (144 slides).

**Update (2026-11-30 20:26 PST):** Normal closing wider sweep submitted on defq. Radii through 96. Jobs **6876156–6876159** for R3, R2, ep57, locked ep14. Locked ep14 Train lock uses S1+S2 only until S3 Train maps finish (**6874564**). Official AGGC number remains radius 0.

**Update (2026-11-30 13:35 PST):** Locked ep14 (`uni2_upernet_raw_opt3_omar6_locked/epoch_014_cancer_0.3885.pth`, original masks) scored on SICAP official and AGGC S1/S2 Test+Train and S3 Test. The Nov 18 “ep14” table was `round2_ep14ref/epoch_014_cancer_0.3248.pth`. Paired bootstrap (specimen on S3; missed G5 already 0): locked→R2 wF1 is positive on every finished split (S1 Test +0.084, S2 Test +0.054, S3 Test +0.100). R2→R3 is negative on S1 and S3 and positive on S2. SICAP cancer stays ~0.345 from ep57 through R2, then R3 0.382; R2 NC falls to 0.512. S3 Train incomplete (H200 **6690549** preempted at 48/144); L40S rerun **6874564**. R3 PANDA+ benign Dice 0.717, precision 0.835, recall 0.628. Numbers: `outputs/evaluation/aggc2022/bootstrap/locked_ep14_vs_r2_r3.json`.

**Update (2026-11-23 09:08 PST):** Locked ep14 S3 Train left the L40S dependency queue (**6690547** cancelled while still pending) and is **6690549** RUNNING on preemptable H200 `cp096` (192G, ALLOW_H200=1). Same OUT_DIR. No checkpoint inside the eval: preemption restarts from the first slide.

**Update (2026-11-23 09:06 PST):** Locked ep14 SICAP official **6690546** done. cancer 0.3449, NC 0.6579, G3 0.2865, G4 0.5613, G5 0.1870, nc_to_ca 0.4889, ISUP 12/31. Dir `outputs/evaluation/sicapv2/official_epoch_014_cancer_0.3885`.

**Update (2026-11-23 09:03 PST):** Locked ep14 (`uni2_upernet_raw_opt3_omar6_locked/epoch_014_cancer_0.3885.pth`, original masks) submitted for SICAP official + AGGC S1/S2/S3 Test and Train, native raw, argmax maps. Jobs **6690543–6690547** (S3 Train 192G after the 96G wave). R3 ep6 PANDA+ per-class Dice (benign row) **6690548**. Why: first relabeling effect is locked ep14 vs R2, not ep57 vs locked ep14 (LoRA was already training after the grouped resume). R2 vs R3 is the extra round and was not consistent across subsets. Missed-G5 Dice stays 0 in the comparison table once CSVs land.

**Update (2026-11-11 13:17 ):** S3 G3 median≪pooled explained (bimodal per-slide; pooled mass-weighted). Normal stroma crops job **6499282** (between glands vs on glands) for Omar annotation-granularity check. G5 paper framing locked (pixel Dice 0.03–0.39; slide AUC 0.83–0.94; PANDA+ G5 0.696; one-grade miss still clinical).

**Update (2026-11-11 12:52 ):** **PAPER DECISION (Omar) — LOCKED.** AGGC native-raw: SICAP-FT neither helped nor hurt vs PANDA R3 ep6 zero-shot (S1 ZS did not beat 0.621). **Primary model in paper = zero-shot** `epoch_006_cancer_0.3488.pth` (never saw SICAP/AGGC). **SICAP-FT** `epoch_006_cancer_0.6893.pth` → supplement only. See `outputs/SCORECARD/WHAT_IS_WHAT.md`.

**Update (2026-11-11 12:42 ):** G5 slide detector sens/spec now use Youden threshold locked on pooled Train S1+S2+S3 (n=275), applied to each Test subset. ZS thr=3.87e-3; SICAP thr=3.64e-3. Test sens/spec ≈ 0.92/0.79 (S1), 1.00/0.77 (S2), 1.00/0.76 (S3). AUCs unchanged. Prior Test Youden was in-sample (esp. S2 1.0/1.0).

**Update (2026-11-09 19:54 ):** Rerun ZS AGGC Subset3 Train native raw after OOM **6442465** (~93/144, 96G, no CSV). New job **6476097** 192G BATCH_TILES=4 → . SICAP S3 Train already done (wF1 0.627). Extra unseen check only — do not pool with Test.

## AGGC2022 zero-shot evaluator (2026-10-29 20:40 PDT)

**Update (2026-11-07 10:19 PST):** Per-slide rescores so Omar can have median/IQR + paired bootstrap on Train too. S2 Train old CSVs had only Gleason (**6442736/37**). S1 Train first-time perslide (**6442738/39**, 94 TIFFs). S3 Train already writing per-slide.

**Update (2026-11-07 09:50 PST):** Subset3 Train native-raw eval for both models. Why: Test n=67 is 12 specimens, not 67 independent slides; full S3 (211 images) is already on disk. Train 144 is unseen for this stack. Jobs **6442465** ZS, **6442466** SICAP-FT. Report separately from Test; never pool.

**Update (2026-11-03 21:13 PST):** Omar wants PANDA R3 ep6 zero-shot and SICAP-FT on all three Test subsets, native raw only. SICAP S1/S2/S3 perslide are done (S3 wF1 0.551). ZS S1 on disk was n=2 smoke; submitted **6392135/36/37**. G5 annotated-area fraction separates G5 vs no-G5 slides (SICAP AUC 0.93/1.00/0.83). Paired bootstrap waits on ZS perslide CSVs. S3 scanner figure: `outputs/evaluation/aggc2022/g5_slide_detect/s3_scanner_wf1.png`. Official GC leaderboard is weighted F1 only; Huo et al. Comm Med GP5 F1 0.44 is their model, not a published Test-set class table.

**Update (2026-11-02 21:31 PST):** S2 raw perslide **6384213** done. Empty-tile skip hits annotated pixels on **16/16** S2 Test cores (median ~0.40% of annotated, max 1.36%). Not zero. S2 per-slide wF1 median **0.646** (IQR 0.519–0.755) vs pooled **0.479**. QC **6384212** failed because the wrapper assigned bash `GROUPS` (logged `groups=23247`); fixed to `AGGC_GROUPS` + `+` separators. Stain-vs-tissue **6384258** (`--no-skip-check`); S1 skip **6384259**; S1 perslide **6384260**. S2 Macenko **6384214** and S3 **6384215** still running. Macenko S2 log has no “too little tissue” abort on the cores scored so far.

**Update (2026-11-02 21:15 PST):** Skip-vs-annotation + Macenko thumbnail stain dump + per-slide Dice. Subset3 Test listed (67 WSIs). Jobs **6384212** CPU QC; **6384213/14** S2 raw vs Macenko perslide; **6384215** S3 Test. Paired bootstrap lives in `scripts/aggc_slide_stats.py`. Prior pooled S2 Macenko wF1 0.423 vs raw 0.479.

**Update (2026-11-02 20:39 PST):** S1 any-G5 **6365467** finished. Split by GT G5 presence. Pixel recall on G5 slides: S1 0.356, S2 0.582. Pathologist-style “any G5 on annotated tissue”: 12/12 and 3/3, but Gleason-has-5 only 7/12 and 2/3. No-G5 FP area almost all G4 (S1 99.4%, S2 75.9%). Gleason does not invent S1 G5 slides (0/33); any-pixel does (23/33 on tissue).

**Update (2026-10-31 15:50 PDT):** Subset2 Test any-G5 done (**6365466**). Slide-level if any pred G5 pixel: recall **3/3**, FP **9/13** (7/13 if ignore pred-G5 only on unannotated bg). Gleason primary/secondary had hidden Test_10 (called `4+3` but 43,377 pred-G5-on-G4 + 2,524 on true G5). Annotated pred-G5 still 83% true G4. S1 job **6365467** still running.

**Update (2026-10-31 14:40 PDT):** Any-G5 (any predicted G5 pixel) + per-slide pred-G5 vs mask. **6365442** only scored Test_3 (`--export` comma split). On Test_3 annotated pred-G5: G4 11165, Normal 1218, G3 0, G5 0. **6365466** all 16 S2 Test; **6365467** all 45 S1 Test. Commit `079535f`.

**Update (2026-10-31 14:34 PDT):** Per-slide pred-G5 vs mask class (`--slides` + `pred_g5_on_*` columns). **6365442** scores only Subset2_Test_3 and _14 (the two no-G5 cores called 4+5) at native raw, own OUT_DIR `.../sicap_ft_replay03_e6_ep006_native_subset2_g5fp_slides`. Why: those slides have no GT G5; need to know if pred-G5 lands on G4 or G3. Commit `5fb517f`. **6365288** unchanged.

**Update (2026-10-31 12:06 PDT):** Redo Subset1 Test native + slide Macenko. **6358582** was OOM-killed (64G, 3h16, exit 125). **6365288** RUNNING on 1×L40S `cp077` at **192G**, `BATCH_TILES=4`, same ckpt `epoch_006_cancer_0.6893.pth`, `OUT_DIR=.../sicap_ft_replay03_e6_ep006_native_subset1_macenkonorm_slide`. All other Test cells for Subset1/2 are already on disk; Subset1 Train still not scored.


- **Why:** AGGC2022 is a 5-class (Stroma/Normal/G3/G4/G5) prostate segmentation challenge; want a zero-shot number from the PANDA/SICAP UNI2 Opt3 stack before/alongside the SICAP Stage-B result. User: build it now, don't wait for Stage B to finish.
- **What:** New `src/evaluate_aggc2022.py` + `scripts/slurm_eval_aggc2022.sh` (gpu/L40S only, never H200). Per slide: (1) GT index map from raw per-class binary masks, painted Stroma→Normal→G3→G4→G5 (last write wins = most-malignant-wins, matching AGGC's documented convention); (2) model's 6 output channels already use AGGC's exact 0..5 index order, so argmax needs **no class remap**; (3) tiled whole-slide inference at 512px, cheap mean>220/std<12 tissue check skips blank-white tiles before the model forward (Subset1 whole-mounts are mostly scanner background), stitched then nearest-resized back to native resolution; (4) AGGC's fixed scoring step — downsize both GT and pred by 10x (ceil, nearest) to the official "2x index image"; (5) one 6×6 confusion matrix per (subset, split, scale) group (never pooled across groups), near-verbatim port of `jydada/AGGC2022/eval.py`'s weighted-F1 (precision denominator drops gt==0 predictions; recall ignores row 0) — F1 here is numerically the same as per-class Dice. Native scanner mpp fixed at Akoya ≈0.500553 (Subset1/2 manual annotation is Akoya-only); Subset3 (multi-scanner, registered masks) is explicitly out of scope for this script.
- **Checkpoint used:** zero-shot R3 ep6 (`epoch_006_cancer_0.3488.pth`). Its PANDA+ clean-30 was already on disk (`epoch_eval/opt3_omar6_round3_ep7ref/ep006/panda_plus_clean30.json`: cancer_dice_clean30 **0.7122**, isup_clean30 **0.7667**) — no PANDA+ rerun needed for this checkpoint.
- **Bugs caught before launch:** (1) `--batch-tiles 24` OOM'd on the L40S's 44G (729M-param UNI2-h backbone + UPerNet needs ~16G+ per batch at this size) → dropped default to **8**. (2) First Slurm wrapper used an env var named `GROUPS`, which collides with Bash's own reserved `GROUPS` builtin (array of the caller's group IDs) and silently got overwritten — renamed to `AGGC_GROUPS`.
- **Result (in progress):** Subset1 images are enormous whole-mounts (one Test slide = 46080×90720px ≈ 16k tiles at 512px) — native-scale smoke (**6355217**, 2 slides) was still on slide 1 after ~9 min even with the bg-skip. Split the work to get a read sooner: **6355246** = Subset2 Train+Test full native (small core-biopsy images, expect fast), **6355247** = Subset1 to10x 2-slide smoke (resample toward SICAP's ~1.0 µm/px, ≈4× fewer tiles than native) to compare wall-time.
- **Decision:** Don't commit to a full Subset1 native-scale run until 6355217/6355247 report back; likely path is to10x-first for Subset1 (or splitting Subset1 slides across multiple L40S jobs) given the tile-count gap vs native. Subset2 full run proceeds regardless (cheap). Re-run against the Stage-B checkpoints once they finish.

**Update (21:16 PDT):** Subset2 finished (`epoch_006_cancer_0.3488_native`): **Train** weighted-F1 **0.555** (Dice: Stroma 0.755, Normal 0.556, G3 0.799, G4 0.650, G5 **0.117**), **Test** weighted-F1 **0.533** (Stroma 0.737, Normal 0.542, G3 0.773, G4 0.637, G5 **0.083**). Two zero-shot failure modes visible: (1) G5 recall is OK (0.51–0.58) but precision is terrible (0.05–0.06) — model overcalls G5 broadly; (2) Normal recall is low (0.39–0.40, high precision 0.90) while Stroma recall is near-ceiling (0.95–0.97, low precision 0.60–0.62) — reads as Normal-gland-vs-Stroma confusion, consistent with the standing concern that the SICAP NC-merge fine-tune may have degraded PANDA's stroma/benign split (SICAP never had that split to teach it). Added a **descriptive-only** per-slide `derive_grade()` readout (same fn as PANDA/SICAP, on the model's own predicted pixel counts) + per-group ISUP histogram to `slides.csv`/`summary.json` — AGGC has no slide-level ISUP/Gleason label at all, so this is a sanity log, never an accuracy number, and `grade_head` is still never loaded (confirmed: only `seg.*` is loaded, per `evaluate.py`'s `load_model_weights`). Killed the in-progress Subset1 to10x run (6355262, ~23 min in) and relaunched (**6355418**) rather than risk a second full ~2.5h pass later; Subset2 rerun too (**6355419**, cheap) so both carry the new field.

**Update (2026-10-30 10:38 PDT):** Subset1 Train annotations are slides 1–105, but `Train/images` only had 41 TIFFs. The rest of the download sits in `_incoming/batch4` (19 loose TIFFs + 35 inside zips = 95 unique slides). `scripts/organize_aggc2022_layout.py` installs those into `Subset1/Train/images` and moves `_incoming` to `_archive/incoming`. Skips `Subset1_Train_76.tiff` (4.5 MB). Still missing images for ids 1, 10, 11, 62, 100–105. Subset1 Train eval is still not submitted. Job **6358779** failed with `OSError: [Errno 116] Stale file handle`. **6358827** completed at 10:44 PDT: 94 TIFFs in `Subset1/Train/images`, still missing ids 1, 10, 11, 62, 76, 100–105. `_incoming` moved to `_archive/incoming`.

**Update (2026-10-30 10:33 PDT):** Test and Train are separate jobs and separate output dirs. Subset1 Test (45) stays as **6358579–82**. Subset2 Test (16) relaunched as **6358601–04** after cancelling the combined Train+Test jobs. Subset2 Train (37) submitted separately as **6358607–10** (pending on the 512G cap). Subset1 Train (41 whole mounts) is not submitted.

**Update (2026-10-30 10:28 PDT):** User said drop the PANDA-checkpoint AGGC runs and keep only yesterday's full train without Tversky. Cancelled **6358355–58**. All eight `epoch_006_cancer_0.6893` jobs are RUNNING.

**Update (2026-10-30 10:24 PDT):** User asked to score the no-held-out SICAP fine-tune on AGGC the same way as the PANDA zero-shot. Checkpoint is Stage-B replay λ=0.3 epoch 6 (`epoch_006_cancer_0.6893.pth`, official SICAP cancer 0.628), not the Tversky twin. Eight L40S jobs cover Subset1 Test and Subset2 Train+Test, each at native and to10×, raw and slide-Macenko. Output dirs are `outputs/evaluation/aggc2022/sicap_ft_replay03_e6_ep006_*` so they do not touch the zero-shot summaries. Gpu partition caps this user at 512G; the four zero-shot jobs hold 384G, so the new jobs request 64G. **6358575** and **6358576** (Subset2 native raw / slide-Macenko) started. **6358577–6358582** are pending on `QOSMaxMemoryPerUser`.

**Update (2026-10-30 10:12 PDT):** User asked for the missing scale on every existing run. Launched four L40S jobs, same R3-ep6 checkpoint, separate output dirs so finished summaries stay put. **6358355** Subset1 Test native raw; **6358356** Subset1 Test native slide-Macenko (2-day walltime; scale_factor=1). **6358357** Subset2 Train+Test to10× raw; **6358358** Subset2 Train+Test to10× slide-Macenko (scale_factor=0.5006). All four printed the expected scale and stain flags on L40S.

**Update (2026-10-30 09:48 PDT):** Slide-level Macenko full runs finished. Same R3-ep6 checkpoint.

| Group | Raw wF1 | Slide-Macenko wF1 | Raw G5 | Macenko G5 |
|---|---|---|---|---|
| Subset2 Train (native) | 0.555 | **0.508** | 0.117 | **0.070** |
| Subset2 Test (native) | 0.533 | **0.476** | 0.083 | **0.066** |
| Subset1 Test (to10x) | 0.586 | **0.624** | 0.308 | **0.347** |

Subset2 (biopsy cores, native): stain norm made G5 precision worse (Test 0.045→0.034) while recall rose (0.51→0.71) — more G5 overcall, lower Dice. Subset1 (whole-mount, scored at ~10×): weighted-F1 and G5 both improved. Decision: slide-level Macenko is not a general fix for the AGGC G5 collapse. Keep raw as the Subset2 number; the Subset1 gain is real but the two subsets disagree, so do not stain-norm everything by default.

**Update (22:10 PDT):** Switched to **slide-level** Macenko (one stain matrix per whole slide, applied identically to every tile) as the standard going forward, after visual QC showed per-tile re-estimation creates both a catastrophic near-blank-tile blowup and a milder tile-to-tile tint seam. `stain_normalize.py`'s own existing slide-level helpers (`estimate_stain_stats`/`transform_with_fixed_stain`) import `patch_filter_rules`, which doesn't exist in this checkout — would have crashed if called. Reimplemented the same math directly in `evaluate_aggc2022.py` using a simple LAB-luminosity tissue mask: `estimate_slide_stain_matrix()` (one stain matrix + max-C from a downsampled whole-slide thumbnail) + `transform_tile_with_slide_stats()` (applies that fixed matrix per tile, tissue pixels only). New `--stain-norm-level {slide,tile}` (default `slide`) on both `evaluate_aggc2022.py` and `viz_aggc_stain_stitch.py`. Slide-level viz: worst brightness drop 32.1 vs tile-level's 35.2, and **no** tiles need the tissue-fraction skip anymore (the matrix doesn't depend on any one tile) — fixes the blowup and the seam together. Separate finding, not a bug: one small patch of unusual blue-stained tissue still renders dark post-normalization regardless of slide/tile level — Macenko's 2-stain (H&E) model doesn't represent non-standard colors well. Relaunched Subset2 at slide-level (**6355685**, replacing tile-level 6355611) and added Subset1 Test to10x at slide-level (**6355694**), alongside the still-running raw-baseline `6355418`, mirroring Subset2's raw/normed pair.

**Update (21:31 PDT):** Dug into *why* G5 Dice is bad: confusion-matrix breakdown shows **~81–82% of all "false G5" pixels** (within AGGC's own precision formula, which excludes gt==background) are **true G4 tissue**, in both splits — Train 270,016/331,893, Test 156,992/190,615. Everything else (Stroma/Normal/G3 confused for G5) is a few % each. G4 and G5 are the hardest adjacent Gleason call even for pathologists, so it's the narrowest-margin boundary and the first to break under domain shift. Confirmed this isn't a baseline checkpoint defect: the same R3-ep6 weights score G5 Dice **0.696** (precision 0.615) on PANDA+ (`epoch_eval/opt3_omar6_round3_ep7ref/ep006/panda_plus_dice_labeled.csv`) — fine in-domain, broken specifically on the AGGC transfer. Added `--stain-norm [--stain-method macenko|vahadane]` to `evaluate_aggc2022.py`: fits one `staintools` normalizer to the same single PANDA reference patch used in the SICAP Macenko work (`stain_norm_sicap.PANDA_REFERENCE`), applied **per-tile inside the existing tiled-inference loop** (no normalized gigapixel copy written to disk; silently keeps the raw tile if `staintools.transform` throws on a near-blank tile). 2-slide smoke (**6355491**) ran clean, G5 Dice 0.083→0.173 on those 2 slides only — not a trustworthy sample size. Launched the full Subset2 run with stain-norm (**6355531**) to compare directly against the existing `epoch_006_cancer_0.3488_native` baseline, same 53 slides.

## Stage B: SICAP full-train, replay λ=0.3, E=6 (2026-10-29 19:39 PDT)

- **Why:** CV (plain heads) and the replay/Tversky sweep both finished. User confirmed replay λ=0.3 (heads λ_slide=λ_grade=0.3 + 16 corrected-PANDA patches/step, λ_replay=0.3) as the standing-best recipe: it fixes the PANDA+ benign/forgetting collapse that plain heads shows (official cancer 0.612 vs heads 0.604; NC→cancer 10.4% vs 8.2%; PANDA+ clean benign 0.772 — the FP-Tversky variant's +0.004/-0.5pt edge was called "did not drop NC→cancer" meaningfully). AGGC2022 zero-shot also wants a model that hasn't forgotten PANDA-style stroma/benign separation.
- **What:** `--sicap-split full_train` added to `src/train_uni2_sicap_finetune.py` (+ `load_split_names` in `src/train/sicap_slide_bag.py`) — loads all of `partition/Test/Train.xlsx` (9959 patches, 124 slides) for train; val_store is an unaugmented **sample of the same train pool** (not held-out), logged only as a sanity signal, never for selection. Raises if `--early-stop-patience` != 0. E recomputed **for the replay-0.3 CV specifically** (not the original plain-heads CV): best epochs Val1=7, Val2=5, Val3=4, Val4=9 (`training_log.csv` under each `uni2_upernet_raw_opt3_sicap_ft_ncmerge_replay03_val{N}`) → sorted 4,5,7,9 → median **E=6**. Train **6354192** (2×L40S), tag `opt3_sicap_ft_ncmerge_fulltrain_replay03_e6`: same init (R3 ep6), LoRA r=8/α=16, decode GN, NC-merge pixel loss, λ_slide=λ_grade=0.3 + λ_slide-warmup, replay-patches=16, λ_replay=0.3, `REPLAY_CORRECTED_DIR=corrections_opt3_omar6_round2_ep14ref_ep007`. 6 epochs, patience 0, cosine T_max=6. New watcher `scripts/watch_sicap_stageB.py` + `slurm_watch_sicap_stageB.sh` (job **6354199**): PANDA+ clean-30 every epoch (drift only — no Val fold exists for this tag, so no per-epoch SICAP eval); official SICAPv2 Test scored once, on the **last** epoch on disk once `TRAINING_COMPLETE.txt` exists (= epoch E, per the frozen recipe's "report epoch E, not a val-picked middle epoch" — deliberately not using the meaningless train-sample "best_cancer").
- **Result:** Launched; wiring confirmed (`sicap_nc_merge=1`, `REPLAY_OK panda_slides=3734`, `lora_params_in_optimizer=1179648`, `train n_slides=124 n_patches=9959`). Pending: 6 epochs × 2×L40S.
- **Decision:** This is one of two Stage-B/C candidates (see the Tversky variant below). Headline = whichever of the two scores better once-each on the official Test; do not launch a third without closing these two first.

**Update (2026-10-30 09:48 PDT):** Both Stage-B trains finished. Headline is the **official Test** (31 slides), scored once on the last epoch — the filename `cancer_*` is the train-pool monitor, not held-out val.

| Run | Last ckpt | Official cancer | mean4 | binary | NC→cancer | ISUP | PANDA+ clean-30 last (peak) |
|---|---|---|---|---|---|---|---|
| replay λ=0.3 E=6 (`6354192`, 2×L40S, done 01:56) | `epoch_006_cancer_0.6893.pth` | **0.628** | 0.702 | 0.730 | 9.4% | 15/31 | 0.701 (ep2 0.710) |
| replay λ=0.3 + Tversky α=0.7/β=0.3 E=7 (`6354433`→`6355727` 2×H200, done 01:57) | `epoch_007_cancer_0.6792.pth` | **0.626** | 0.701 | 0.732 | 9.0% | 15/31 | 0.694 (ep2 0.711) |

Class Dice official: replay NC/G3/G4/G5 **0.924 / 0.684 / 0.691 / 0.510**; Tversky **0.925 / 0.687 / 0.687 / 0.504**. Tversky's early train-sample lead (ep1–2) did not survive. Both beat zero-shot official cancer **0.382** and the 4-fold CV official means (replay **0.612**, replay+Tversky **0.616**). PANDA+ clean-30 stays near the zero-shot floor (R3 ep6 **0.712**) through mid-training, then slips a bit by the last epoch; clean-30 ISUP falls harder (zero-shot 0.77 → last-epoch 0.53 / 0.60). Decision: full-train replay λ=0.3 is the Stage-B winner by a hair; Tversky is not worth the extra epoch. Do not pick an earlier epoch from PANDA+ — the frozen rule is report epoch E.

**Update (19:51 PDT):** User asked to also run the Tversky variant (replay-0.3 CV's closest competitor). E recomputed for **that** CV specifically: best epochs Val1=13/Val2=5/Val3=4/Val4=9 → median **7**. Train **6354433** (2×L40S, `esplhpc-cp080`), tag `opt3_sicap_ft_ncmerge_fulltrain_replay03tv73_e7`: identical to the replay-0.3 Stage B plus `--cancer-tversky-alpha 0.7 --cancer-tversky-beta 0.3`. Watcher **6354434** (same `watch_sicap_stageB.py` pattern). Two Stage-B runs now in parallel; compare both once each hits its last epoch and gets its one official-Test score.

---

## Zero-shot SICAP pred vs mask (2026-10-21 12:34 PDT)

- **Why:** Macenko recoloring left official-style cancer Dice at 0.472 vs 0.473. Need tiles that show the actual mistakes.
- **What:** Job **6203019**, `src/render_sicap_pred_vs_mask.py`, zero-shot R3 epoch 6, official 2,122 tiles, native color. Six-class prediction drawn as-is. Error counts collapse background/stroma/benign to non-cancer.
- **Result:** Interior NC→cancer **48.4%**, cancer→NC **5.6%**. Extreme tiles paint a whole non-cancer field as G4 or G5, or call an entire G3/G4 drawing benign or stroma. Panels: `outputs/evaluation/sicapv2/epoch_006_pred_vs_mask/`.
- **Decision:** No recipe change. The pictures are the zero-shot model, before SICAP fine-tune.

---

## Fold loops on 2×L40S (2026-10-15 22:13 PDT)

- **Why:** One job per fold filled the GPU CPU cap. User asked for replay λ=1 on the remaining folds and the original Tversky (α=0.3, β=0.7) on Val3 and Val4, each recipe kept on one 2×L40S. Not H200.
- **What:** `scripts/slurm_train_sicap_ncmerge_foldloop.sh`.
  - **6183638** replay λ=0.3 + Tversky α=0.7 β=0.3, folds 1–4 in order. Replaces the four parallel jobs (no epoch had been saved).
  - **6183639** replay λ=1, folds 1, 3, 4. Val2 stays the finished run (job 6148305, best ep8). Patience 10.
  - **6183643** original Tversky α=0.3 β=0.7, folds 3 then 4. Val1–2 stay finished. Patience 10.
- **Result (2026-10-19 08:45):** All three loops COMPLETED. Official Test and PANDA+ clean-30 exist for each selected epoch. Tversky α=0.3 β=0.7: held-out cancer 0.635, official 0.602, official NC→cancer 9.2%, PANDA+ clean cancer 0.615 (Val3 official 0.559). Replay λ=1: held-out 0.664, official 0.593, NC→cancer 13.1%, PANDA+ clean 0.701. Replay λ=0.3 + Tversky α=0.7 β=0.3: held-out 0.653, official 0.616, NC→cancer 9.9%, PANDA+ clean 0.706. Replay λ=0.3 remains the joint point (official 0.612, NC→cancer 10.4%, PANDA+ 0.697). FP Tversky did not drop NC→cancer.

---

## Replay λ=0.3 + Tversky α=0.7 β=0.3, 4-fold (2026-10-15 22:03 PDT)

- **Why:** Replay λ=0.3 official NC→cancer is 10.4% (heads 8.2%). Of G5 calls, 53.6% are true NC; true G5 is already called G5 87.9% of the time. FP-weighted Tversky charges extra cancer more than a miss. Val2-only would not be a clean ablation against 4-fold replay λ=0.3.
- **What:** Same as replay λ=0.3 (16 corrected PANDA patches/step, λ_replay=0.3, patience 20, max 30) plus `--cancer-tversky-alpha 0.7 --cancer-tversky-beta 0.3`. The four parallel jobs were cancelled before any epoch file. Now one loop, job **6183638**. Tags `opt3_sicap_ft_ncmerge_replay03_tv73_val{1..4}`.
- **Compare to:** replay-0.3 held-out cancer 0.661, official 0.612, official NC→cancer 10.4%, PANDA+ clean cancer 0.697 / benign 0.772. Val2 alone: official cancer 0.641, NC→cancer 7.7%.
- **Result (2026-10-19 01:26):** Job **6183638** COMPLETED, all 4 folds. Best epochs Val1 ep13 / Val2 ep5 / Val3 ep4 / Val4 ep9. Held-out cancer mean 0.653 (0.636 / 0.663 / 0.696 / 0.616). Official cancer mean 0.616 (0.599 / 0.624 / 0.640 / 0.602). Official NC→cancer mean 9.9% (12.1 / 6.6 / 9.3 / 11.7). PANDA+ clean cancer mean 0.706. Versus replay λ=0.3: held-out 0.661→0.653, official 0.612→0.616, NC→cancer 10.4%→9.9%. The extra penalty on false cancer did not drop NC→cancer.

---

## Replay λ=0.3, 4-fold (2026-10-12 11:38 PDT)

- **Why:** λ=1 replay flipped the error. Heads undercalls (29% of cancer pixels → NC, 5% of NC → cancer). λ=1 replay undercalls only 9% of cancer but marks 13–17% of NC as cancer, and official Dice falls 0.636 → 0.582.
- **What:** Same replay (16 corrected PANDA patches/step) with λ_replay=0.3 on Val1–4. Jobs 6150422–25, watchers 6150426–29. Patience 20, max 30.
- **Keep rule:** Val cancer ≥ that fold's heads number, PANDA+ clean-30 ≥ 0.68, NC→cancer near 5%.
- **Result:** pending.

---

## SICAP Tversky / replay / closing — RESULT (2026-10-12 11:23 PDT)

- **Why:** Test recall-weighted cancer loss, PANDA replay against forgetting, and whether coarse masks (closing) explain the Dice gap.
- **What:** Tversky α=0.3 β=0.7 Val2 **6148303** / Val1 **6148304**. Replay 16 corrected PANDA patches/step Val2 **6148305**. Closing sweep **6148340**. Early-stop patience 10. Selection = Val cancer; replay also required PANDA+ clean-30 ≥ 0.68.
- **Result (best Val epoch vs heads on that fold):**

| run | best ep | Val cancer | nc→ca | SICAP ISUP | PANDA+ clean cancer | PANDA+ benign | official cancer |
|---|---:|---:|---:|---:|---:|---:|---:|
| heads Val2 | 5 | 0.662 | 5.1% | — | — | — | 0.636 |
| Tversky Val2 | 5 | 0.667 | 5.0% | 52% (14/27) | 0.632 | 0.10 | pending (6150388) |
| Replay Val2 | 8 | 0.673 | 12.6% | 56% (15/27) | **0.701** | **0.76** | **0.582** |
| heads Val1 | 8 | 0.614 | 10.1% | — | — | — | — |
| Tversky Val1 | 4 | 0.626 | 9.2% | pending (6150386) | pending (6150389) | pending | pending (6150387) |

  Closing: max cancer-Dice gain +0.051 (seg-only Val4, radius 31). Heads stays within +0.03. Base is best or tied on the zero-shot R3 checkpoints.
- **Decision:** Hole-fill is not a lever. Tversky is not worth a 4-fold run. Replay does the forgetting fix (PANDA+ clean 0.70, benign restored) and fails the official SICAP test (0.582 vs heads 0.636) by calling too much non-cancer as cancer. Do not promote replay to Stage B on this λ_replay=1 setting.

---

## SICAP Val2/Val1: Tversky + joint PANDA replay + closing diagnostic (2026-10-11 20:20 PDT)

- **Why:** Dominant pixel error is cancer called NC/stroma (extent), and SICAP FT forgets PANDA (PANDA+ benign Dice 0.74→≤0.08, cancer recall 0.72→0.52–0.58). Three separate levers, run in parallel so they can be compared on the same fold.
- **What:**
  1. Tversky on G3/G4/G5 (α=0.3, β=0.7), `--cancer-tversky-alpha/beta`; defaults 0.5/0.5 reproduce the old Dice exactly (unit-tested). Jobs 6148303 (Val2), 6148304 (Val1).
  2. Joint replay (`--replay-panda`): 16 PANDA patches/step from random slides (groups of 4), R3 corrected labels (`corrections_opt3_omar6_round2_ep14ref_ep007`), PANDA `segmentation_loss` (α=0.1, include_benign_soft), λ_replay=1, accumulated under DDP no_sync before the synced dummy backward. Patch-level aug only; no scaling. Job 6148305 (Val2, tag `..._replay_val2`).
  3. `src/postproc_sweep_sicap.py` / job 6148340: close/fill predicted cancer (new pixels take nearest cancer grade; cancer never removed), scored on identical argmax maps.
- **Result:** pending (jobs started 20:15 PDT; replay prints `REPLAY_OK`, BAG_LOSS shows `replay≈0.50`).
- **Decision rule:** Tversky/replay judged vs heads on Val cancer, NC→cancer, PANDA+ clean-30; replay epoch picked by Val cancer with PANDA+ clean-30 ≥0.68 floor (explicit exception to the Val-only rule). Sweep ≥+0.05 → coarse-label evidence; flat → true under-segmentation.

---

## SICAP seg-only 4-fold CV (λ_slide=λ_grade=0) (2026-10-02 → done 2026-10-03)

- **Why:** Do the slide/grade heads help when SICAP pixel labels are clean? Same CV schedule as λ=0.3 run (2×L40S, max 30, patience 20, cosine T_max=30) so only the losses differ.
- **What:** Tags `opt3_sicap_ft_ncmerge_val{1..4}_pixelonly`, trains **6094342–45** (preemptable), watchers 6072949 / 6094326–28 (Val per epoch + PANDA+ clean-30 + official Test once on Val-selected ckpt).
- **Result:** All 30 epochs, no early stop. Selected (Val cancer) ep14/23/22/22.
  - Val per fold cancer/mean4/G5/ISUP: V1 0.537/0.635/0.325/48.3%; V2 0.685/0.744/0.692/40.7%; V3 0.643/0.715/0.653/53.3%; V4 0.481/0.595/0.304/47.4%. Mean **0.587/0.672**, NC 0.930, G3 0.598, G4 0.667, G5 0.493, ISUP 47.4%, NC→ca 2.8%.
  - Official Test per fold cancer/mean4/ISUP/NC→ca: V1 0.621/0.698/45.2%/4.6%; V2 0.572/0.660/48.4%/3.6%; V3 0.567/0.656/48.4%/3.1%; V4 0.525/0.624/45.2%/2.8%. Mean **0.571/0.659/46.8%/3.5%**.
  - PANDA+ clean-30 at selected ep: Dice 0.589/0.529/0.437/0.446 (mean 0.500), ISUP 70/67/73/67%.
  - vs λ=0.3 CV: Val cancer −0.055, mean4 −0.044, G5 −0.09, ISUP −10.5 pt; official cancer −0.033, mean4 −0.026, ISUP −4 pt; NC→ca lower (3.5% vs 8.2%); PANDA+ Dice −0.12, PANDA+ ISUP higher.
- **Decision:** Heads help cancer/G5/slide ISUP on SICAP; keep λ_slide=λ_grade=0.3. Seg-only is more conservative (fewer NC→cancer FPs) but misses more cancer. Stage B/C still awaits user.
- **Result (2026-10-04 12:25):** Zero-shot R3 ep6 slide ISUP Val2–4 (job 6115160): Val1–4 37.9/55.6/53.3/42.1%, mean **47.2%**; zero-shot NC→ca mean 42.2%. So slide ISUP: zero-shot 47.2% ≈ seg-only 47.4% < heads 57.9% (official: 38.7% / 46.8% / 50.8%). Fine-tuning the seg head alone fixes Dice and NC→ca but not slide ISUP; the slide/grade losses do. 19 missing per-epoch evals backfilled (6115161–79).

---

## SICAP 4-fold: λ_slide=λ_grade=0.3 vs 0 — RESULT (2026-10-04 12:20 PDT)

- **Why:** First controlled test of the slide/grade heads with everything else fixed (R3 ep6 init, NC-merge pixel loss, patient-level folds, 30 ep max, patience 20, Val-selected by honest cancer Dice).
- **What:** λ=0.3 arm = `val1_p20/val2/val3/val4` (6072024–27); λ=0 arm = `val{1..4}_pixelonly` (6094342–45, COMPLETED, 30 ep each). Scored from `outputs/evaluation/sicapv2/<ckpt>/sicapv2_summary.json` + `pseudo_label/epoch_eval/<tag>/epNNN/panda_plus_clean30.json`. Script `/tmp/sicap_ablation_summary.py` (not committed).
- **Result (fold means, Val-selected epoch):**

| arm | cancer Dice | mean4 | NC→cancer | slide ISUP | PANDA+ clean-30 Dice | PANDA+ clean-30 ISUP |
|---|---:|---:|---:|---:|---:|---:|
| λ=0.3 (two heads) | **0.642** | **0.716** | 5.4% | **57.9%** | **0.618** | 55.0% |
| λ=0 (pixel-only) | 0.586 | 0.672 | **2.8%** | 47.4% | 0.500 | 69.2% |

  Per fold cancer (λ0.3 / λ0): 0.614/0.537, 0.662/0.685, 0.680/0.643, 0.612/0.481 — 3 of 4 folds favour two heads. Slide ISUP better in all 4 folds (55/48, 48/41, 60/53, 68/47; n=27–38 slides/fold). λ=0.3 peaks early (ep4–13), λ=0 late (ep14–23). λ=0 fine-tune loses PANDA+ (0.50 vs 0.62) — slide term protects the source domain.
- **Read:** Global composition term raises grade-level Dice and slide agreement and preserves transfer, but **roughly doubles NC→cancer mass** (5.4% vs 2.8%). Helps structure, pushes false positives — the two effects are separable and that is the Aim-2 target.
- **Decision:** Two-head stays default for SICAP Stage B. Report both arms; never quote the Dice gain without the NC→cancer cost. Official Test still only on selected ckpts.

## SICAP Val1 pixel-only ablation (λ=0) (2026-09-30 17:02 PDT)

- **Why:** Ask whether L_slide / L_grade are needed when SICAP pixels are reliable. Keep 4-fold CV recipe unchanged; one controlled Val1 ablation.
- **What:** Tag `opt3_sicap_ft_ncmerge_val1_pixelonly`. Same NC-merge pixel loss, init R3 ep6, fold1, patience 20, max 30. `LAMBDA_SLIDE=0 LAMBDA_GRADE=0`; no slide warmup; skip live ISUP forward when both λ=0. Train **6072948** (2×H200), watcher **6072949** (`sicap_ncm_pixonly`). Selection = honest Val1 Test cancer Dice (same as CV).
- **Result:** Submitted PD Priority behind current CV L40S jobs. Compare selected epoch vs archived NC-merge Val1 ep4 (`epoch_004_cancer_0.6122.pth`: cancer 0.612, NC→ca 9%, slide ISUP 0.483, PANDA+ 0.678/0.682) and vs canonical `val1_p20` when that fold finishes.
- **Decision:** Do not change frozen 4-fold recipe. If pixel-only ≥ ep4 on the four metrics, slide terms optional on SICAP; if worse, slide terms help even with good pixels.

---

## SICAP merged-NC rerun (2026-09-29 11:32 PDT)

- **Why:** 6061707 ignores NC pixels in L_pixel. New run: -log(p0+p1+p2) + Dice FPs; honest in-loop val; official Test headline.
- **What:** Commit **988379e**. Unit test GATE_OK. Smoke job **6062665** (L40S). R3 official Test **6062666**. Do not scancel **6061707/6061716**. Full train launches only if smoke writes GATE_OK.
- **Result:** Pending smoke/Dice-agree. Live ablation still R. 11:36 user chose to launch full H200 **6062694** + watcher **6062695** before the smoke gate; smoke still runs as a check.
- **Result (11:41):** R3 ep6 zero-shot official Test (6062666): cancer 0.38, mean4 0.45, binary 0.49, NC 0.66, G3 0.36, G4 0.49, G5 0.30, NC→cancer 49.6%. Official ≈ Val1 alone (0.40); 0.47 was 4-fold mean.
- **Result (11:53 smoke):** GATE_FAIL on first-vs-last BAG_LOSS only (slide difficulty). Dice agree Δ=0; WIRING/TRAINABLE OK. Full **6062694** already RUNNING (user override). Do not treat as NaN/wiring failure.
- **Decision (11:45):** Ablation 6061707 moves to 2×L40S so 6062694 gets H200. Cancel after ep2 save; resume **6062752** from `latest.pth` with `CODE_SRC` = `520454f` snapshot (old inflated in-loop val, no early stop, same as the original run). Caveat: ablation is now resumed + different GPU from ep3; epoch pick stays by watcher honest Val1 Dice. L40S memory risk: peak 30.8 GB so far, largest slide (339 patches) not yet seen.
- **Result (2026-09-29 18:14):** NC-merge **6062694** COMPLETED. Early-stop ep14; best **ep4** `epoch_004_cancer_0.6122.pth`. Val1 cancer **0.61**, NC **0.93**, NC→cancer **9.1%** (vs R3 zero-shot Val1 0.40 / official 0.38 with ~50% NC→ca). PANDA+ clean-30 **0.68**, ISUP 69% (clean 73%). Later epochs drift (PANDA+ falls; G5 overcall).
- **Result (2026-09-30):** Ablation resume **6062752** finished 30 ep. Inflated in-loop peak ~0.78; watcher honest Val1 ~0.35–0.39 with NC→ca ~60%. NC-merge wins selection metric.
- **Decision:** Select nc-merge **ep4** for official `partition/Test/Test.xlsx`. Ablation: pick by watcher honest Val1 (not best.pth). Official Test for both + final table still pending.
- **Decision (2026-09-30 11:46):** Early-stop patience for nc-merge Val2–4 amended to **20** (max 30). Val1 historical remains patience-10/ep4.
- **Decision (12:54):** Run CV as 4×2 L40S. Select **only** on Val{N} cancer Dice; PANDA+ every epoch as drift only (never selection). Official Test: selected fold ckpts once each after CV (pre-declared) + Stage-B once. Watchers sufficient. QOSMaxGRESPerUser caps us at ~8 L40S with AB trains → Val3/4 queued behind Val1/2.
- **Result (2026-09-30 ~13:03):** User: free L40S for Val3/4 — scancel AB **6042085/6042086** (tau06 / tau07_benign; epoch snapshots through ep30 retained). Val3/4 **6072026/27** RUNNING. All four SICAP nc-merge CV folds now on 2×L40S.
- **Decision (2026-09-30 12:56):** Per-fold: every-epoch Val{N}+PANDA+; select on Val cancer only; official Test once per fold on selected ckpt (a priori) + Stage-B later. Watcher updated. L40S 4×2: v1/v2 R, v3/v4 PD GRES QOS.
- **Decision (2026-09-30 12:03):** Final model = FT on all `partition/Test/Train.xlsx` (9959) for **E=median** of 4-fold best epochs, no val/early-stop; headline = one official `Test/Test.xlsx` pass. CV folds only choose E. Not launched.
- **Result (11:51–11:52):** Val2–4 **6071732/34/36** + Val1 p20 rerun **6071738** (`opt3_sicap_ft_ncmerge_val1_p20`) queued in parallel (4×2 H200). Canonical CV Val1 = p20; old Val1 kept. Official Test still held.
- **Decision (2026-09-30):** Freeze recipe in `outputs/docs/SICAP_NCMERGE_FROZEN_RECIPE.md` (commit **fdc95d9**). Patient_id CV separation verified OK. Propose Val2–4 same recipe; **hold** nc-merge official Test until user confirms. Slide ISUP added to `evaluate_sicapv2` (jobs 6071726–28 for R3 + ncmerge Val1).
- **Decision:** Treat 6061707 as no-NC-supervision ablation; select its ckpt from watcher CSVs.

---

## SICAP NC ignore vs eval honesty (2026-09-29 11:19 PDT)

- **Why:** User: confirm whether eval Dice ignores class 0 (would inflate val / zero-shot).
- **What:** Compared in-loop FT val (`PerClassDiceAccumulator(ignore_index=0)`) vs `evaluate_sicapv2.dice_from_cm` (full 6×6 CM, remap pred 1,2→0).
- **Result:** In-loop val **does** ignore GT=0 → cancer-on-NC not an FP → **inflated** (this is what 6061707 logs / selects on). Zero-shot / watcher SICAP (`evaluate_sicapv2.py`) **does not** ignore NC → 0.47 native / 0.52 MPP×2 / NC→cancer rates **stand**. PANDA+ unchanged.
- **Decision:** Keep **6061707** as no-NC-supervision ablation. Do not launch the merged-NC FT yet. Headline later = official `partition/Test/Test.xlsx` once after Val1 early-stop; score R3 zero-shot on that same holdout. PANDA `ignore_index=0` stays.

---

## SICAP FT from R3 ep6 — live=ALL (2026-09-29 10:52 PDT)

- **Why:** Zero-shot R3 on SICAP MPP x2 cancer 0.523 still NC-overcalls (~30%). Small official SICAPv2 (155 slides, patient CV) exists with slide Gleason->ISUP; fine-tune domain-adapt while keeping Opt3 grade head. User asked allow-all patches for slide loss (no live-64) and free H200.
- **What:** New trainer src/train_uni2_sicap_finetune.py + src/train/sicap_slide_bag.py. Init R3 epoch_006_cancer_0.3488.pth. Val1 patient Train/Test. live=ALL + live-chunk=4 + decoder-ckpt. Restored SICAP eval modules into tracked src/. Watcher scores PANDA+ + SICAP MPP x2 fold-1 per epoch. Protect-NC H200 6050620 cancelled to free GPUs.
- **Result:** Train **6061707** R on 2×H200. Watcher switched to native Val1 Test (job **6061716**); no MPP×2.
- **Decision:** Keep AB L40S trains; do not overwrite R3/R2 tags. External SICAP for this FT is official 10× fold-1, comparable to first R3 native 0.47 not the MPP×2 0.52.

---

## Protect-NC ep2 SICAPv2 MPP×2 (2026-09-28)

- **Why:** Protect-NC did not cut PANDA+ benign→cancer (~28%, same as τ=0.7b). SICAP NC-overcall was the original FP diagnosis.
- **What:** Score PANDA+ peak ckpt `epoch_002_cancer_0.3540.pth` (clean-30 **0.682**) with official 4-fold MPP×2 on L40S. Job **6052782**. Do not touch live trains.
- **Result:** COMPLETED 12:07 PDT (36m, L40S cp078). Cancer **0.497**, binary **0.664**, mean4 **0.580**, NC Dice **0.83**, NC→cancer **28%** of GT-NC (half of pred-cancer is still NC).
- **Decision:** Not a meaningful FP win vs R3 ep6 (cancer **0.523**, NC→cancer **30%**). Better than τ=0.7b ep5 (cancer **0.462**, NC→cancer **46%**). Keep looking at later Protect-NC epochs only if PANDA+ rises; do not treat ep2 as the anti-FP teacher.

---

## Live + λ015 hang-fix resume (2026-08-18)

## Daily progress backfill Aug 19–Sep 26 (2026-09-27)

- **Why:** Worktree wipe deleted DAILY_PROGRESS / EXPERIMENT_LOG; only git through 2026-08-18 remained.
- **What:** Reconstructed day sections from `sacct`, checkpoint/pack mtimes, `epoch_external_scorecard.csv`, and agent transcripts. Synced to root + `outputs/` + `outputs/docs/` mirrors.
- **Result:** Calendar filled 2026-08-19 → 2026-09-26 (quiet stretches collapsed where no jobs). Headline scorecard bests noted: R3 ep6 ≈0.721, R2redo ep16 ≈0.715, R2-corr ep13 ≈0.708, R4 ep29 ≈0.707.
- **Decision:** Treat backfill as reconstructed, not contemporaneous; continue appending live from 2026-09-27 onward.

---

## Protect-NC + AB PANDA+ watchers (2026-09-27)

- **Why:** Cut false-positive grade upgrades on confident non-cancer; stop hand-scoring AB epochs; keep H200 for protect-NC train.
- **What:** Referee pack τ=0.7 + `--protect-noncancer` (NONCANCER={0,1,2}, protect_min_conf=0.6, no include-benign) → `corrections_…_tau07_protectnc`. Train tag `opt3_omar6_ab_tau07_protectnc` job **6050620** 2×H200. AB τ06 / τ07b trains continue on L40S. Generic watcher `watch_ab_panda_plus.py` for both ABs (L40S, exclude cp075/076, EVAL_BS=2). Cancelled R2redo train to free H200; cancelled duplicate manual PANDA+ evals.
- **Result:** R2redo clean30 best ep16 **0.715**; AB τ06 ep10 **0.712**; AB τ07b ep5 **0.692** (ep8–12 unscored at watcher start). Watchers **6050744/6050745** R; first evals **6050746/6050747** R on L40S.
- **Decision:** Watchers own AB PANDA+ going forward. Protect-NC stays separate pack/tag. Do not scancel H200 protect-NC unless asked. Daily progress was wiped from worktree — restored from git (gap Aug 19–Sep 26).

---

| | |
|--|--|
| **Why** | Live **5445588** and λ015 **5445430** FAILED on the same DDP/NCCL hang (pre-fix in-memory trainer). Disk already has `db017c0`. |
| **What** | Resubmit same tags, auto-resume `latest.pth`, 2×H200, 9d. Live **5452266** `ALLOW_LIVE_TAG=1` (mid-ep41 / named ep40). λ015 **5452267** λ=0.15 (mid-ep11 / named ep10). |
| **Result** | Both PENDING (Priority). r2 **5445445** left RUNNING on `cp097` (hang-fix already proven through ep13 val). |
| **Decision** | Confirm start prints `WIRING_OK live=64`. Do not scancel r2. |


## r2 NCCL hang after last bag (2026-08-17)

| | |
|--|--|
| **Why** | Locked r2 **5445276** FAILED 12:35 PDT: NCCL ALLREDUCE timeout after ep10 train 256/256, before the val line. Peak ~29G (not OOM). Last named ckpt **ep9**. |
| **What** | Rank 0 wrote mid-epoch `latest.pth` (~3.3G) while rank 1 entered val. ISUP backward uses `unwrap_model`+checkpoint so it does **not** close DDP `find_unused_parameters=True` buckets; only n&lt;5 used `_dummy_synced_backward()`. Ranks disagreed on allreduce count (numel=1). |
| **Result** | Trainer now: dummy sync **every** non-empty bag; `dist.barrier()` after train loop; val through `unwrap_model`; skip last-bag mid-epoch save. `scripts/test_omar6_wiring.py` prints `ddp_bag_parity_and_val_unwrap_ok`. |
| **Decision** | Pending **5445445** (`opt3_r2_resume9d`) loads disk trainer + `latest.pth` (mid-ep10). Do not scancel live **5445588** / λ015 **5445430** — they still run in-memory old code. |


## Between-round correction pipeline (2026-08-17)

| | |
|--|--|
| **Why** | Run the same cache → validate → ISUP referee → G5-bias loop on several checkpoints without mixing outputs. Start with live ep29. |
| **What** | Parameterized registry (`model_registry.json`) keyed by `{run_tag}_{recipe_version}_epNNN`. Cache skip-if-exists; one L40S via afterany. Referee CPU afterok. Comparison table; **no auto-train**. |
| **Result** | Live ep29 is still **`488c5e7` / `pre_lora_fix`** (LoRA not in AdamW, λ_slide=0.3). VALIDATED (PANDA+ 0.609, ISUP 60.4%). Cache **5446919**, referee **5446920**. |
| **Decision** | Round N+1 label source is a manual pick from `correction_comparison.md` after G5-bias is filled. Next models: locked r2 / λ015, same scripts, different `RECIPE_VERSION`. |


## PANDA / PANDA+ results draft through live ep34 (2026-08-17)

| | |
|--|--|
| **Why** | Need one table of this live run (to ep34) vs Teacher A / first Opt3 / R4 / r2, with PANDA val + PANDA+ Dice + ISUP when it exists. |
| **What** | Wrote `outputs/docs/opt3_this_run/RESULTS_PANDA_PANDA_PLUS.md`. |
| **Result** | Live ep29 PANDA+ **0.609** still best scored. Teacher A peak PANDA+ is ep5 **0.563** (ep42 val 0.742 / PANDA+ 0.554). |
| **Decision** | Prefer PANDA+ for claims. Do not fill missing ISUP with zeros. |


## Live OOM resume (2026-08-17)

| | |
|--|--|
| **Why** | Live **5443101** OOMd ep37 at ~131G (old in-memory trainer, no decoder-chunk). User asked to resubmit that run. |
| **What** | Job **5445588** same tag `opt3_omar6_grouped_soft01`, `ALLOW_LIVE_TAG=1`, 2×H200, 9d. Auto-resume `latest.pth`. Uses **current** Omar-6 wiring (live=64/chunk=4/decoder ckpt). |
| **Result** | PENDING (H200 busy). r2 **5445276** / λ015 **5445430** not cancelled. |
| **Decision** | Continue the live ckpt dir, but do not replay the OOM code path. Confirm start: `WIRING_OK live=64` and ~29G peak. |


## r2 9-day resume queued (2026-08-16)

| | |
|--|--|
| **Why** | Cannot raise TimeLimit on RUNNING **5445276** (denied). 3d wall ends ~Aug 19 14:03 PDT. |
| **What** | Job **5445445** `opt3_r2_resume9d`, same tag `opt3_omar6_locked`, 2×H200, 9d, `dependency=afterany:5445276`. Script auto-resumes `…/opt3_omar6_locked/latest.pth`. |
| **Result** | PENDING (Dependency). No scancel of r2. |
| **Decision** | Continuity without kill. Confirm start: same WIRING_OK + resume path. |


## Teacher A PANDA+ epoch sweep (2026-08-16)

| | |
|--|--|
| **Why** | Only Teacher A ep042 was scored on PANDA+ (0.554). Live ep29 is 0.609 — need to know if any Teacher A epoch on disk beats it. |
| **What** | 13× 1×L40S `slurm_eval_uni2_panda_plus.sh` jobs **5445432–5445444** for ep5/10/…/60 periodics + ep35/41 named. Skip ep42 (done). Skip best/latest duplicates. |
| **Result** | Queued (Priority). Scorecard `outputs/docs/opt3_this_run/teacherA_panda_plus_sweep.csv`. |
| **Decision** | Compare cancer Dice vs live ep29 **0.609**. Disk only has every-5 (+035/041/042), not all 1–60 epochs. |


## r2 / λ015 wall-time (2026-08-16)

| | |
|--|--|
| **Why** | 3-day wall too short for early-peak + later PANDA+ compare. |
| **What** | `scontrol update` TimeLimit=9d on **5445430** (ok) and **5445276** (denied on RUNNING). |
| **Result** | λ015=9d. r2 remains 3d → ends **Aug 19 14:03 PDT** unless admin extends. |
| **Decision** | Do not scancel r2. If wall hits, submit resume on same tag with 9d rather than kill. |


## λ_slide=0.15 ablation (2026-08-16)

| | |
|--|--|
| **Why** | Live ep7 best early PANDA at λ≈0.12; full 0.3 correlates with later val soft. Test target λ=0.15 with standard warmup. |
| **What** | Job **5445430** tag `opt3_omar6_lambda015`, 2×H200, 3-day, Omar-6 locked stack (`live=64`, LoRA in AdamW, decoder ckpt), `LAMBDA_SLIDE=0.15`, warmup **on**. Cold start. Duplicate **5445429** cancel when controller up. |
| **Result** | PENDING. Wall raised to **9-00:00:00** via scontrol. Live **5443101** / r2 **5445276** not cancelled. |
| **Decision** | Parallel ablation only; keep locked default λ=0.3. Compare on PANDA+ once named epochs exist. |

## Per-epoch PANDA / PANDA+ eval + L_slide vs Dice (2026-08-16)

| | |
|--|--|
| **Why** | Train log has Dice/`L_slide` but not PANDA+ Dice, G5 precision, or ISUP match. Need those every epoch, and a plot of whether `L_slide` fights Dice/`L_seg`. |
| **What** | CPU watcher `scripts/slurm_watch_epoch_eval.sh` (`AUTO_SUBMIT=1`, new-epochs-only). Each new `epoch_*.pth` → 1× L40S `scripts/slurm_eval_opt3_epoch.sh`: PANDA ISUP + PANDA+ Dice + PANDA+ ISUP. PANDA val Dice stays the train-log 20k-patch number. Classifier `scripts/classify_lslide_vs_dice.py`. |
| **Result** | Watcher **5445285** R. ep10–27: 7 together, 7 mixed, 2 flat, **2 fighting (ep12, ep23)**. corr(ΔL_slide, ΔDice)=**−0.18**. Ep15 train-log step is both-improved, not the fight signature; G5 gaming still only visible on PANDA+ (ep7 0.569 / 62.5% vs ep15 0.496 / 52.1%). Commit `ee7fb97`. |
| **Decision** | Auto-eval from the next new named ckpt. Do not backfill ep19–27. Teacher packs stay detect-only. Do not scancel **5443101** / **5445276**. |

## Omar-6 locked recipe + decoder-chunk checkpoint (2026-08-16)

| | |
|--|--|
| **Why** | Omar 5b needs grads on 64 patches, not 4. Cat-then-one-backward kept 64 FPN graphs and OOMd. Live 5443101 silently used micro=4. |
| **What** | `torch.utils.checkpoint` per live decoder chunk (chunk=4). Fail-closed: abort if live_n==micro or LoRA not in AdamW. Default tag `opt3_omar6_locked`; refuse live tag. Cursor rule `.cursor/rules/opt3-omar6-recipe.mdc`. |
| **Result** | Tests OMAR6_WIRING_OK. Job **5445276** PENDING (Priority), tag `opt3_omar6_locked`. Live **5443101** not cancelled. Commit `5a23882`. |
| **Decision** | This is the default until the user says otherwise. |

## Omar-6 default-recipe audit (2026-08-16)

| | |
|--|--|
| **Why** | Lock a future default against Omar’s 6 + later add-ons, not against leftover flags. |
| **What** | Scored live **5443101** vs disk `c40efb7` vs dead r2 **5445233**. Wrote `outputs/docs/opt3_this_run/OMAR6_DEFAULT_RECIPE.md`. |
| **Result** | Lockable now: n&lt;5 skip, λ_slide warmup, GN, freeze+LoRA (disk wiring), proj outside no_grad, absolute-area soft ISUP, grouped split, α=0.1+benign, min_area=0, no cap, every-epoch save. **Not lockable:** live=64/chunk=8 (OOM). **Trap:** slurm default tag is the live run + auto-resume. |
| **Decision** | User sets the default. Do not resubmit r2 until FPN memory is bounded. Do not scancel live. |

## Omar-6 freeze+LoRA is one script (2026-08-16)

| | |
|--|--|
| **Why** | Rule 4 sounded like we might have launched the old freeze-5 / unfreeze-at-ep6 trainer. |
| **What** | Opt3 has a single entry: `scripts/slurm_train_opt3_slidebag.sh` → `src/train_uni2_opt3_slidebag.py` (defaults freeze=100, lora=True). `src/train_uni2_upernet.py` freeze=5 is a different non-Opt3 trainer and was not used. |
| **Result** | Live **5443101** and r2 **5445233** both passed `--freeze-backbone-epochs 100 --lora`. UNI2 base frozen; LoRA QKV + decoder should train. Failure mode was LoRA not stepped (optimizer/`no_grad`), not the wrong script. **5445233** started 12:29 `cp097`, then CUDA OOM 12:57 at UPerNet FPN (~slide 56). |
| **Decision** | Do not scancel live. Do not treat r2 as “still pending.” Next r2 must use `c40efb7` and a tighter live-chunk/FPN bound. |

## Omar-6 LoRA / proj / soft-ISUP wiring (2026-08-16)

| | |
|--|--|
| **Why** | Agreed recipe was LoRA + proj outside `no_grad` + live=64/ckpt + absolute-area soft ISUP. Flags were on; LoRA was not in the optimizer and sat under `no_grad`; proj was inside that block; soft ISUP renormalized by cancer-only total. n&lt;5 hard skip was already correct. |
| **What** | Split backbone maps vs 1×1 proj. Skip backbone `no_grad` when LoRA is trainable. Put LoRA A/B in AdamW at the main LR while UNI2 stays frozen. Soft ISUP uses absolute p3/p4/p5; epoch log `soft_hard_isup_agree`. |
| **Result** | `scripts/test_omar6_wiring.py` OMAR6_WIRING_OK (1% vs 90% same ratio no longer share ISUP 1–5 logits). Live **5443101** unchanged. PENDING **5445233** will load this from disk at start. |
| **Decision** | Do not scancel live. Do not resubmit r2 unless it starts on old code (it should not — Python is read at runtime). |

## Live 5443101 launch-config diagnostic (2026-08-16)

| | |
|--|--|
| **Why** | Need the config the live process loaded at 13:37 PDT Aug 15, not current disk trainer. |
| **What** | Read-only parse of `logs/train_opt3_slidebag_5443101.out` + `training_log.csv` + val subsample. Wrote `outputs/docs/opt3_this_run/scorecard_lr_warmup.csv` (LR + λ_slide state beside Dice/L_slide for every epoch). |
| **Result** | LR = CosineAnnealingLR T_max=100, eta_min=1e-6, **no LR warmup**; ep19 = 9.14e-5 (91% of 1e-4). `--lambda-slide-warmup` is λ_slide only (0 ep1–5, full 0.3 from ep10). Pixel micro=4; ISUP live still **4** in-memory despite `--live-patches 64`. Val cancer Dice uses a **fixed** 20k-patch / 472-slide subset (seed 42 of 55,516). Ep7 PANDA cancer Dice 0.608 vs PANDA+ 0.587; PANDA+ ISUP 30/48 (62.5%); in-domain PANDA ISUP never scored. |
| **Decision** | ep18→ep19 Dice jump is a model swing, not val-set noise. Do not restart 5443101. |

## Omar-6 r2 live=64+ckpt resubmit (2026-08-16)

| | |
|--|--|
| **Why** | **5444968** OOMd on a single 64-patch UPerNet FPN cat. Aug 1 Opt3 used live=64 **with** `--grad-checkpoint`. |
| **What** | Backbone `set_grad_checkpointing(True)`. Live ISUP still n=64; forward in chunks of 8 so FPN never sees 64 at once; cat keeps grads on all 64. New tag `opt3_omar6_r2_live64ckpt`. |
| **Result** | Job **5445233** PENDING (Priority). Live **5443101** not cancelled. Commit `a7f2d23` on origin. |
| **Decision** | This is the r2 recipe. Do not run live=64 without ckpt/chunking. |

## Worktree wipe + origin push (2026-08-16)

| | |
|--|--|
| **Why** | ~120 tracked Opt3 sources vanished from disk at 12:04 PDT. Git still had them at `5030ee7`, but those 10 commits were not on origin. |
| **What** | Restored deleted tracked files from HEAD. Pushing `main` to origin. Checkpoints stay gitignored (`outputs/checkpoints/`, ~4.7G each). |
| **Result** | Trainer/scripts/docs back on disk. Named live ckpts ep5/10/15/19–26 still present. Live **5443101** never stopped. |
| **Decision** | Commit+push sources without being asked. Never git-add `*.pth`. Weights live on the HPC filesystem; git holds code and path/metric logs. |

## Omar-6 r2 FAILED CUDA OOM (2026-08-16)

| | |
|--|--|
| **Why** | Fresh tag to hunt a keepable early peak with every-epoch save. |
| **What** | **5444968** started 11:32 PDT on `cp097` (2×H200, live=64, same Omar-6 recipe, current code). |
| **Result** | FAILED 85s, exit 1:0. `OutOfMemoryError` at first `model(imgs_g)` FPN concat; 129G already allocated, needed +43G. Header-only `training_log.csv`. Live job uses old in-memory trainer and is still R. |
| **Decision** | Do not resubmit r2 until the live-bag / full-bag feat-chunk memory is reduced. Do not scancel **5443101**. |

## Omar-6 r2 wall cut to 3 days (2026-08-15)

| | |
|--|--|
| **Why** | 30-day r2 **5444968** was `ReqNodeNotAvail` on every H200 node; a 3-day early-peak hunt is the point of this tag. |
| **What** | `scontrol update JobId=5444968 TimeLimit=3-00:00:00`. Live **5443101** not changed. |
| **Result** | Reason became `None` (schedulable). Priority 17097→16964. Estimated start still Tue Aug 18 17:37. |
| **Decision** | Keep live job. Do not scancel to force a swap. Revisit if r2 is still PD after the Mon `cp097` hey3 free. |

## Detect-only watcher + teacher selector (2026-08-15)

| | |
|--|--|
| **Why** | Need a standing detect/select loop that does not cache baseline epochs or require terminal babysitting. |
| **What** | Replaced old watcher **5444967** with config-driven **5444985**, `AUTO_SUBMIT=0`, file log `outputs/pseudo_label/watcher_detect.log`. Selector `scripts/select_teacher_epoch.py`: val cancer ≥0.579, L_slide ≤ value 3 epochs prior, G5 precision within 0.03 of ep7 0.569370, and a surviving `epoch_XXX_*.pth`. Watcher re-runs the selector on every new DETECT. Ep15 pack stays on **5444966**; **5444986** (`afterok`) will move it to `validation_only/teacher_ep015/` and run referee with `--allow-validation-only`. Referee now refuses `VALIDATION_ONLY` packs by default and surfaces G5-swap vs original-mask G5 share (no block). |
| **Result** | Baseline frozen **ep5/10/15/19** (not enqueued). Selector: **NO_CANDIDATE**. Latest ep19 val cancer 0.545 (gap 0.034); L_slide 1.351 falling ok; G5 precision missing. Ep7 HISTORICAL_ONLY (weights gone). Ep15 keepable but G5 precision 0.496 is outside 0.03 of 0.569. Tests ALL_PASS. Commit `4519890`. |
| **Decision** | Do not cache a production teacher until the selector prints `CANDIDATE`. Give the live run through **ep22** before changing λ_slide. Eyeball G5-bias numbers on the ep15 validation correction before picking a gate. |

## Watcher + corrected-label wiring (2026-08-15)

| | |
|--|--|
| **Why** | Between-round loop was tools-only: watcher hardcoded one tag and train could not read referee h5. |
| **What** | Multi-target JSON watcher (new-epochs-only, single L40S queue, AUTO_SUBMIT default off). `RefereeCorrectedPatchDataset` + `apply_pixel_ignore`. Stub tests pass. Train Slurm / live watcher **not** switched yet. |
| **Result** | `scripts/test_corrected_label_source.py` ALL_PASS. |
| **Decision** | Replaced **5444967** with **5444985**. Keep AUTO_SUBMIT off until a selector candidate exists. |

## Omar-6 r2 fresh train queued (2026-08-15)

| | |
|--|--|
| **Why** | Live run lost named ep6/7 and is dropping; want a keepable early peak with every-epoch save. |
| **What** | New tag `opt3_omar6_r2_everyep`, cold start, same Omar-6 recipe. Job **5444968** 2×H200 `gpu`+`normal` 30d. Cancelled pending same-tag 4× **5443098** only. Live **5443101** untouched. |
| **Result** | **5444968** PENDING (Priority). Separate ckpt dir. |
| **Decision** | Two trains OK. Never write r2 into the live tag dir. Pick teacher by PANDA+ once r2 has named epochs. |

## Between-round teacher pack + three-way referee (2026-08-15)

| | |
|--|--|
| **Why** | Correction needs preds+confidence, not just weights. Ep7 had neither maps nor a surviving ckpt. |
| **What** | Per epoch: immutable `epoch_*.pth` + `teacher_<tag>_epXXX/` (`preds` uint8, `maxprob` float16, `clinical_isup.csv`, `pack_config.json` with λ_slide). Referee: agree→keep; disagree low-conf→ignore; disagree high-conf + illegal G3–5→nearest allowed. ISUP-0 skip. G5-swap share gate vs teacher G5 pred prior. Corrected h5 dated, never overwritten. Round N+1 is a scratch train on that target; accept on PANDA+. |
| **Result** | Code + Slurm landed. First cache = Omar-6 **ep15** on L40S (train keeps running). Watcher can submit a pack when sidecar writes a new epoch. |
| **Decision** | Do not wait for a scratch retrain to start the pack. Do not cache from dropping `latest.pth`. |

## Omar-6 pixel referee (proposed 2026-08-15)

| | |
|--|--|
| **Why** | Between-round pseudo labels should only rewrite pixels the teacher is unsure about and that ISUP forbids. |
| **What** | Teacher softmax+argmax vs expert mask. Flag if pred≠mask AND maxprob &lt; τ AND pred ∈ {3,4,5} ∉ clinical {primary, secondary}. Target = nearest allowed cancer grade. High-conf and legal-grade disagreements stay. ISUP-0 skip. |
| **Result** | Cannot run on ep7: no `epoch_007` / overwritten `best.pth`. Named files: ep5 / ep10 / ep15 only. Part2 B (older run): pred≠mask is **80% high-conf**, so this gate is conservative. |
| **Decision** | Lock this rule. Need a named teacher (ep15 stand-in or a later saved epoch that beats PANDA+) + a τ (default candidate 0.7 from Part2). Do not use dropping ep16–18. |

## Active defaults (current)

| Item | Value |
|------|--------|
| Architecture | UNI2-h + UPerNet |
| Input | raw 512² (ImageNet norm) |
| Loss | 0.5 CE + 0.5 soft Dice; adj soft **α=0.1** on **benign↔G3↔G4↔G5** (Omar 2026-08-11); optional legacy g45 / cancer-only via flags |
| Classes | 0 bg, 1 stroma, 2 benign, 3 G3, 4 G4, 5 G5 |
| **Live split** | Grouped fusion (2026-08-11): **4683** slides; train **3739** / val **472** / test **472**; groups = ledger twins ∪ UNI2 mutual-NN ∪ (rank2–5 + IoU≥0.29); `max-eval-group=2` (larger → train); **0** confirmed twin cross-split leaks |
| Eval scoring | Prefer **per-group** average on val/test (twins share one vote) |
| **Teacher / external report** | `…/h200x4/epoch_042_cancer_0.7420.pth` (PANDA+ cancer **0.554**) |
| PANDA+ protocol | `gt≥2` only; benign/G3/G4/G5; `--panda-plus-eval` |
| ISUP diagnostic `min_area_pct` | **0.0** (Omar 2026-08-06: remove 5% gate; any positive grade counts) |
| Opt3 tiny-bag gate | **hard skip L_slide/L_grade if n&lt;5** (Omar; was soft n/64 / planned 32) |
| Phase 3 ISUP-0 | **skip** |
| Handoff README | `/common/omarmlab/members/anh/panda_project/README.md` |
| Checkpoint prune | **off** (`--keep-checkpoints 0`); **every epoch** writes immutable `epoch_XXX_cancer_Y.pth` (never `--save-every 5`) |
| **Opt3 recipe** | **Omar-6 locked**: tag `opt3_omar6_grouped_soft01`; α=0.1 benign↔G3–G5; min_area=0; n≥5 skip; LoRA+GN; live=64; λ_slide warmup |

---

## Omar-6 — never wash out epoch ckpts (2026-08-15)

| | |
|--|--|
| **Why** | Resume reset in-memory best to -1; ep16 0.521 overwrote ep7 `best.pth`. Named snapshots were only every 5 epochs. |
| **What** | Every epoch writes immutable `epoch_XXX_cancer_Y.pth`. Resume restores best from `training_log.csv`. `latest.pth` atomic. Prune is a no-op. Live-run sidecar **5444924** (`scripts/slurm_preserve_opt3_ckpts.sh`) copies finished epochs off `latest.pth`. Rule: `.cursor/rules/opt3-checkpoints.mdc`. |
| **Result** | Live **5443101** still uses in-memory old saver; sidecar covers ep18+. Ep7/16/17 unique files cannot be recovered. |
| **Decision** | Keep this policy. Do not cancel 5443101 to load the new saver. |

## Omar-6 recipe + every-epoch ckpt locked (2026-08-15)

| | |
|--|--|
| **Why** | Disk wipes dropped uncommitted eval/train; every-5 saver lost ep6/ep7. |
| **What** | Locked Omar-6: α=0.1 benign↔G3–G5, min_area=0, n≥5, LoRA+GN, live=64, λ_slide warmup, save every epoch. Commit-on-run rule. |
| **Result** | Wiped `src/train/{losses,grade_head,slide_bag_dataset,...}` restored from HEAD. Omar-6 trainer + `--save-every 1` + commit-on-run committed. Live **5443101** still old in-memory saver; sidecar copies finished epochs. |
| **Decision** | This is the only Opt3 recipe. Never `--save-every 5`. Commit immediately before/after every submit. |

## Omar-6 Opt3 — ep15 PANDA+ (2026-08-15)

| | |
|--|--|
| **Why** | Ep7 weights in `best.pth` (val cancer 0.608; PANDA+ cancer 0.587; gland ISUP 77.1/62.5) were overwritten after resume reset the in-memory best. Best remaining snapshot is ep15 (val 0.579). |
| **What** | Same PANDA+ protocol as ep7: `gt≥2` Dice (**5444920**) + gland ISUP thr=0 pred-on-labeled (**5444921**), 1×L40S. Ckpt `epoch_015_cancer_0.5791.pth`. |
| **Result** | First submit 5444918/19 failed on missing src after wipe; resubmitted **5444920/21** 19:14 PDT. Live train **5443101** untouched. |
| **Decision** | Treat ep15 as the reportable Omar-6 snapshot until a later epoch beats 0.608 *and* is written to `epoch_*.pth`. |


## Checkpoint leaderboard

| ID | Stem | PANDA val cancer | PANDA+ cancer | Role |
|----|------|-----------------:|--------------:|------|
| **A** | `h200x4/epoch_042_cancer_0.7420` | **0.742** | **0.554** | Best external teacher |
| B | `10k_g45soft_fp32/epoch_072_cancer_0.7160` | 0.716 | 0.552 | Near-tie PANDA+ |
| C | `40k_bf16_from742/epoch_029_cancer_0.7521` | 0.752 | 0.537 | Val overfit |
| **R4** | `40k_g45soft_bf16/epoch_061_cancer_0.7394` | **0.739** | **0.528** | Fair 40k+g45; external below A |
| R4-ep35 | `40k_g45soft_bf16/epoch_035_cancer_0.7222` | 0.722 | **0.539** | Best R4 PANDA+ |
| R5 | `h200x4_10k_adj015` | — | — | Failed job `5260610`; resubmit after code restore |
| Opt3-ep12 | `opt3_slidebag/epoch_012…0.6190` (**pruned**) | 0.619 | **0.551** | Best Opt3 external so far; ISUP-in-domain 52.6% |
| Opt3-ep21 | `opt3_slidebag/epoch_021…0.6356` | **0.636** | 0.546 | Val/ISUP-in-domain better; **PANDA+ worse** (Model-C pattern) |

---

## Ablation honesty

A/B/C were sequential engineering runs (confounded). Cleaner grid:

| | adj 0.15 only | adj 0.15 + g45 0.22 |
|--|--|--|
| **40k** | A-like (messy history) | **R4** |
| **10k** | **R5** (pending resubmit) | **B** |

---

## Opt3 — grouped split + soft α=0.1+benign (2026-08-11; queue fix 2026-08-12)

| | |
|--|--|
| **Why** | Retrain under clean grouped split; Omar soft labels (benign+G3–G5, α=0.1); keep separate pix / L_slide / L_grade logs for ablation |
| **What** | `scripts/slurm_train_opt3_slidebag.sh` tag `opt3_grouped_soft01_benign`; `--min-slide-patches 5`; `--min-area-pct 0`; `--include-benign-soft`; λ_slide=λ_grade=0.3 |
| **Result** | First queue on **preemptable** (5412995→5413005/5416539): preempted, no ckpt. 2026-08-12 `gpu`+`normal` **5428051** 4×H200 `cp098`: ran **2h30m**, then **FAILED** — NCCL ALLREDUCE timeout 600s (rank1 desynced; ranks 0/2/3 waited). No ep1 / no `latest.pth`. DDP parity restored; resubmitted **5430882** 4×H200 `gpu` (ETA ~Thu 01:26 PDT). |
| **Decision** | Stay on `gpu`+normal. Omar soft chain already correct (G3 0.05/0.90/0.05). Prefer PANDA+ over val; score val/test per group. |

---

## Split — grouped fusion applied (2026-08-11)


| | |
|--|--|
| **Why** | Drop-era live set (3,831) still leaked risk; user signed off: keep all related slides together, large groups → train |
| **What** | `src/make_grouped_splits.py --use-fusion --max-eval-group 2 --apply`. Groups = ledger twins ∪ UNI2 mutual-NN ∪ (rank 2–5 + silhouette IoU ≥ 0.29). Patch CSVs rebuilt from `panda_*_pre_dedupe.csv`. |
| **Result** | Live train **3739** / val **472** / test **472** (4683 total). Val/test max group size **2**; train max **113**. Confirmed twin cross-split leaks **0**/850. Grade shares within ~0.4% of 80/10/10. |
| **Decision** | Live default is grouped fusion. Drop-era backups tagged `pre_grouped_fusion_iou0.29_rank2to5_maxeval2_2026-08-11`. Re-train/eval on this split; score val/test **per group**. |

---

## R4 — 40k + g45 soft (done)

| | |
|--|--|
| **Why** | Isolate g45 soft vs teacher A without 10k confound |
| **What** | 4×H200; 40k/ep; adj 0.15 + g45 0.22; BF16; job **5247423** |
| **Result** | Early stop ep81 (patience 20); best val **0.7394 @ ep61** |
| **PANDA+** | ep35 **0.539**; ep61 **0.528** |
| **Decision** | Do not promote over A (0.554) |

---

## R5 — 10k + adj 0.15 only (failed once)

| | |
|--|--|
| **Why** | Complete 10k × adj-only cell of the ablation grid |
| **What** | Job **5260610**; script `scripts/slurm_train_uni2_10k_adj015_h200x4.sh` |
| **Result** | Started on cp098 Jul 23 → **FAILED** (~9s) on corrupt/syntax-broken `train_uni2_upernet.py` then on disk |
| **Decision** | Code restored from git 2026-07-26; resubmit when ready |

---

## Code wipe / restore (2026-07-26)

| | |
|--|--|
| **Why** | Working tree deleted critical UNI2 train/eval sources (~5k LOC) while still in git |
| **What** | `git checkout HEAD -- src/ …`; restore Phase 3 script; add README |
| **Result** | Runnable sources back on disk |
| **Decision** | Commit immediately; prefer push so wipe cannot recur |

---

## Phase 3 / ISUP-in-loss (open with Omar)

1. Offline Rule B/C soft `.npy` from 5% diagnostic (`scripts/phase3_apply_corrections.py`)
2. Wire corrected soft targets into training dataset/loss
3. Optional: 10-ep ISUP diagnostic + alert loop (no silent mutations)
4. Re-check per-ISUP precision/recall after retrain (not match rate alone)

---

## Opt3 slide-bag (in progress) — Model-C pattern + PANDA+ ISUP

| | |
|--|--|
| **Why** | Dual ISUP losses; check whether clinical-match gains track external seg |
| **What** | Tag `pseudo_r1_opt3_slidebag`; soft gate `min(1,n/64)`; live=64; GN+LoRA |
| **Result** | ep12: val 0.619 / PANDA+ **0.551** / ISUP(train) 52.6%. ep21: val 0.636 / PANDA+ **0.546** / ISUP(train) 57.3%. **Same divergence as Model C: internal↑, PANDA+↓.** |
| **Decision** | Prefer **ep12** for external claims (ckpt currently pruned — keep Dice number). Next tag: **hard skip n&lt;32** for L_slide/L_grade (Policy A). First PANDA+ ISUP jobs **5367373** (Teacher A) / **5367374** (ep21) vs `train.csv` clinical on 48 matched slides. |

### Augmentation (2026-08-09)

| | |
|--|--|
| **Why** | Match Teacher A train aug; Opt3 bags need slide-consistent HED/flip/rot |
| **What** | Shared `augmentations.py`; Opt3 `--augment` default ON; UPerNet patch-level; preview picks patches by **mask non-bg + RGB variance** (not pen `tissue_pct`) |
| **Result** | Early previews were glass/ink (pen score). Mask-verified: `outputs/augmentation_examples/slide_and_patch_preview/two_slides_REAL_tissue_before_after.png` |
| **Decision** | Keep current HED±0.05 / flip / rot90; use mask-gated previews only |

---


## Part1 — min_area_pct calibration (mask vs clinical, PANDA train)

| | |
|--|--|
| **Why** | Threshold used by derive_grade / Rules / L_slide never validated vs clinical |
| **What** | Offline sweep on cached raw-mask pixel counts (3746 train slides); NOT model preds |
| **Result** | match@thr: 0.01→87.8%, 0.02→85.7%, 0.03→84.0%, **0.05→81.5%**, 0.07→79.6%, 0.10→76.5%, 0.15→72.8%. Best=0.01. ISUP0/1 flat ~100%; ISUP2/3/5 drop as thr rises. Max adjacent Δ≈3.7pp. Extended: still monotonic to 0.001→90.6%. Flips 0.05→0.01: 222 wrong→right, 0 right→wrong. |
| **Decision** | (superseded 2026-08-06) Omar removes area gate → **thr=0**. Prior caution against locking 0.01 still noted historically. |

## Part2 — ep21 confidence + LSE precheck (2026-08-05)

| | |
|--|--|
| **Why** | Gate confidence-gating / LSE before wiring into train; ep12 differing-pixel analysis blocked (ckpt pruned) |
| **What** | **5368457** ep21-only A/B conf on clinical-mismatch + pred≠mask; **5368439** ep21 conf + LSE r∈{2,4,8,16,32} on 120 divergent slides. Both `--mem=64G`. |
| **Result** | 64G OOM → fixed. **5368614**/ **5368615** COMPLETED @128G+stream. Conf: cancer low-conf **~50%**. A (ISUP-mismatch G3–5): low-conf **51%** / high **49%**. B (pred≠mask): low-conf **20%** / high **80%**. LSE: plain G5 **22.6%** → r=8 **18.9%** (Δ≈−3.7pp); plateaus after r≈8. |
| **Decision** | Mixed gate: A borderline; B confidently wrong vs expert. Conf-gating not auto-wired. |

## Omar protocol update (2026-08-06) — thr + tiny-bag gate

| | |
|--|--|
| **Why** | Omar: remove 5% area rule; only skip dual-ISUP on very small bags |
| **What** | `derive_grade` default `min_area_pct=0.0`. Opt3 `--min-slide-patches 5` hard-skips `L_slide`/`L_grade` when n&lt;5 (pixel loss still runs). Soft `L_slide` never used the 5% gate for grads. |
| **Result** | Code in `isup_diagnostic.py`, `grade_head.py`, `train_uni2_opt3_slidebag.py`. |
| **Decision** | Next runs / diagnostics use thr=0 and n&lt;5 skip. Re-score ISUP tables at thr=0 before citing new match rates. Prefer PANDA+ for ckpt pick. |

## v33 patch-filter audit (2026-08-06) — tissue gate is stain-biased

| | |
|--|--|
| **Why** | Slide `39f36065811d` (ISUP 5) reaches training with only **3** patches; need the cause before blaming bag size / L_slide |
| **What** | Recovered the v33 rule from 99,764 logged decisions (decision tree, 99.5% agreement) — generator `src/patch_filtering_panda.py` is **missing from repo and git history** (Jul-30 wipe). Order: pen/dark >2% → drop; `tissue_pct` &lt;20 → `low_tissue`; ≥20 &amp; cancer ≥1% → `rescued_cancer`; ≥20 &amp; G4/G5 near cutoff → `rescued_g45_near_cutoff`; ≥40, or ≥20 with mask tissue ≥40 → plain keep. `tissue_pct` fitted to `100*(1-mean(all(RGB>210) \| blank))`, no blur (mean abs err **0.32pp**). Corpus scan → `outputs/docs/lowtissue_drop_scan_v33.csv`. |
| **Result** | On that slide the gate reproduces all 128 decisions exactly (max dropped tissue 19.69% vs min kept 20.83%); **cancer plays no role** — 73 dropped tiles contain cancer, max **35.7%** vs best kept **27.6%**. Root cause is stain intensity, not tissue amount: tile mean RGB **223–230**, so pale eosinophilic stroma clears the 210 "white" cutoff and only dark nuclei count. Corpus (4731 slides / 776,709 tiles / **71.6%** kept): ≥50% `low_tissue` on **24** slides, ≥80% on **1**; **3446 slides (72.8%)** lose ≥1 tile with ≥1% cancer, **32,465** tiles total; dropped tile beats every kept tile on cancer for **3** slides. Both worst cases (`39f36065811d`, `6875cac943f8`) are ISUP 5. |
| **Decision** | Cancer rescue **is live** (v33 is the only tag; `DEFAULT_RULES_TAG="v33"`, splits built from it) — without it this slide would contribute 0 patches. Do **not** treat sparse-bag ISUP mismatch as purely a model/loss problem. Filter cannot be re-run until the generator is rewritten; if rewritten, replace the fixed RGB-210 cutoff with a stain-robust measure (Otsu on optical density) and re-check the 24 worst slides. |

## Open next

1. Re-score train / PANDA+ ISUP at `min_area_pct=0`  
2. Next Opt3 tag with n&lt;5 skip + thr=0  
3. Keep reporting val + PANDA+ + ISUP (not val-best alone)  
4. Commit prune keep-all + Omar thr/gate change  
5. Decide whether to rewrite `patch_filtering_panda.py` with a stain-robust tissue measure  
6. **Slide duplicate scan job `5382339`** — review pairs/clusters; if cross-split hits, dedupe before next train  


## Rescan-alive safe page1 (2026-08-09)

| | |
|--|--|
| **Why** | Second-pass survivors still show high-IoU safe pairs |
| **What** | User: P1+P3 twins; P2,P4–P10 not twins keep both |
| **Result** | Dropped `bfc5…`,`773d…`. Alive **3857** (3091/383/383). |
| **Decision** | Apply; log `slide_duplicates_rescan_alive/user_rescan_safe_page1_*` |


## Twin ledger — canonical dedupe truth (2026-08-09)

| | |
|--|--|
| **Why** | Confirmed twins kept reappearing: the Friday C35-55 bulk restore resurrected round-1 drops, and the reconcile classified them "SOFT / do-not-drop", so leak counts read 0 while the slides were alive |
| **What** | Proposal A applied (drop 15 / keep 7, user not-twin-of-KEEP marks propagated across twin pairs). Froze `CANONICAL_twin_drops.csv` + `CANONICAL_not_twins.csv` with precedence tiers: auto(1) < pair review(2) < multi review(3) < rescan era(4) |
| **Result** | Slides **3838** (3072/383/383). Ledger: 845 drops / 390 not-twins / 100 adjudicated not-twin **pairs**, verify **clean**. 845 matches the 4683→3838 delta exactly |
| **Decision** | `src/twin_ledger.py` is the source of truth. Run `--rebuild` after any review; `rescan_twins_alive.py` aborts if the ledger and splits disagree |

## Clean scan #3 — pair-level suppression (2026-08-09, job 5393362)

| | |
|--|--|
| **Why** | Scan #2 re-showed pairs the user had already judged not-twins, so the galleries could not be trusted as a to-do list |
| **What** | Added `CANONICAL_not_twin_pairs.csv` (the adjudicated **edge**, not the slide) and cut those edges *before* clustering, so a rejected edge can no longer glue a cluster together. Suppression is per-edge on purpose: a slide that is not the twin of A can still be the twin of B — that is how 68a↔8b126 was caught, and slide-level exclusion would have hidden it |
| **Result** | 96 judged edges cut. Safe **2** (both NEW), multi **35** clusters / 209 slides, lower **1833** (NEW 1789 / MIXED 43 / KEPT_NOT_TWIN 1). Out: `outputs/docs/slide_duplicates_scan3_clean/` |
| **Decision** | `slide_duplicates_scan3_clean` is the review folder going forward; `slide_duplicates_rescan_alive` is superseded. Log every not-twin call as a pair so it never comes back |

## Multi-cluster inner twins — the real dedupe gap (2026-08-09)

| | |
|--|--|
| **Why** | User read old gallery C1/C2/C3 and named 9 twin pairs still alive. Detection was never the problem: all 9 sit on IoU 0.715–0.859 edges the scan found |
| **What** | The C1–35 multi review adjudicated **whole clusters** (207 `keep_safe` vs 3 `drop_user_twin`), so a cluster judged "safe to keep" kept every twin pair inside it. Old C1: 26 members, 0 dropped, ever |
| **Result** | 7 drops applied (2 pairs were already resolved). Slides **3831** (3065/383/383); ledger 852 drops / 385 not-twins / 102 pairs, clean. 5 of the 7 had been marked `keep_safe` — tier 4 correctly overrode tier 3 |
| **Decision** | Cluster-level "keep" is not a dedupe decision. Every multi-cluster needs a pairwise pass; 32 of the 35 scan3 clusters (~183 slides) are still unreviewed at pair level |

## Grouped split replaces dropping (2026-08-10, job 5394252)

| | |
|--|--|
| **Why** | Dropping duplicates cost 852 slides and still resurrected pairs weekly. Grouping keeps every slide and just confines duplicates to one split, so a false merge is free and only a missed twin is expensive |
| **What** | Full 4683 UNI2 embed (67 min). Edges = 841 ledger twin pairs ∪ UNI2 rank-1 neighbours, minus 112 adjudicated not-twin pairs; connected components → groups; groups assigned whole to train/val/test, greedy large-first against per-grade quotas |
| **Result (signal)** | Absolute cosine useless at scale: median top-1 **0.977** vs twin median 0.976 in the 315-slide smoke pool; min over all 4683 is 0.833. Rank is clean: twins median rank **1** (80.1% rank-1, 89.8% ≤5) vs not-twins median rank **1282** (1.8% rank-1). Mutual-NN: 1605 pairs, 574 confirmed twins, **1** confirmed not-twin |
| **Result (split)** | **1474 groups**, largest 45, 0 confirmed twins split. train 3738 / val 472 / test 473, every ISUP grade within 0.3% of 80/10/10, 0 groups straddling splits. Rank-2 → largest group 4467; mutual-top3 → 1744; both collapse, rank-1 is the only usable setting |
| **Result (eval-set quality)** | First assignment was backwards: greedy filled val/test first while they sat furthest below quota, so the *largest* clusters landed there — test's biggest group was 38 slides, 8% of the set from one specimen. Pinning groups >2 to train gives train 3737 / val 472 (236 groups) / test 474 (237 groups), largest eval group 2, grades within 0.3%, 0 leaks |
| **Decision** | Adopt rank-1 grouping with `--max-eval-group 2`; restore all 4683 slides. Proposal lives in `outputs/docs/slide_groups/grouped_split_rank1.csv` and is **not** applied to `outputs/splits/` pending user sign-off. Residual 1: the ~10% of twin relationships at rank 2–5 are not caught and cannot be without chain collapse. Residual 2: test still holds 107 confirmed twin pairs internally (≤367 distinct specimens in 474 slides) — **report val/test metrics per group, not per slide**, so each specimen gets one vote |

## Dedupe signal search — shape → cheap descriptors → UNI2 (2026-08-09)

| | |
|--|--|
| **Why** | User found true twins at silhouette IoU 0.30–0.32, including a 3-cut serial block. Shape can't be the signal, and reviewing every flagged pair by hand is thousands of comparisons |
| **What** | Three signals benchmarked on 841 confirmed twins / 106 confirmed not-twins: grade-agnostic full 4683² shape IoU (job 5393604), phash + tissue colour-histogram (5393691), UNI2-h mean-pooled patch tokens (5393822, 315 slides) |
| **Result** | AUC: UNI2 **0.973**, colour-hist 0.924, shape 0.808, phash 0.766. MAX-fusion 0.871 (worse than hist alone). AUC is the wrong metric — operationally colour-hist at 80% recall puts **4,664/4,683 slides in one blob** (19 isolated); 11M pairs vs ~1k twins needs FPR ≲1e-5. UNI2 gets **39/44** twin pairs as mutual nearest neighbours and 3 of 4 serial cuts at rank 1 |
| **Result (limits)** | Absolute cosine does not separate: twin min 0.828 < not-twin max 0.942. Margin (top1−top2) ranks better but also fails — `a0f29ff1`↔`a576f47b`, both ISUP 0 benign, scored twin-like and the user overruled it |
| **Decision** | Stop trying to threshold anything into drops. Restore all 852 dropped slides to train and select **val/test from the most isolated slides per ISUP grade** (job 5394252, `src/embed_all_uni2.py`). Asymmetry does the work: a false group costs nothing (both slides train), only a missed twin split across train/val is expensive. Judge the run on isolated-slide count per grade, not AUC |

## Slide near-duplicate audit (2026-08-07)

| | |
|--|--|
| **Why** | User spotted same cores under different `image_id` (e.g. `48440a60`/`4889d110`) — leakage / overcount risk |
| **What** | Shape+metadata scan on all `radboud_clean` slides (`src/scan_slide_duplicates.py`). Silhouette IoU (flip/rot) within same gleason; cluster + train/val/test mapping. Job **5382352** (5382339 failed SyntaxError). Safe auto-dedupe: size-2 pairs IoU≥0.70 + same ISUP/gleason. Lower-IoU (0.30–0.70) + multi clusters held for visual review. |
| **Result** | Scan OK but silhouette alone over-clusters thin cores. **Safe drop 545** twins → 4683→**4135** slides (backups `*_pre_dedupe.csv`). User reviewing `galleries/lower_iou/` + `multi_clusters/`. So far **14** lower-IoU pairs marked not-same (`user_marked_not_same_lower_iou.csv`). |
| **Decision** | **Safe pairs locked by user (2026-08-07):** true twins → drop one (keep more patches); already applied, verified absent from splits. User “not same” lower-IoU: **keep both**, force both into **train** to block cross-split leakage. User not-same lower-IoU now **86** pairs; keep both + force train. Twin keep/drop policy updated: **prefer cleaner** (v33 pen/dark) over raw patch count when clearly dirtier; P238 drop `62202…` keep `ddbeff…`; **20** safe-pair flips. Splits 3346/384/404. Lower-IoU not-same **87** pairs (keep+force train). Multi-clusters: greedy drop **141** direct IoU≥0.70 redundancies (prefer cleaner); residual multi≥2 forced train. Splits 3252/359/381. |  



### Suspects forced train (2026-08-07 16:00)
| | |
|--|--|
| **Why** | Prevent leakage if any near-twin still kept across splits |
| **What** | Force all still-alive IDs from safe pairs + lower-IoU + multi clusters into **train** |
| **Result** | 1302 suspects → train; slides **3413/254/251** (87.1/6.5/6.4%); patches 407k/31k/29k |
| **Decision** | Accept train-heavy split for leakage safety; do not put suspects in val/test |


### Not-twins gallery corrections (2026-08-09 13:41)
| | |
|--|--|
| **Why** | User: P44 is twin; page2 `3858`/`b61a` twins; suspect `f90`/`aaaf` |
| **What** | Drop P44 dirty twin (`69a682`). Confirmed `3858`–`b61a` IoU **0.867** (gallery showed weaker `3858`–`f90` 0.662); `b61a` already removed in multi. Rendered side-by-sides under `galleries/cross_pair_checks/`. `f90`–`aaaf` silhouette IoU **0.160** (no pair edge); `aaaf` already multi-dropped. |
| **Result** | Splits **3142/254/251** (3647). Not-same list **86** (−P44). |
| **Decision** | Cross-pair high-IoU can hide behind wrong mutual-NN gallery partners; keep visual audit for residual lookalikes. Await user call on `f90`/`aaaf` (visual similar, shape IoU low). |


### Multi C23 restore a8a951/e8d79 (2026-08-09 13:46)
| | |
|--|--|
| **Why** | User: twins page87 P1033/P1034 not real twins; a8a951 & e8d79 safe |
| **What** | Gallery artifact: same KEEP shown once per DROP in multi-cluster. Restored both IDs to train from pre-drop backups. |
| **Result** | +2 slides → **3144/254/251** (3649). KEEP `2102cdae…` unchanged; `6549ae…` still dropped. |
| **Decision** | Trust visual: weak chain members ≠ twins. |


### Restore multi false-twins P1022/P1024–1032 (2026-08-09 13:51)
| | |
|--|--|
| **Why** | User: drop-sides not twins / safe (page86–87); f90 vs aaaf not twins |
| **What** | Restored 10 IDs to train; left P1023 `fb01a0…` dropped; no aaaf restore (multi-drop separate) |
| **Result** | +10 slides → **3154/254/251** (3659); +1465 patches |
| **Decision** | Multi keep-vs-each-drop gallery over-flags lookalikes; trust user safe calls |


### Safe not-twins P476/P480/P511 (2026-08-09 14:10)
| | |
|--|--|
| **Why** | User: these safe-IoU pairs are not twins |
| **What** | Restore drop sides; force both IDs train |
| **Result** | +3 slides → **3157/254/251** (3662) |
| **Decision** | Keep as not-same safe exceptions |


### Multi C1-C35 Friday restore for re-review (2026-08-09 14:24)
| | |
|--|--|
| **Why** | User did not review multi pages 1–35; `_after` gallery is post-drop and confusing |
| **What** | Restore all dead C1–C35 members from Friday `*_pre_multi_cluster_dedupe`; force train; review via `galleries/multi_clusters/` |
| **Result** | +166 slides; C36–C55 left as decided |
| **Decision** | Re-review C1–C35 from Friday gallery before re-applying drops |


### Split rebalance 80/10/10 suspects-in-train (2026-08-09 15:35)
| | |
|--|--|
| **Why** | Train was ~87% after forcing suspects; want 80/10/10 without putting near-dup risk in val/test |
| **What** | Lock 2669 suspects (curated + alive pair edges) in train; fill val/test from clean only (ISUP-stratified) |
| **Result** | **3064/383/383** (80/10/10); patches 364k/43k/45k; suspect leak 0 |
| **Decision** | Keep this split for next train; rescan twins still pending if desired |


### Restore multi safe C35-55 (2026-08-09 15:42)
| | |
|--|--|
| **Why** | User: C35–55 mostly safe (like Friday C1–35); only named drops should stay removed |
| **What** | Restored 28 dead C35–55 members to train; kept explicit drops (C36 850b, C39 non-6f50, C42 971, C49 dbf09, C51 a48b, C54 b8aff) + Friday twins |
| **Result** | 3858 slides (**3092/383/383**); C1–35 still only 3 twin drops |
| **Decision** | Optional re-run 80/10/10 rebalance after this restore |

### Alive twin rescan (job 5392157, 2026-08-09 15:53)
| | |
|--|--|
| **Why** | Catch remaining dups; include prior not-twins |
| **What** | Exclusive safe/multi/lower partition + galleries under slide_duplicates_rescan_alive |
| **Result** | Running/queued on defq |
| **Decision** | Detect-only until review |
