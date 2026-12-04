#!/usr/bin/env python3
"""Relabel predicted stroma inside predicted benign gland clusters as Normal.

Morphological closing over (pred==Normal) with a disk of radius R, then
stroma pixels that fall inside the closed Normal mask become Normal.

Protocol (Mohamed):
  - pick one radius on AGGC Train (max mean Normal Dice / weighted F1)
  - apply once to Test
  - official (no postproc) remains the main paper number

Needs scoring-resolution argmax maps from evaluate_aggc2022
  ({out}/{Subset}_{Split}/argmax_maps/{slide}_pred.npy + _gt.npy).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CLASS_WEIGHTS = {1: 0.125, 2: 0.125, 3: 0.25, 4: 0.25, 5: 0.25}
NAMES = {1: "Stroma", 2: "Normal", 3: "G3", 4: "G4", 5: "G5"}


def weighted_f1_from_cm(cm: np.ndarray) -> dict:
    out = {}
    f1s = {}
    for c in (1, 2, 3, 4, 5):
        tp = cm[c, c]
        recall_den = cm[c, :].sum()
        prec_den = cm[:, c].sum() - cm[0, c]
        if recall_den == 0:
            f1s[c] = float("nan")
            out[f"dice_{NAMES[c]}"] = float("nan")
            continue
        recall = float(tp) / float(recall_den)
        if prec_den == 0:
            precision = 0.0
            f1 = 0.0
        else:
            precision = float(tp) / float(prec_den)
            denom = precision + recall
            f1 = (2 * precision * recall / denom) if denom > 0 else 0.0
        f1s[c] = f1
        out[f"dice_{NAMES[c]}"] = f1
    valid = [CLASS_WEIGHTS[c] * f1s[c] for c in CLASS_WEIGHTS if f1s[c] == f1s[c]]
    wsum = sum(CLASS_WEIGHTS[c] for c in CLASS_WEIGHTS if f1s[c] == f1s[c])
    out["weighted_f1"] = float(sum(valid) / wsum) if wsum else float("nan")
    return out


def close_normal(pred: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return pred.copy()
    try:
        from scipy import ndimage
    except ImportError as e:
        raise SystemExit("scipy required for morphological closing") from e
    normal = pred == 2
    struct = ndimage.generate_binary_structure(2, 1)
    if radius > 1:
        struct = ndimage.iterate_structure(struct, radius)
    closed = ndimage.binary_closing(normal, structure=struct)
    out = pred.copy()
    # stroma (1) inside closed benign clusters -> Normal (2)
    out[(pred == 1) & closed] = 2
    return out


def score_maps(pred_dir: Path, radius: int) -> dict:
    preds = sorted(pred_dir.glob("*_pred.npy"))
    cm = np.zeros((6, 6), dtype=np.int64)
    rows = []
    for pp in preds:
        sid = pp.name[: -len("_pred.npy")]
        gp = pp.with_name(f"{sid}_gt.npy")
        if not gp.exists():
            continue
        pred = np.load(pp)
        gt = np.load(gp)
        pred2 = close_normal(pred, radius)
        slide_cm = np.zeros((6, 6), dtype=np.int64)
        for c_gt in range(6):
            m = gt == c_gt
            if not m.any():
                continue
            counts = np.bincount(pred2[m], minlength=6)
            slide_cm[c_gt] += counts
            cm[c_gt] += counts
        m = weighted_f1_from_cm(slide_cm)
        rows.append({"slide_id": sid, **m})
    pooled = weighted_f1_from_cm(cm)
    return {"radius": radius, "n_slides": len(rows), "pooled": pooled, "slides": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-maps", type=Path, nargs="+", required=True,
                   help="Dirs with *_pred.npy / *_gt.npy (Train groups)")
    p.add_argument("--test-maps", type=Path, nargs="+", required=True)
    p.add_argument("--radii", default="0,1,2,3,5,8,12")
    p.add_argument("--apply-radius", type=int, default=None,
                   help="Skip the Train sweep and score Test at this radius plus radius 0")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    radii = [int(x) for x in args.radii.split(",") if x.strip()]

    train_sweep = []
    best_r, best_score = 0, -1.0
    if args.apply_radius is not None:
        best_r = int(args.apply_radius)
        print(f"APPLY radius={best_r} (Train sweep skipped)", flush=True)
        radii = []
    for r in radii:
        # pool train maps across dirs by scoring each and micro-pooling CMs would
        # need merge; here average pooled weighted_f1 across train dirs.
        scores = []
        by_dir = []
        for d in args.train_maps:
            s = score_maps(d, r)
            scores.append(s["pooled"]["weighted_f1"])
            by_dir.append({
                "dir": str(d),
                "n_slides": s["n_slides"],
                "weighted_f1": s["pooled"]["weighted_f1"],
                "dice_Normal": s["pooled"].get("dice_Normal"),
            })
            print(f"train {d.name} r={r} n={s['n_slides']} wF1={s['pooled']['weighted_f1']:.4f} "
                  f"Normal={s['pooled'].get('dice_Normal')}", flush=True)
        mean_s = float(np.nanmean(scores)) if scores else float("nan")
        train_sweep.append({"radius": r, "mean_train_wf1": mean_s, "by_dir": by_dir})
        if mean_s > best_score:
            best_score, best_r = mean_s, r

    print(f"LOCKED radius={best_r} (train mean wF1={best_score:.4f})", flush=True)
    test_reports = []
    for d in args.test_maps:
        s = score_maps(d, best_r)
        base = score_maps(d, 0)
        test_reports.append({
            "dir": str(d),
            "radius": best_r,
            "pooled_post": s["pooled"],
            "pooled_official_r0": base["pooled"],
        })
        print(
            f"test {d.name} official wF1={base['pooled']['weighted_f1']:.4f} "
            f"post r={best_r} wF1={s['pooled']['weighted_f1']:.4f} "
            f"Normal {base['pooled'].get('dice_Normal')} -> {s['pooled'].get('dice_Normal')}",
            flush=True,
        )

    payload = {
        "protocol": "closing radius locked on Train; official r=0 is main number",
        "train_sweep": train_sweep,
        "locked_radius": best_r,
        "test": test_reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
