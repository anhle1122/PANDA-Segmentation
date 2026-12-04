#!/usr/bin/env python3
"""Bootstrap CIs for the Train-locked G5 tissue detector on AGGC Test.

Subset3 resamples specimens. Subset1 and Subset2 resample slides.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

SPEC = re.compile(r"(?:Train|Test)_(\d+)")


def auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    better = ties = 0.0
    for p in pos:
        better += float(np.sum(p > neg))
        ties += float(np.sum(p == neg))
    return (better + 0.5 * ties) / (len(pos) * len(neg))


def boot(y: np.ndarray, s: np.ndarray, groups: list[str] | None, n_boot: int, seed: int) -> dict:
    point = auc(y, s)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    if groups is None:
        n = len(y)
        for i in range(n_boot):
            ix = rng.integers(0, n, size=n)
            draws[i] = auc(y[ix], s[ix])
        unit = "slide"
        n_unit = int(n)
    else:
        uniq = sorted(set(groups))
        buckets = {g: np.array([i for i, gg in enumerate(groups) if gg == g]) for g in uniq}
        n = len(uniq)
        for i in range(n_boot):
            pick = rng.choice(uniq, size=n, replace=True)
            ix = np.concatenate([buckets[g] for g in pick])
            draws[i] = auc(y[ix], s[ix])
        unit = "specimen"
        n_unit = int(n)
    ok = draws[np.isfinite(draws)]
    lo, hi = np.quantile(ok, [0.025, 0.975])
    return {
        "unit": unit,
        "n_units": n_unit,
        "n_slides": int(len(y)),
        "n_g5": int(y.sum()),
        "auc": float(point),
        "ci95": [float(lo), float(hi)],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    payload = json.loads(args.json.read_text())
    thr = payload["train"]["youden_threshold"]
    out = {"threshold_from_train": thr, "n_boot": args.n_boot, "seed": args.seed, "test": {}}
    for block in payload["test"]:
        slides = block["slides"]
        y = np.array([int(s["gt_has_g5"]) for s in slides])
        score = np.array([float(s["pred_g5_frac_tissue"]) for s in slides])
        groups = None
        if block["name"].startswith("S3"):
            groups = []
            for s in slides:
                m = SPEC.search(s["slide_id"])
                groups.append(m.group(1) if m else s["slide_id"])
        row = boot(y, score, groups, args.n_boot, args.seed)
        called = score > thr
        tp = int(((y == 1) & called).sum())
        fn = int(((y == 1) & ~called).sum())
        tn = int(((y == 0) & ~called).sum())
        fp = int(((y == 0) & called).sum())
        row["sens"] = tp / (tp + fn) if (tp + fn) else float("nan")
        row["spec"] = tn / (tn + fp) if (tn + fp) else float("nan")
        out["test"][block["name"]] = row
        print(
            f"{block['name']} AUC {row['auc']:.3f} "
            f"({row['ci95'][0]:.3f} to {row['ci95'][1]:.3f}) "
            f"n={row['n_units']} {row['unit']} sens={row['sens']:.3f} spec={row['spec']:.3f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
