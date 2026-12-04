#!/usr/bin/env python3
"""Paired per-slide bootstrap of PANDA+ cancer Dice. Later minus earlier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    keep = df[["slide_id", "cancer_dice", "bucket"]].copy()
    keep["slide_id"] = keep["slide_id"].astype(str)
    return keep


def paired(a: pd.DataFrame, b: pd.DataFrame, n_boot: int, seed: int) -> dict:
    m = a.merge(b, on="slide_id", suffixes=("_a", "_b"))
    diff = m["cancer_dice_b"].to_numpy(float) - m["cancer_dice_a"].to_numpy(float)
    point = float(np.nanmean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    draws = diff[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "n_slides": int(n),
        "earlier_mean": float(m["cancer_dice_a"].mean()),
        "later_mean": float(m["cancer_dice_b"].mean()),
        "diff": point,
        "ci95": [float(lo), float(hi)],
        "excludes_0": bool(lo > 0 or hi < 0),
    }


def subset(df: pd.DataFrame, which: str) -> pd.DataFrame:
    if which == "all48":
        return df
    if which == "clean30":
        return df[df["bucket"] == "clean"]
    raise SystemExit(which)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--locked", type=Path, required=True)
    p.add_argument("--r2", type=Path, required=True)
    p.add_argument("--r3", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    models = {"locked": load(args.locked), "r2": load(args.r2), "r3": load(args.r3)}
    steps = (("locked_to_r2", "locked", "r2"), ("r2_to_r3", "r2", "r3"))
    payload = {"unit": "slide", "n_boot": args.n_boot, "seed": args.seed, "groups": {}}
    for which in ("all48", "clean30"):
        payload["groups"][which] = {}
        for name, left, right in steps:
            payload["groups"][which][name] = paired(
                subset(models[left], which),
                subset(models[right], which),
                args.n_boot,
                args.seed,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    for which, steps_out in payload["groups"].items():
        for name, row in steps_out.items():
            lo, hi = row["ci95"]
            print(
                f"{which} {name} n={row['n_slides']} "
                f"{row['earlier_mean']:.3f} -> {row['later_mean']:.3f} "
                f"diff {row['diff']:+.3f} ({lo:+.3f} to {hi:+.3f})"
            )


if __name__ == "__main__":
    main()
