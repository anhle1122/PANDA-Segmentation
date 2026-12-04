#!/usr/bin/env python3
"""Paired patient bootstrap of official SICAP cancer Dice and false-cancer rate.

Resamples the 21 official-test patients. Slides from a drawn patient stay together.
Each draw pools the per-slide confusion matrices, then takes later minus earlier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from train.sicap_metrics import dice_from_sicap_cm  # noqa: E402


def load_patients(path: Path) -> dict[str, np.ndarray]:
    df = pd.read_csv(path)
    cols = [f"c{i}" for i in range(36)]
    out: dict[str, np.ndarray] = {}
    for pid, g in df.groupby("patient_id"):
        cm = np.zeros((6, 6), dtype=np.int64)
        for row in g[cols].to_numpy():
            cm += row.reshape(6, 6)
        out[str(pid)] = cm
    return out


def metrics(cm: np.ndarray) -> tuple[float, float]:
    m = dice_from_sicap_cm(cm)
    return float(m["cancer"]), float(m["nc_to_cancer"])


def paired(a: dict[str, np.ndarray], b: dict[str, np.ndarray], n_boot: int, seed: int) -> dict:
    ids = sorted(set(a) & set(b))
    ca = np.stack([a[i] for i in ids])
    cb = np.stack([b[i] for i in ids])
    base_a = metrics(ca.sum(axis=0))
    base_b = metrics(cb.sum(axis=0))
    rng = np.random.default_rng(seed)
    d_can = np.empty(n_boot)
    d_nc = np.empty(n_boot)
    n = len(ids)
    for i in range(n_boot):
        draw = rng.integers(0, n, size=n)
        ma = metrics(ca[draw].sum(axis=0))
        mb = metrics(cb[draw].sum(axis=0))
        d_can[i] = mb[0] - ma[0]
        d_nc[i] = mb[1] - ma[1]

    def pack(diff: np.ndarray, point: float) -> dict:
        lo, hi = np.quantile(diff, [0.025, 0.975])
        return {
            "diff": point,
            "ci95": [float(lo), float(hi)],
            "excludes_0": bool(lo > 0 or hi < 0),
        }

    return {
        "n_patients": n,
        "earlier_cancer": base_a[0],
        "later_cancer": base_b[0],
        "earlier_nc_to_cancer": base_a[1],
        "later_nc_to_cancer": base_b[1],
        "cancer": pack(d_can, base_b[0] - base_a[0]),
        "nc_to_cancer": pack(d_nc, base_b[1] - base_a[1]),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ep57", type=Path, required=True)
    p.add_argument("--locked", type=Path, required=True)
    p.add_argument("--r2", type=Path, required=True)
    p.add_argument("--r3", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    models = {
        "ep57": load_patients(args.ep57),
        "locked": load_patients(args.locked),
        "r2": load_patients(args.r2),
        "r3": load_patients(args.r3),
    }
    steps = {
        "ep57_to_locked": paired(models["ep57"], models["locked"], args.n_boot, args.seed),
        "locked_to_r2": paired(models["locked"], models["r2"], args.n_boot, args.seed),
        "r2_to_r3": paired(models["r2"], models["r3"], args.n_boot, args.seed),
    }
    payload = {
        "unit": "patient",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "note": "Official SICAP Test. Later minus earlier. Cancer Dice is the mean of G3/G4/G5.",
        "steps": steps,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    for name, step in steps.items():
        c, f = step["cancer"], step["nc_to_cancer"]
        print(
            f"{name} patients={step['n_patients']} "
            f"cancer {c['diff']:+.4f} ({c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f}) "
            f"false {f['diff']:+.4f} ({f['ci95'][0]:+.4f} to {f['ci95'][1]:+.4f})"
        )


if __name__ == "__main__":
    main()
