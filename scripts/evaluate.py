"""
Stratified evaluation of surrogate predictions against SWAN.

    python scripts/evaluate.py --sample data/sample_2012_01_V4.nc \
        --pred predictions_M2a_V4.nc --out results/

Writes pooled.csv, by_depth.csv, by_seastate.csv and by_depth_seastate.csv.
Sea-state bands use percentiles of SWAN Hs in the file given. To use the
full-year thresholds from the paper, pass --thresholds with five values for
P50, P70, P90, P95 and P99 in metres.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.metrics import pooled, per_window_rmse  # noqa: E402
from evaluation.stratify import by_depth, by_seastate, hs_thresholds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--thresholds", type=float, nargs=5, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ds = xr.open_dataset(a.sample)
    ref = ds["hs_swan"].values
    pred = xr.open_dataset(a.pred)["hs_pred"].values
    depth = ds["bathymetry"].values if "bathymetry" in ds else None
    thr = dict(zip((50, 70, 90, 95, 99), a.thresholds)) if a.thresholds else hs_thresholds(ref)

    p = pooled(pred, ref)
    p["rmse_per_window_median"] = float(np.nanmedian(per_window_rmse(pred, ref)))
    pd.DataFrame([p]).to_csv(os.path.join(a.out, "pooled.csv"), index=False)
    by_seastate(pred, ref, thresholds=thr).to_csv(os.path.join(a.out, "by_seastate.csv"), index=False)
    if depth is not None:
        by_depth(pred, ref, depth).to_csv(os.path.join(a.out, "by_depth.csv"), index=False)
        by_seastate(pred, ref, depth, thresholds=thr).to_csv(
            os.path.join(a.out, "by_depth_seastate.csv"), index=False)

    print(f"Pooled RMSE {p['rmse']:.4f} m | MAE {p['mae']:.4f} m | bias {p['bias']:+.4f} m | "
          f"n = {p['n']:,}")
    print(f"Tables written to {a.out}/")


if __name__ == "__main__":
    main()
