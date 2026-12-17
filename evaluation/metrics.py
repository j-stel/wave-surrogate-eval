"""
Error metrics used in the paper.

Conventions
- Reference: SWAN significant wave height. Baseline: ERA5 Hs interpolated to the grid.
- Residual = prediction - SWAN, so a positive bias means over-prediction.
- Only ocean cells count. Land cells are NaN in the reference and are dropped.
- Arrays are (window, hour, lat, lon) or any shape, as long as pred, ref and
  any mask broadcast together.
"""

import numpy as np


def _valid(pred, ref, mask=None):
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(ref)
    if mask is not None:
        ok &= np.broadcast_to(np.asarray(mask, dtype=bool), ok.shape)
    return pred[ok], ref[ok]


def pooled(pred, ref, mask=None):
    """RMSE, MAE, bias and n over every ocean cell-hour pooled together."""
    p, r = _valid(pred, ref, mask)
    if p.size == 0:
        return {"rmse": np.nan, "mae": np.nan, "bias": np.nan, "mean_hs": np.nan, "n": 0}
    e = p - r
    return {
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(np.abs(e))),
        "bias": float(np.mean(e)),
        "mean_hs": float(np.mean(r)),
        "n": int(p.size),
    }


def per_window_rmse(pred, ref, mask=None):
    """RMSE of each 24 h window (first axis). The paper reports the median."""
    pred = np.asarray(pred)
    ref = np.asarray(ref)
    out = np.empty(pred.shape[0])
    for i in range(pred.shape[0]):
        m = None if mask is None else np.broadcast_to(mask, pred.shape)[i]
        out[i] = pooled(pred[i], ref[i], m)["rmse"]
    return out


def normalised_rmse(stats):
    """RMSE divided by mean SWAN Hs within the same stratum."""
    return stats["rmse"] / stats["mean_hs"] if stats["mean_hs"] else np.nan


def per_cell(pred, ref):
    """Per-cell RMSE and mean bias maps over all times. pred/ref: (..., lat, lon)."""
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    lat, lon = pred.shape[-2:]
    e = (pred - ref).reshape(-1, lat, lon)
    with np.errstate(invalid="ignore"):
        rmse = np.sqrt(np.nanmean(e ** 2, axis=0))
        bias = np.nanmean(e, axis=0)
    return rmse, bias
