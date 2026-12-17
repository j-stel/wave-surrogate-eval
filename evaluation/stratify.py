"""
Stratified evaluation: error by sea state and by water depth.

Sea-state strata are mutually exclusive percentile bands of SWAN Hs over all
test-year ocean cell-hours: <P50, P50-70, P70-90, P90-95, P95-99, >P99.
Depth bands are mutually exclusive: <10 m, 10-20 m, 20-50 m, >=50 m.
"""

import numpy as np
import pandas as pd

from .metrics import pooled, normalised_rmse

HS_BANDS = [("<50th", 0, 50), ("50-70th", 50, 70), ("70-90th", 70, 90),
            ("90-95th", 90, 95), ("95-99th", 95, 99), (">99th", 99, 100)]
DEPTH_BANDS = [("<10m", 0, 10), ("10-20m", 10, 20), ("20-50m", 20, 50), (">=50m", 50, np.inf)]


def hs_thresholds(ref, percentiles=(50, 70, 90, 95, 99)):
    """Percentile thresholds of SWAN Hs over all finite (ocean) values."""
    r = np.asarray(ref, dtype=np.float64)
    return dict(zip(percentiles, np.nanpercentile(r[np.isfinite(r)], percentiles)))


def depth_masks(depth):
    """Boolean (lat, lon) masks for each depth band. depth: positive metres, NaN on land."""
    d = np.asarray(depth, dtype=np.float64)
    return {name: np.isfinite(d) & (d >= lo) & (d < hi) for name, lo, hi in DEPTH_BANDS}


def _hs_mask(ref, lo_pct, hi_pct, thr):
    lo = -np.inf if lo_pct == 0 else thr[lo_pct]
    hi = np.inf if hi_pct == 100 else thr[hi_pct]
    return (ref >= lo) & (ref < hi)


def by_depth(pred, ref, depth):
    rows = []
    for name, m in depth_masks(depth).items():
        s = pooled(pred, ref, m)
        rows.append({"depth_band": name, **s, "rmse_norm": normalised_rmse(s),
                     "cells": int(m.sum())})
    return pd.DataFrame(rows)


def by_seastate(pred, ref, depth=None, thresholds=None):
    """Error per Hs percentile band, optionally split by depth band too.

    Pass `thresholds` from the full test year when evaluating a subset, so the
    bands mean the same thing as in the paper.
    """
    ref = np.asarray(ref, dtype=np.float64)
    thr = thresholds or hs_thresholds(ref)
    depth_sets = depth_masks(depth) if depth is not None else {"all": None}
    rows = []
    for dname, dm in depth_sets.items():
        for hname, lo, hi in HS_BANDS:
            m = _hs_mask(ref, lo, hi, thr)
            if dm is not None:
                m = m & np.broadcast_to(dm, ref.shape)
            s = pooled(pred, ref, m)
            rows.append({"depth_band": dname, "hs_stratum": hname, **s,
                         "rmse_norm": normalised_rmse(s)})
    return pd.DataFrame(rows)
