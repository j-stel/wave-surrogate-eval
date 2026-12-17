"""
Build the public test sample: one month of the 2012 test year for one input set,
plus the normalisation statistics from the 2013 training year.

Run this where the experiment Zarr stores live. It writes:
    data/sample_2012_<month>_<input set>.nc
    data/norm_stats_<input set>.json

Example:
    python scripts/make_sample_data.py \
        --test-inputs  exp4_swell_waves_wind_bathy_2012_inputs.zarr \
        --test-target  exp4_swell_waves_wind_bathy_2012_outputs.zarr \
        --train-inputs exp4_swell_waves_wind_bathy_2013_inputs.zarr \
        --train-target exp4_swell_waves_wind_bathy_2013_outputs.zarr \
        --start 2012-01-01 --end 2012-01-31 --input-set V4

Store layout expected (as produced by the preprocessing for the paper):
    data variable (batch, time_step, latitude, longitude, variable)
    coordinate batch_start_time on batch
    optional static_bathymetry (latitude, longitude) in the input store
"""

import argparse
import json
import os

import numpy as np
import xarray as xr

STATIC = "static_bathymetry"


def main_var(ds):
    for v in ds.data_vars:
        if v != STATIC and ds[v].ndim >= 4:
            return v
    raise ValueError(f"No 4-D/5-D data variable in {list(ds.data_vars)}")


def with_bathymetry(ds):
    """Return (data, bathymetry) with bathymetry tiled on as the last channel."""
    data = ds[main_var(ds)].values.astype(np.float32)
    if STATIC not in ds:
        return data, None
    bathy = ds[STATIC].values.astype(np.float32)
    tiled = np.broadcast_to(bathy[None, None, :, :, None], data.shape[:4] + (1,))
    return np.concatenate([data, tiled], axis=-1), bathy


def ocean_minmax(x, ocean):
    """Per-channel min/max over ocean cells only. x: (..., C); ocean: (...)."""
    flat = x.reshape(-1, x.shape[-1])
    keep = ocean.reshape(-1)
    return np.nanmin(flat[keep], axis=0).tolist(), np.nanmax(flat[keep], axis=0).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-inputs", required=True)
    ap.add_argument("--test-target", required=True)
    ap.add_argument("--train-inputs", required=True)
    ap.add_argument("--train-target", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--input-set", required=True, help="V1 ... V5")
    ap.add_argument("--out-dir", default="data")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # ---- normalisation statistics from the training year ----
    tr_in, _ = with_bathymetry(xr.open_zarr(a.train_inputs))
    tr_tg = xr.open_zarr(a.train_target)
    tr_tg = tr_tg[main_var(tr_tg)].values.astype(np.float32)
    ocean = np.isfinite(tr_tg[..., 0])
    in_min, in_max = ocean_minmax(tr_in, ocean)
    tg_min, tg_max = ocean_minmax(tr_tg, ocean)
    stats = {"input_set": a.input_set, "input_min": in_min, "input_max": in_max,
             "target_min": tg_min, "target_max": tg_max,
             "note": "per-channel min-max over ocean cells of the 2013 training year; "
                     "bathymetry is the last input channel"}
    with open(os.path.join(a.out_dir, f"norm_stats_{a.input_set}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    del tr_in, tr_tg

    # ---- one month of the test year ----
    ds_in = xr.open_zarr(a.test_inputs)
    ds_tg = xr.open_zarr(a.test_target)
    t = ds_in["batch_start_time"].values
    sel = np.where((t >= np.datetime64(a.start)) & (t <= np.datetime64(a.end)))[0]
    if sel.size == 0:
        raise SystemExit("No windows in that date range.")
    x, bathy = with_bathymetry(ds_in.isel(batch=sel))
    y = ds_tg.isel(batch=sel)
    y = y[main_var(y)].values.astype(np.float32)[..., 0]

    out = xr.Dataset(
        {
            "inputs": (("window", "hour", "lat", "lon", "channel"), x),
            "hs_swan": (("window", "hour", "lat", "lon"), y),
        },
        coords={"window_start": ("window", t[sel])},
        attrs={"title": f"Test sample {a.start} to {a.end}, input set {a.input_set}",
               "inputs": "ERA5 fields interpolated to the 40x40 SWAN grid; NaN on land",
               "hs_swan": "SWAN significant wave height (m); NaN on land"},
    )
    for c in ("latitude", "longitude"):
        if c in ds_in.coords:
            out = out.assign_coords({c[:3]: ds_in[c].values})
    if bathy is not None:
        out["bathymetry"] = (("lat", "lon"), bathy)
    enc = {v: {"zlib": True, "complevel": 5} for v in out.data_vars}
    name = f"sample_{a.start[:7].replace('-', '_')}_{a.input_set}.nc"
    out.to_netcdf(os.path.join(a.out_dir, name), encoding=enc)
    print(f"Wrote {name}: {x.shape[0]} windows, {x.shape[-1]} channels")


if __name__ == "__main__":
    main()
