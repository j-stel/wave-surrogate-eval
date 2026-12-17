"""
Run a trained surrogate on the test sample and save its Hs predictions.

    python scripts/predict.py --model M2a --weights m2a_v4.pt \
        --sample data/sample_2012_01_V4.nc --stats data/norm_stats_V4.json \
        --out predictions_M2a_V4.nc

Runs on CPU if no GPU is present.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.architectures import build_model  # noqa: E402

MAX_HS = 20.0
EPS = 1e-8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="M1, M2, M2a, M3 or M3a")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    ds = xr.open_dataset(a.sample)
    st = json.load(open(a.stats))
    x = np.nan_to_num(ds["inputs"].values.astype(np.float32), nan=0.0)
    in_min, in_max = np.array(st["input_min"], np.float32), np.array(st["input_max"], np.float32)
    tg_min, tg_max = float(st["target_min"][0]), float(st["target_max"][0])
    x = (x - in_min) / (in_max - in_min + EPS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a.model, in_channels=x.shape[-1]).to(device)
    model.load_state_dict(torch.load(a.weights, map_location=device))
    model.eval()

    T = x.shape[1]
    preds = []
    with torch.no_grad():
        for i in range(0, x.shape[0], a.batch):
            xb = torch.from_numpy(x[i:i + a.batch]).to(device)
            if a.model in ("M3", "E3a_3d_separable") and T % 16:
                pad = 16 - T % 16
                xb = torch.cat([xb, xb.new_zeros(xb.shape[0], pad, *xb.shape[2:])], dim=1)
            preds.append(model(xb)[:, :T, ..., 0].float().cpu().numpy())
    hs = np.concatenate(preds) * (tg_max - tg_min + EPS) + tg_min
    hs = np.clip(hs, 0.0, MAX_HS)
    hs[~np.isfinite(ds["hs_swan"].values)] = np.nan  # land

    xr.Dataset({"hs_pred": (ds["hs_swan"].dims, hs.astype(np.float32))},
               coords=ds["hs_swan"].coords,
               attrs={"model": a.model, "weights": os.path.basename(a.weights)}
               ).to_netcdf(a.out)
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
