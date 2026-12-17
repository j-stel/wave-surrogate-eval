# Test data

March 2012, from the 2012 test year (31 windows × 24 hours on the 40 × 40 grid). The month includes the most energetic window of the test year (8 March, Hs up to 10.7 m).

| File | Variables | Contents |
| --- | --- | --- |
| `sample_2012_03_V4.nc` | `hs_swan`, `bathymetry` | SWAN 41.31 significant wave height (the reference) and water depth. Only the 1,299 ocean cells evaluated in the paper hold values; all other cells are NaN. |
| `predictions_2012_03_M1_V4.nc` | `hs_pred` | Hs predicted by the M1 surrogate (2D U-Net baseline) with input set V4, for the same cells and hours. |

Run the stratified evaluation on them:

```bash
python scripts/evaluate.py --sample data/sample_2012_03_V4.nc \
    --pred data/predictions_2012_03_M1_V4.nc --out results/
```

Expected pooled result for this month: RMSE 0.165 m, MAE 0.121 m, bias +0.018 m, n = 966,456 cell-hours.

The ERA5 input fields are not redistributed here; they are available from the Copernicus Climate Change Service Climate Data Store. Trained weights are available from the authors on request.
