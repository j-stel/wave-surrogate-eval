# Test data

| File | Contents |
| --- | --- |
| `sample_2012_<month>_V4.nc` | One month of the 2012 test year for input set V4: ERA5 inputs interpolated to the 40 × 40 grid (`inputs`, bathymetry as the last channel), SWAN significant wave height (`hs_swan`) and bathymetry. Land cells are NaN. |
| `norm_stats_V4.json` | Per-channel min–max normalisation statistics from the 2013 training year (ocean cells only). |

Both files are made with `scripts/make_sample_data.py`.

The trained weights of the M2a/V4 surrogate are attached to the GitHub Release
(they are larger than GitHub's 100 MB file limit).

Source data: ERA5 (Copernicus Climate Change Service) and SWAN 41.31 output
computed by the authors.
