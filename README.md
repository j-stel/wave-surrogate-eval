# wave-surrogate-eval

Code and test data for:

> Stella, J. and Margetts, L. *Influence of input configuration and neural network architecture for surrogate downscale modelling of coastal wave physics.* Environmental Modelling & Software (under review).

The paper compares 25 neural-network surrogates of SWAN significant wave height (Hs) in the Outer Hebrides, UK: five U-Net architectures × five input sets. It also sets out an evaluation framework that splits surrogate error by sea state, water depth and location. This repository holds what is needed to check those results:

- the five architectures (`models/architectures.py`);
- the training configuration used for all 25 surrogates (`config/training.yaml`);
- the stratified evaluation framework (`evaluation/`);
- a test sample from the 2012 evaluation year: SWAN Hs, water depth and M1/V4 surrogate predictions for March 2012 (`data/`).

Trained weights are available from the authors on request.

## Architectures

| Label | Class | What it tests | Parameters (V4, 7 channels) |
| --- | --- | --- | --- |
| M1 | `UNet2D_Baseline` | 2D U-Net with concatenation skips (reference) | 31.0 M |
| M2 | `UNet2D_NoSkip` | Skip connections removed | 27.9 M |
| M2a | `UNet2D_AttentionSkip` | Additive attention-gated skips (Oktay et al., 2018) | 31.4 M |
| M3 | `UNet3D_Separable` | Separable spatial and temporal 3D convolutions | 94.5 M |
| M3a | `UNet2D_TemporalAttention` | 2D U-Net with multi-head self-attention over the 24 h window | 38.2 M |

Every model takes `(batch, time, lat, lon, channels)` and returns `(batch, time, lat, lon, 1)`.

## Input sets

Channels as stored and fed to the network, in this order:

| Set | Channels | Variables |
| --- | --- | --- |
| V1 | 2 | `u10`, `v10` |
| V2 | 3 | `u10`, `v10`, bathymetry |
| V3 | 6 | `Hsig`, `mwd`, `Tp`, `u10`, `v10`, bathymetry |
| V4 | 7 | `Hswell`, `Hsig`, `mwd`, `Tp`, `u10`, `v10`, bathymetry |
| V5 | 8 | `swell_ratio`, `Hswell`, `Hsig`, `mwd`, `Tp`, `u10`, `v10`, bathymetry |

| Name | Meaning | ERA5 source |
| --- | --- | --- |
| `u10`, `v10` | Eastward and northward 10 m wind (m/s) | `u10`, `v10` |
| `Hsig` | Significant wave height (m) | `swh` |
| `mwd` | Mean wave direction (degrees) | `mwd` |
| `Tp` | Peak wave period (s) | `pp1d` |
| `Hswell` | Swell height (m), partitioned from the ERA5 directional wave spectra (Hanson and Phillips, 2001; Portilla et al., 2009) | derived from `d2fd` |
| `swell_ratio` | `Hswell` / `Hsig` (dimensionless) | derived |

ERA5 fields are interpolated to the 40 × 40 SWAN grid (0.05°). Bathymetry is a static field tiled over time and added as the last channel.

## Install

```bash
conda env create -f environment.yml
conda activate wave-surrogate-eval
```

A GPU is not needed for prediction or evaluation.

## Quick start

Reproduce the stratified evaluation for the test sample:

```bash
python scripts/evaluate.py --sample data/sample_2012_03_V4.nc \
    --pred data/predictions_2012_03_M1_V4.nc --out results/
```

This writes pooled, depth-band and sea-state tables to `results/`. Pooled result for the sample: RMSE 0.165 m, MAE 0.121 m, bias +0.018 m. Sea-state bands use percentiles of the file given; pass `--thresholds` with the full-year P50, P70, P90, P95 and P99 of SWAN Hs to match the paper's bands.

To evaluate your own surrogate, train it with the settings in `config/training.yaml`, write its predictions with `scripts/predict.py`, and run `evaluate.py` on them. `scripts/make_sample_data.py` builds a sample with ERA5 inputs from the experiment Zarr stores.

## Evaluation conventions

- The reference is SWAN Hs. The baseline is ERA5 Hs interpolated to the same grid.
- Residual = prediction − SWAN, so a positive bias means over-prediction.
- Only ocean cells are counted.
- Sea-state strata are mutually exclusive percentile bands of SWAN Hs: <P50, P50–70, P70–90, P90–95, P95–99, >P99.
- Depth bands are mutually exclusive: <10 m, 10–20 m, 20–50 m, ≥50 m.
- Normalised RMSE = RMSE ÷ mean SWAN Hs in the same stratum.

## Data sources

- **ERA5 reanalysis:** Copernicus Climate Change Service Climate Data Store (Hersbach et al., 2020).
- **SWAN 41.31:** Delft University of Technology, https://swanmodel.sourceforge.io. The SWAN runs were made by the authors.

## Licence

MIT. See `LICENSE`.

## Citation

See `CITATION.cff`, or use the **Cite this repository** button on GitHub.
