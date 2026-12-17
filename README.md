# wave-surrogate-eval

Code and test data for:

> Stella, J. and Margetts, L. *Influence of input configuration and neural network architecture for surrogate downscale modelling of coastal wave physics.* Environmental Modelling & Software (under review).

The paper compares 25 neural-network surrogates of SWAN significant wave height (Hs) in the Outer Hebrides, UK: five U-Net architectures × five input sets. It also sets out an evaluation framework that splits surrogate error by sea state, water depth and location. This repository holds what is needed to check those results:

- the five architectures (`models/architectures.py`);
- the training configuration used for all 25 surrogates (`config/training.yaml`);
- the stratified evaluation framework (`evaluation/`);
- a test sample from the 2012 evaluation year and the normalisation statistics (`data/`);
- trained weights for the best configuration, M2a with input set V4 (GitHub Release).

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

| Set | Channels | Variables |
| --- | --- | --- |
| V1 | 2 | u10, v10 |
| V2 | 3 | u10, v10, bathymetry |
| V3 | 6 | swh, mwd, mwp, u10, v10, bathymetry |
| V4 | 7 | swh, mwd, mwp, u10, v10, shts, bathymetry |
| V5 | 8 | swh, mwd, mwp, u10, v10, shts, swell ratio, bathymetry |

ERA5 fields are interpolated to the 40 × 40 SWAN grid (0.05°). Bathymetry is a static field tiled over time and added as the last channel.

## Install

```bash
conda env create -f environment.yml
conda activate wave-surrogate-eval
```

A GPU is not needed for prediction or evaluation.

## Quick start

1. Download `m2a_v4.pt` from the latest [Release](https://github.com/j-stel/wave-surrogate-eval/releases).
2. Predict Hs for the test sample:

   ```bash
   python scripts/predict.py --model M2a --weights m2a_v4.pt \
       --sample data/sample_2012_01_V4.nc --stats data/norm_stats_V4.json \
       --out predictions_M2a_V4.nc
   ```

3. Run the stratified evaluation:

   ```bash
   python scripts/evaluate.py --sample data/sample_2012_01_V4.nc \
       --pred predictions_M2a_V4.nc --out results/
   ```

   This writes pooled, depth-band and sea-state tables to `results/`. Use `--thresholds` to give the full-year SWAN Hs percentiles (P50, P70, P90, P95, P99) so that the sea-state bands match the paper.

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
