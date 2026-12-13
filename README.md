# Neutron log reconstruction

Fill gaps in a neutron log using density, gamma ray and resistivity from the same well. The model preserves measured samples and flags predictions outside the training range.

![Three input logs and the predicted neutron response compared with withheld synthetic values](preview.png)

**Synthetic benchmark** · On a 30 m blind interval, the neural network reached R² = 0.974. Ridge regression scored slightly higher (0.975). Field validation is pending.

## Model

A small CPU regression experiment for a single well. A 32 → 16 tanh MLP
estimates missing neutron samples from depth-matched bulk density, gamma ray
and one or more log10 resistivity channels. There is no physics loss.
Depth defines the split and is excluded from the features.

## Quick start

Tested with Python 3.12.16. Use a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python reconstruct.py
python -m unittest
```

## Your well

Export a comma-separated UTF-8 CSV with a header, decimal points and one
row per depth including rows with missing neutron measurements. Use increasing
MD in metres. Align tools and check depth shifts, tool changes, washouts and
bad samples before export. Use consistent units throughout the well.
Blank cells, -999, -9999 and -999.25 are treated as missing by default.
Use --null to replace the sentinel list. Zero neutron values are retained.

Choose a **measured** interval for blind testing, separate from the real gap.
Replace example mnemonics and depths with your own.

```bash
python reconstruct.py well.csv --target NK --density RHOB --gamma GR --rt BK --holdout 1600 1630 --out run_bk
python reconstruct.py well.csv --md DEPT --target NKTB --density RHOB --gamma GR --rt BKZ1 BKZ2 BKZ3 --holdout 1600 1630 --buffer 5 --out run_bkz
```

The BKZ names are placeholders for separate positive apparent-resistivity
curves in ohm metres. BK and BKZ instruments have different responses.
Refit with the selected channels. Use a single neutron curve in its native
units. The script does not convert count rates to neutron porosity.

## Optional caliper input

Use a depth-aligned borehole diameter trace to model changes in log response
associated with hole size. The original model remains the default. Example:

```bash
python reconstruct.py well.csv --target NKTB --density GGKP --gamma GK --rt BK --caliper DS --holdout 1600 1630 --out with_ds
```

The diameter is standardized on training rows in its original linear scale.
Only resistivity is log-transformed. Use one consistent diameter unit per well.
Missing, infinite or nonpositive diameter readings prevent prediction in this mode.
Measured neutron samples are preserved. NK_OOD includes the diameter range.
This feature does not correct tool readings or identify washouts by itself.
The synthetic demo also accepts --caliper DS for a smoke test.

### Compare with and without diameter

```bash
python compare_caliper.py well.csv --target NKTB --density GGKP --gamma GK --rt BK --caliper DS --interval 1600 1810 --width 30 --buffer 5 --out comparison_b
```

Both models use the same complete rows inside the requested half-open interval.
Each depth block is withheld once. Training excludes a buffer on either side.
Choose a range with at least 10 complete measurements per block (including
the last partial block) and 50 training rows outside each buffered block.
The script writes predictions.csv and comparison.csv with per-block metrics
and pooled scores computed across all blind predictions. Compare each neutron
channel separately. Check convergence warnings and individual blocks before
choosing the feature. Confirm any gain on independent wells or new intervals.

## Validation and output

Training excludes [top, base) and a 5 m buffer on both sides by default.
Scaling uses training data only. The mean, Ridge and MLP use identical
splits. After scoring, the MLP refits on all complete observations.

- logs.csv preserves measured target values in NK_FILLED. NK_MODEL contains
  refit estimates wherever all inputs are valid. NK_SOURCE marks measured,
  predicted or missing rows. Missing predictors or nonpositive resistivity
  prevent prediction. NK_OOD flags any predictor outside its observed training
  range after refitting. Review flagged estimates before interpretation.
- blind.csv and blind.png compare held-out measurements and predictions before refitting.
- metrics.csv reports MAE and RMSE in target units and dimensionless R².
  Use a different output folder for each run. Repeated runs replace outputs.

## Synthetic smoke test

Seed 42, 0.1 m sampling, 300 blind samples at 1600–1630 m, 200 separate
missing samples at 1720–1740 m. The demo uses a fractional neutron response.

| Model | RMSE | R² |
|---|---:|---:|
| Training mean | 0.09355 | -0.00006 |
| Ridge | 0.01478 | 0.97503 |
| MLP | 0.01520 | 0.97360 |



Ridge wins this example. The synthetic correlations are deliberately simple.
No field accuracy or cross-well transfer is established. Gas, lithology,
borehole conditions and invasion can change the relationship between logs.
Check multiple representative blind intervals before using estimates.
