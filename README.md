# Neutron log reconstruction

**A reproducible single-well example of filling neutron log gaps with companion logs.** Bulk density, gamma ray and resistivity are the default inputs; caliper (borehole diameter) is optional. Measured values are preserved, and predictions beyond the training feature ranges are flagged.

![Synthetic well: missing neutron input, MLP-filled gap, and blind prediction against synthetic reference](examples/synthetic_preview.png)

**How to read the figure:** A shows missing input at 1720–1740 m; B shows the MLP fill at those depths, not independently verified measurements. C shows a separate measured-in-simulation interval at 1600–1630 m withheld for evaluation; its orange curve was predicted before refitting. All three panels are synthetic.

## Try it in five commands

From the repository root, in a Python 3.12 virtual environment:

```bash
python -m pip install -r requirements.txt
python examples/generate_demo.py --out demo
python reconstruct.py demo/synthetic_well.csv --holdout 1600 1630 --out demo/run
python reconstruct.py demo/synthetic_well.csv --holdout 1600 1630 --caliper DS --out demo/run_ds
python -m unittest
```

The example generator produces a public, reproducible CSV from seed 42. It needs no LAS, account, or field data. Its 3,000 rows cover 1500–1799.9 m on a 0.1 m measured-depth (MD) grid. The columns are MD (m), GR (synthetic gamma response), RHOB (g/cm³), BK (Ω·m), NK (fraction) and DS (synthetic diameter, mm). The input CSV contains 200 blank NK samples. The reconstruction writes:

| Output in each run directory | What to inspect |
| --- | --- |
| `logs.csv` | `NK_FILLED` and `NK_SOURCE`: expect 2,800 measured and 200 predicted samples in the default synthetic run. |
| `blind.csv`, `blind.png` | Predictions versus reference for the 300 separately held-out rows. |
| `metrics.csv` | MAE, RMSE and R² on the same blind rows for Mean, Ridge and MLP. |

## Baselines and limits

With the default synthetic holdout and 5 m exclusion buffer, both Ridge and MLP reach approximately **0.97 R²**, with Ridge slightly ahead in the reference run. They use the same test rows and training-only scaling. The MLP (32 → 16, tanh) is an experiment, not a required improvement over Ridge. This is not a PINN, a field validation, or evidence of transfer to other wells.

The caliper runs are comparisons, not automatic corrections. Evaluate each neutron probe separately (for example, run once with `--target NKTB` and again with `--target NKTM` on your own aligned CSV); never infer that a gain on one probe applies to another. Example blocked comparison on the bundled generator's output:

```bash
python compare_caliper.py demo/synthetic_well.csv --target NK --density RHOB --gamma GR --rt BK --caliper DS --interval 1600 1690 --width 30 --buffer 5 --out demo/compare
```

## Your well

Keep real well CSVs and all outputs derived from them out of Git. In particular,
`logs.csv` retains **all input columns**, which may include well identifiers or
other sensitive metadata. Use `local-data/` for private inputs and experiment
outputs. Review and de-identify any artifact before sharing it, and publish
only synthetic examples in this repository. Ignore rules are a safeguard, not
a substitute for reviewing staged files.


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
