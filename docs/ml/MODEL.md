# Yield model

## What it is

A scikit-learn `RandomForestRegressor` (100 trees, depth 15, at least 2 rows per leaf, seed 42) behind a one-hot encoder for crop and season. File: `model/yield_prediction_pipeline.pkl`. It was not retrained or tuned in this work.

It predicts **district average yield** in kg/ha from nine inputs: `Crop, Season, Temperature, Rainfall, Humidity, pH, Nitrogen, Phosphorus, Potassium`. Weather is annual; N, P and K are district fertilizer use; pH comes from soil order. It does not know the district or its past yields.

## Data and splits

[crop-yield](https://github.com/sid09008mane/crop-yield) (MIT): ICRISAT district yields with NASA POWER weather. 145,787 district-crop-year rows, 309 districts, 21 crops, 1981-2017.

| Split | Years | Rows | Use |
|---|---|---|---|
| Train | 1981-2012 | 127,406 | Fit |
| Validation | 2013-2014 | 7,553 | Now also the interval calibration set |
| Test | 2015-2017 | 10,828 | Reporting only |

The saved model reproduces the validation and test scores in its metadata and in `experiments/CropMosaic_Final.ipynb`, so they describe the same model.

## Verdict

**The forest adds no measurable predictive value over a district's recent history.**

| Test years 2015-2017 | MAE kg/ha | R² |
|---|---|---|
| Five-year district mean | 363 | 0.82 |
| Five-year district median (used by the application) | 371 | 0.79 |
| Median frozen at 2012, the model's cut-off | 442 | 0.74 |
| Random Forest | 543 | 0.70 |
| Crop-wide mean | 677 | 0.57 |

- The mean and median each win all 17 rolling-origin years. State figures also beat the forest on districts held out from training.
- By crop, the forest beats the median only for soybean.
- The forest beats a crop-wide or global average, so it has learned something, but less than local history holds.
- Within a crop, its R² is below zero for barley, chickpea, cotton, groundnut, pearl millet and pigeonpea.

Figures: [EVALUATION.md](EVALUATION.md).

## Effect on allocation

**The yield source materially changes the plans.** Over 3,120 district cases ([ALLOCATION.md](ALLOCATION.md), median; [ALLOCATION_MEAN.md](ALLOCATION_MEAN.md), mean):

- The main crop differs between forest and median in 35-40% of cases; another optimizer seed changes it in about 0%.
- At the yields later recorded, median plans earned more than forest plans on average: about ₹10,000 per 10 ha (conservative, balanced) and ₹30,000 (aggressive). The balanced interval includes zero, and with scarce water none of the three differences is clear.
- Over whole Pareto fronts the difference is not clear either (95% interval includes zero).
- Median plans earned **less** than mean plans: ₹31,000 per 10 ha for the aggressive plan (clear), about ₹4,500 for the others (not clear). Their worst 5% of outcomes were no better. The recorded yields used to judge include any bad records, which may favour the mean.
- Neither is safe in every case. In Tumkur, kharif 2017, median plans put 3-5 ha into cotton, which failed, and lost money.

The median was chosen to stop a single bad record from dominating a plan (Tumkur cotton: mean 724, median 408 kg/ha), not because it predicts or allocates better. On 2001-2014 it was about as accurate as the mean.

The comparison uses a rolling five-year window, which had seen 2013-2016 where the forest had not.

## Prediction intervals

One split-conformal half-width per crop. The 80% intervals covered 75.7% of test rows and the 90% intervals 87.3%; cotton is worst (69.3% and 79.2%). Yields rise over time, so the calibration years are not exchangeable with later ones and the usual guarantee does not apply. The intervals are also wide.

## In the application

**The optimizer plans on the district's 2013-2017 median yield**, falling back to the state median, and to the forest where neither exists (for example when the farm has no district or state, as on the old `index.html` page). A nationwide crop figure never replaces the forest, because it was less accurate. `yield_source: "model"` forces the forest. Each run reports both figures ([API.md](../API.md)).

- Weather, soil and fertilizer inputs have no effect on plans built from medians.
- The medians end in 2017.
- The allocation experiment used a rolling window over 2015-2017, not this fixed table.

## Reproducing

```bash
curl -L -o /tmp/crop_yield_dataset.csv https://raw.githubusercontent.com/sid09008mane/crop-yield/main/crop_yield_dataset.csv
.venv/bin/python scripts/evaluate_model.py --data /tmp/crop_yield_dataset.csv
.venv/bin/python scripts/allocation_experiment.py --data /tmp/crop_yield_dataset.csv
.venv/bin/python scripts/allocation_experiment.py --data /tmp/crop_yield_dataset.csv --baseline mean
```

The first script refuses to run if the data does not reproduce the model's recorded test error. The results here used the file with SHA-256 given in EVALUATION.md.
