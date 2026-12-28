"""Evaluate the deployed yield model against historical-mean baselines.

Nothing is tuned here: the saved model is used as it is, and refits for the
rolling-origin and unseen-district tests reuse its hyperparameters unchanged.

Usage: python scripts/evaluate_model.py --data /path/to/crop_yield_dataset.csv
Writes docs/ml/*.csv, docs/ml/EVALUATION.md, model/evaluation.json and
config/district_yields.json.
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ml import evaluation as ev  # noqa: E402
from ml.yield_prediction import FEATURE_COLUMNS, MODEL_METADATA  # noqa: E402

OUT = os.path.join(ROOT, "docs", "ml")
MODEL_PATH = os.path.join(ROOT, "model", "yield_prediction_pipeline.pkl")
ROLLING_YEARS = range(2001, 2018)
COVERAGES = (0.8, 0.9)
MIN_CALIBRATION = 30
APP_CROPS = {
    "Rice": "rice", "Maize": "maize", "Cotton": "cotton", "Pigeonpea": "pigeonpeas",
    "Chickpea": "chickpea", "Minor Pulses": "mungbean, blackgram, lentil",
}
NAMES = {
    "random_forest": "Random Forest (deployed)",
    "five_year": "Five-year district-crop mean",
    "five_year_frozen": "Five-year mean frozen at 2012",
    "five_year_median": "Five-year district-crop median",
    "median_frozen": "Five-year median frozen at 2012",
    "crop_mean": "Crop mean",
    "global_mean": "Global mean",
    "state_five_year": "State-crop five-year mean (other districts)",
    "state_median": "State-crop five-year median (other districts)",
}


def table(rows, columns):
    """rows: list of dicts; columns: list of (key, heading, format)."""
    lines = ["| " + " | ".join(h for _, h, _ in columns) + " |",
             "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(
            "-" if row.get(k) is None or (isinstance(row.get(k), float) and np.isnan(row[k]))
            else f.format(row[k]) for k, _, f in columns) + " |")
    return "\n".join(lines)


METRIC_COLUMNS = [("n", "n", "{:,}"), ("mae", "MAE", "{:,.1f}"), ("rmse", "RMSE", "{:,.1f}"),
                  ("r2", "R²", "{:.3f}"), ("bias", "Bias", "{:+,.1f}")]


def scored(actual, predictions):
    return [{"method": NAMES[k], **ev.metrics(actual, v)} for k, v in predictions.items()]


def main_comparison(data, model):
    train = data[data.Year <= ev.TRAIN_END]
    test = data[data.Year.isin(ev.TEST_YEARS)]
    five, level = ev.five_year_district(data, test)
    frozen, _ = ev.five_year_district(train, test, origin=ev.TRAIN_END)
    predictions = {
        "random_forest": model.predict(test[FEATURE_COLUMNS]),
        "five_year_median": ev.five_year_district(data, test, statistic="median")[0],
        "median_frozen": ev.five_year_district(
            train, test, origin=ev.TRAIN_END, statistic="median")[0],
        "five_year": five,
        "five_year_frozen": frozen,
        "crop_mean": ev.crop_mean(train, test),
        "global_mean": ev.global_mean(train, test),
    }
    return train, test, predictions, level


def differences(test, predictions):
    """Paired MAE difference, Random Forest minus each baseline."""
    forest = np.abs(predictions["random_forest"] - test.Yield.to_numpy())
    rows = []
    for name, values in predictions.items():
        if name == "random_forest":
            continue
        mean, low, high = ev.cluster_bootstrap(
            forest - np.abs(values - test.Yield.to_numpy()), test.Region)
        rows.append({"method": NAMES[name], "difference": mean, "low": low, "high": high})
    return rows


def crop_table(test, predictions):
    rows = []
    for crop, index in test.groupby("Crop").indices.items():
        actual = test.Yield.to_numpy()[index]
        for name in ("random_forest", "five_year_median", "median_frozen", "five_year",
                     "five_year_frozen"):
            values = predictions[name][index]
            scores = ev.metrics(actual, values)
            rows.append({
                "crop": crop, "app_crops": APP_CROPS.get(crop, ""), "method": name,
                **scores,
                "mean_actual": float(actual.mean()),
                "mean_predicted": float(values.mean()),
                "relative_mae": scores["mae"] / float(actual.mean()),
            })
    return pd.DataFrame(rows)


def rolling_origin(data, model):
    """For each year: refit on all earlier years, predict that year."""
    rows = []
    for year in ROLLING_YEARS:
        train, test = data[data.Year < year], data[data.Year == year]
        forest = clone(model).fit(train[FEATURE_COLUMNS], train.Yield)
        predictions = {
            "random_forest": forest.predict(test[FEATURE_COLUMNS]),
            "five_year": ev.five_year_district(train, test)[0],
            "five_year_median": ev.five_year_district(train, test, statistic="median")[0],
            "crop_mean": ev.crop_mean(train, test),
            "global_mean": ev.global_mean(train, test),
        }
        for name, values in predictions.items():
            rows.append({"test_year": year, "train_years": "1981-{}".format(year - 1),
                         "method": name, **ev.metrics(test.Yield, values)})
        print("rolling origin", year, flush=True)
    return pd.DataFrame(rows)


def unseen_districts(data, model, folds=5):
    """Refit without a fifth of the districts, then test on those districts."""
    train = data[data.Year <= ev.TRAIN_END]
    test = data[data.Year.isin(ev.TEST_YEARS)]
    regions = np.sort(data.Region.unique())
    pieces = []
    for fold, (_, held) in enumerate(GroupKFold(folds).split(regions, groups=regions)):
        held = set(regions[held])
        seen = train[~train.Region.isin(held)]
        part = test[test.Region.isin(held)]
        forest = clone(model).fit(seen[FEATURE_COLUMNS], seen.Yield)
        history = data[~data.Region.isin(held)]
        state = history.assign(State=history.Region.str.split(",").str[-1].str.strip())
        targets = part.assign(State=part.Region.str.split(",").str[-1].str.strip())
        state_mean, _ = ev.window_mean(state, targets, ["State", "Crop", "Season"])
        crop = ev.crop_mean(seen, part)
        median = ev.window_median(state, targets, ["State", "Crop", "Season"])
        pieces.append(pd.DataFrame({
            "Yield": part.Yield, "random_forest": forest.predict(part[FEATURE_COLUMNS]),
            "state_five_year": np.where(np.isfinite(state_mean), state_mean, crop),
            "state_median": np.where(np.isfinite(median), median, crop),
            "crop_mean": crop, "global_mean": ev.global_mean(seen, part),
        }))
        print("unseen districts fold", fold + 1, flush=True)
    result = pd.concat(pieces)
    return [{"method": NAMES[c], **ev.metrics(result.Yield, result[c])}
            for c in result.columns if c != "Yield"]


def intervals(data, model, test, forest_prediction):
    """Crop-wise split conformal on 2013-2014, checked on 2015-2017."""
    calibration = data[data.Year.isin(ev.CALIBRATION_YEARS)]
    residual = calibration.Yield.to_numpy() - model.predict(calibration[FEATURE_COLUMNS])
    widths, rows, overall = {}, [], []
    actual = test.Yield.to_numpy()
    for coverage in COVERAGES:
        covered = np.zeros(len(test), bool)
        width = np.full(len(test), np.nan)
        for crop, index in test.groupby("Crop").indices.items():
            scores = residual[calibration.Crop.to_numpy() == crop]
            half = (ev.conformal_half_width(scores, coverage)
                    if len(scores) >= MIN_CALIBRATION else None)
            if half is None:
                continue
            low = np.maximum(forest_prediction[index] - half, 0)
            high = forest_prediction[index] + half
            inside = (actual[index] >= low) & (actual[index] <= high)
            covered[index], width[index] = inside, high - low
            widths.setdefault(crop, {})[str(coverage)] = {
                "half_width_kg_per_ha": round(half, 1),
                "observed_coverage": round(float(inside.mean()), 3),
                "calibration_n": int(len(scores)),
                "test_n": int(len(index)),
            }
            rows.append({"crop": crop, "nominal_coverage": coverage,
                         "actual_coverage": float(inside.mean()),
                         "average_width": float((high - low).mean()),
                         "half_width": half, "calibration_n": int(len(scores)),
                         "test_n": int(len(index))})
        have = np.isfinite(width)
        overall.append({"nominal": coverage, "actual": float(covered[have].mean()),
                        "width": float(width[have].mean()), "n": int(have.sum())})
    return widths, pd.DataFrame(rows), overall


def district_yields(data):
    """Latest five-year medians for the application's historical reference."""
    recent = data[data.Year > ev.LAST_YEAR - ev.HISTORY_YEARS]
    recent = recent.assign(State=recent.Region.str.split(",").str[-1].str.strip())

    def summarize(keys):
        grouped = recent.groupby(keys + ["Crop"]).Yield.agg(["median", "size"])
        out = {}
        for key, row in grouped.iterrows():
            out.setdefault("|".join(key[:-1]) or "India", {})[key[-1]] = [
                round(float(row["median"]), 1), int(row["size"])]
        return out

    national = recent.groupby("Crop").Yield.agg(["median", "size"])
    return {
        "source": ev.DATA_URL,
        "period": "{}-{}".format(ev.LAST_YEAR - ev.HISTORY_YEARS + 1, ev.LAST_YEAR),
        "unit": "kg/ha",
        "format": "{area: {model crop: [median yield, observations]}}",
        "district": summarize(["Region"]),
        "state": summarize(["State"]),
        "national": {crop: [round(float(r["median"]), 1), int(r["size"])]
                     for crop, r in national.iterrows()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    data = ev.load_dataset(args.data)
    model = joblib.load(MODEL_PATH)
    model.named_steps["regressor"].n_jobs = -1
    train, test, predictions, level = main_comparison(data, model)

    # Refuse to report on data that is not what the deployed model was built from.
    forest = ev.metrics(test.Yield, predictions["random_forest"])
    expected = MODEL_METADATA["metrics"]["test_mae"]
    if abs(forest["mae"] - expected) > 0.5:
        raise SystemExit("Test MAE {:.2f} does not match the model's {:.2f}: wrong "
                         "dataset or model.".format(forest["mae"], expected))

    overall = scored(test.Yield, predictions)
    strict = level == "five_year"
    subset = scored(test.Yield[strict], {k: v[strict] for k, v in predictions.items()})
    paired = differences(test, predictions)
    by_year = [{"year": int(y), "method": NAMES[k], **ev.metrics(
        test.Yield.iloc[i], predictions[k][i])}
        for y, i in test.groupby("Year").indices.items()
        for k in ("random_forest", "five_year", "five_year_median")]
    crops = crop_table(test, predictions)
    crops.to_csv(os.path.join(OUT, "crop_metrics.csv"), index=False, float_format="%.4f")
    pd.DataFrame(overall).to_csv(os.path.join(OUT, "baseline_comparison.csv"), index=False,
                                 float_format="%.4f")
    widths, interval_rows, interval_overall = intervals(
        data, model, test, predictions["random_forest"])
    interval_rows.to_csv(os.path.join(OUT, "interval_coverage.csv"), index=False,
                         float_format="%.4f")
    rolling = rolling_origin(data, model)
    rolling.to_csv(os.path.join(OUT, "rolling_origin.csv"), index=False, float_format="%.4f")
    unseen = unseen_districts(data, model)
    pd.DataFrame(unseen).to_csv(os.path.join(OUT, "unseen_districts.csv"), index=False,
                                float_format="%.4f")

    pivot = rolling.pivot(index="test_year", columns="method", values="mae")
    rolling_rows = [{"year": int(y), **row.to_dict()} for y, row in pivot.iterrows()]
    rolling_mean = [{"method": NAMES[name], "mae": float(g.mae.mean()),
                     "rmse": float(g.rmse.mean()), "r2": float(g.r2.mean()),
                     "bias": float(g.bias.mean()), "n": int(g.n.sum())}
                    for name, g in rolling.groupby("method", sort=False)]

    wide = crops.set_index(["crop", "method"])
    crop_rows = []
    for crop in sorted(test.Crop.unique()):
        rf, fy, fz, md, mz = (wide.loc[(crop, m)] for m in (
            "random_forest", "five_year", "five_year_frozen", "five_year_median",
            "median_frozen"))
        crop_rows.append({
            "crop": crop + (" *" if crop in APP_CROPS else ""), "n": int(rf.n),
            "actual": rf.mean_actual, "predicted": rf.mean_predicted, "mae": rf.mae,
            "rmse": rf.rmse, "r2": rf.r2, "rel": rf.relative_mae, "bias": rf.bias,
            "fy_mae": fy.mae, "fy_r2": fy.r2, "fz_mae": fz.mae, "md_mae": md.mae,
            "mz_mae": mz.mae,
        })
    negative = [r["crop"] for r in crop_rows if r["r2"] < 0]
    beats = [r["crop"] for r in crop_rows if r["mae"] < r["fy_mae"]]
    beats_frozen = [r["crop"] for r in crop_rows if r["mae"] < r["fz_mae"]]
    beats_median = [r["crop"] for r in crop_rows if r["mae"] < r["md_mae"]]
    beats_median_frozen = [r["crop"] for r in crop_rows if r["mae"] < r["mz_mae"]]

    levels = pd.Series(level).value_counts()
    report = [
        "# Yield model evaluation",
        "Generated by `python scripts/evaluate_model.py --data <csv>`. Errors are in kg/ha. "
        "Bias is predicted minus actual.",
        "- Data: [crop-yield]({}) (MIT), SHA-256 `{}`".format(
            ev.DATA_URL, ev.file_sha256(args.data)),
        "- Model SHA-256 `{}`; scikit-learn {}".format(
            ev.file_sha256(MODEL_PATH), sklearn.__version__),
        "- Split: train 1981-2012 ({:,}), calibration 2013-2014, test 2015-2017 ({:,}). "
        "The saved model reproduces its recorded test MAE on this data.".format(
            len(train), len(test)),
        "\n## 1. Deployed model against baselines, same test rows",
        table(overall, [("method", "Method", "{}")] + METRIC_COLUMNS),
        "The **five-year mean** for year *Y* uses *Y*-5 to *Y*-1 only, so for 2016 and 2017 "
        "it has seen years the deployed model has not. The **frozen** version stops at 2012, "
        "the same cut-off as the model. History used by the five-year mean: "
        + ", ".join("{} {:,}".format(k, v) for k, v in levels.items()) + ".",
        "### MAE difference, Random Forest minus baseline (95% interval, resampling districts)",
        table(paired, [("method", "Baseline", "{}"), ("difference", "Difference", "{:+,.1f}"),
                       ("low", "From", "{:+,.1f}"), ("high", "To", "{:+,.1f}")]),
        "Positive means the Random Forest is worse.",
        "### Only rows with a real five-year history",
        table(subset, [("method", "Method", "{}")] + METRIC_COLUMNS),
        "### By test year",
        table(by_year, [("year", "Year", "{}"), ("method", "Method", "{}")] + METRIC_COLUMNS),
        "\n## 2. Rolling origin, one year ahead",
        "Each year the forest is refitted on every earlier year with unchanged "
        "hyperparameters. Both it and the baselines see the same years. MAE by test year:",
        table(rolling_rows, [("year", "Test year", "{}"),
                             ("random_forest", "Random Forest", "{:,.1f}"),
                             ("five_year", "Five-year mean", "{:,.1f}"),
                             ("five_year_median", "Five-year median", "{:,.1f}"),
                             ("crop_mean", "Crop mean", "{:,.1f}"),
                             ("global_mean", "Global mean", "{:,.1f}")]),
        "Average over {} windows:".format(len(pivot)),
        table(rolling_mean, [("method", "Method", "{}")] + METRIC_COLUMNS),
        "The forest wins {} of {} windows against the five-year mean and {} against the "
        "median.".format(int((pivot.random_forest < pivot.five_year).sum()), len(pivot),
                         int((pivot.random_forest < pivot.five_year_median).sum())),
        "\n## 3. Districts the model has not seen",
        "Five folds by district, trained to 2012, tested on 2015-2017. No method may use the "
        "held-out district's own records.",
        table(unseen, [("method", "Method", "{}")] + METRIC_COLUMNS),
        "\n## 4. By crop, test years",
        "`*` marks categories the application uses. `Minor Pulses` serves moong, urad and "
        "lentil. Full figures for every method are in `crop_metrics.csv`.",
        table(crop_rows, [
            ("crop", "Crop", "{}"), ("n", "n", "{:,}"), ("actual", "Mean actual", "{:,.0f}"),
            ("predicted", "Mean predicted", "{:,.0f}"), ("mae", "MAE", "{:,.0f}"),
            ("rmse", "RMSE", "{:,.0f}"), ("r2", "R²", "{:.2f}"), ("rel", "Relative MAE", "{:.0%}"),
            ("bias", "Bias", "{:+,.0f}"), ("fy_mae", "Five-year MAE", "{:,.0f}"),
            ("fy_r2", "Five-year R²", "{:.2f}"), ("fz_mae", "Frozen MAE", "{:,.0f}"),
            ("md_mae", "Median MAE", "{:,.0f}")]),
        "- Negative R² (worse than guessing the crop's own average): {}.".format(
            ", ".join(negative) or "none"),
        "- Forest beats the five-year mean for: {}.".format(", ".join(beats) or "no crop"),
        "- Forest beats the frozen five-year mean for: {}.".format(
            ", ".join(beats_frozen) or "no crop"),
        "- Forest beats the five-year median for: {}.".format(
            ", ".join(beats_median) or "no crop"),
        "- Forest beats the frozen five-year median for: {}.".format(
            ", ".join(beats_median_frozen) or "no crop"),
        "\n## 5. Prediction intervals",
        "Split conformal on absolute errors, one width per crop, calibrated on 2013-2014 and "
        "checked on 2015-2017. The calibration years were also the original validation "
        "years. Yields drift over time, so the coverage guarantee (which assumes "
        "exchangeable data) does not strictly hold; read the *actual* column.",
        table(interval_overall, [("nominal", "Nominal", "{:.0%}"), ("actual", "Actual", "{:.1%}"),
                                 ("width", "Average width (kg/ha)", "{:,.0f}"), ("n", "n", "{:,}")]),
        "Application crops:",
        table([r for r in interval_rows.to_dict("records") if r["crop"] in APP_CROPS], [
            ("crop", "Crop", "{}"), ("nominal_coverage", "Nominal", "{:.0%}"),
            ("actual_coverage", "Actual", "{:.1%}"), ("average_width", "Average width", "{:,.0f}"),
            ("test_n", "Test n", "{:,}")]),
        "All crops: `interval_coverage.csv`.",
        "\n## Caveats",
        "- The forest is given the **target year's** weather and fertilizer use, which a "
        "farmer does not know when choosing crops. Its real-use error is likely higher than "
        "shown; the baselines need no such inputs.",
        "- Nothing was tuned on these results. Hyperparameters were fixed beforehand.",
    ]
    with open(os.path.join(OUT, "EVALUATION.md"), "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(report) + "\n")

    summary = {
        "model_sha256": ev.file_sha256(MODEL_PATH),
        "data_sha256": ev.file_sha256(args.data),
        "test_years": "2015-2017",
        "calibration_years": "2013-2014",
        "unit": "kg/ha",
        "crops": {
            crop: {
                "test_n": int(wide.loc[(crop, "random_forest")].n),
                "mae": round(float(wide.loc[(crop, "random_forest")].mae), 1),
                "bias": round(float(wide.loc[(crop, "random_forest")].bias), 1),
                "r2": round(float(wide.loc[(crop, "random_forest")].r2), 3),
                "five_year_median_mae": round(
                    float(wide.loc[(crop, "five_year_median")].mae), 1),
                "intervals": widths.get(crop, {}),
            } for crop in sorted(test.Crop.unique())
        },
    }
    with open(os.path.join(ROOT, "model", "evaluation.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    with open(os.path.join(ROOT, "config", "district_yields.json"), "w",
              encoding="utf-8") as handle:
        json.dump(district_yields(data), handle, separators=(",", ":"))
    print("done")


if __name__ == "__main__":
    main()
