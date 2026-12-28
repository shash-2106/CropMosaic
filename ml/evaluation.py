"""Shared pieces of the yield-model evaluation: data, baselines and metrics."""
import hashlib

import numpy as np
import pandas as pd

from ml.yield_prediction import FEATURE_COLUMNS

DATA_URL = (
    "https://raw.githubusercontent.com/sid09008mane/crop-yield/main/crop_yield_dataset.csv"
)
TRAIN_END, CALIBRATION_YEARS, TEST_YEARS = 2012, (2013, 2014), (2015, 2016, 2017)
FIRST_YEAR, LAST_YEAR = 1981, 2017
HISTORY_YEARS = 5
KEY = ["Region", "Crop", "Season"]


def load_dataset(path):
    """The rows the deployed model was built from (1981-2017), one per
    district, crop, season and year."""
    frame = pd.read_csv(path)
    missing = set(KEY + ["Year", "Yield"] + FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError("Dataset lacks columns: {}".format(", ".join(sorted(missing))))
    frame = frame[frame.Year.between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True)
    if frame.duplicated(KEY + ["Year"]).any():
        raise ValueError("Duplicate district-crop-year rows.")
    return frame


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_mean(history, targets, keys, origin=None, years=HISTORY_YEARS):
    """Mean yield per target over the `years` before the target year, or before
    `origin + 1` when `origin` is given. Returns (mean, observations); NaN where
    there is no history. Rows of the target year or later are never used."""
    end = (targets.Year - 1) if origin is None else pd.Series(origin, index=targets.index)
    total = np.zeros(len(targets))
    count = np.zeros(len(targets))
    by_year = history.groupby(keys + ["Year"])["Yield"].agg(["sum", "size"])
    for lag in range(years):
        lookup = pd.MultiIndex.from_frame(targets[keys].assign(Year=end - lag))
        found = by_year.reindex(lookup)
        total += found["sum"].fillna(0).to_numpy()
        count += found["size"].fillna(0).to_numpy()
    with np.errstate(invalid="ignore"):
        return total / np.where(count > 0, count, np.nan), count


def window_median(history, targets, keys, origin=None, years=HISTORY_YEARS):
    """Median over the same window as `window_mean`, pooling every row that
    matches `keys` in those years."""
    end = (targets.Year - 1) if origin is None else pd.Series(origin, index=targets.index)
    result = np.full(len(targets), np.nan)
    for last, index in pd.Series(np.arange(len(targets))).groupby(end.to_numpy()):
        window = history[history.Year.between(last - years + 1, last)]
        medians = window.groupby(keys)["Yield"].median()
        rows = index.to_numpy()
        result[rows] = medians.reindex(
            pd.MultiIndex.from_frame(targets.iloc[rows][keys])).to_numpy()
    return result


def five_year_district(history, targets, origin=None, statistic="mean"):
    """Five-year district-crop mean or median with an explicit fallback chain.

    Returns (prediction, level) where level says what was used:
    five_year, all_prior (older records of the same district and crop),
    crop_mean, or global_mean.
    """
    if statistic == "median":
        prediction = window_median(history, targets, KEY, origin)
    else:
        prediction, _ = window_mean(history, targets, KEY, origin)
    level = np.where(np.isfinite(prediction), "five_year", "").astype(object)
    cutoff = targets.Year - 1 if origin is None else pd.Series(origin, index=targets.index)
    span = LAST_YEAR - FIRST_YEAR + 1
    fallbacks = (
        ("all_prior", window_mean(history, targets, KEY, origin, years=span)[0]),
        ("crop_mean", window_mean(history, targets, ["Crop"], origin, years=span)[0]),
    )
    for name, values in fallbacks:
        use = ~np.isfinite(prediction) & np.isfinite(values)
        prediction[use], level[use] = values[use], name
    for index in np.flatnonzero(~np.isfinite(prediction)):
        prediction[index] = history.Yield[history.Year <= cutoff.iloc[index]].mean()
        level[index] = "global_mean"
    return prediction, level


def crop_mean(train, targets):
    return targets.Crop.map(train.groupby("Crop").Yield.mean()).fillna(
        train.Yield.mean()).to_numpy()


def global_mean(train, targets):
    return np.full(len(targets), train.Yield.mean())


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    spread = float(((actual - actual.mean()) ** 2).sum())
    return {
        "n": int(len(actual)),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "r2": float(1 - (error ** 2).sum() / spread) if spread > 0 else float("nan"),
        "bias": float(error.mean()),
    }


def cluster_bootstrap(values, clusters, draws=2000, seed=0):
    """95% interval for the mean of `values`, resampling whole districts."""
    frame = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(clusters)})
    groups = frame.groupby("c").v.agg(["sum", "size"]).to_numpy()
    picks = np.random.default_rng(seed).integers(len(groups), size=(draws, len(groups)))
    means = groups[picks, 0].sum(axis=1) / groups[picks, 1].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(frame.v.mean()), float(low), float(high)


def conformal_half_width(residuals, coverage):
    """Split-conformal quantile of absolute residuals. None when the
    calibration set is too small to support the coverage level."""
    scores = np.sort(np.abs(np.asarray(residuals, float)))
    rank = int(np.ceil((len(scores) + 1) * coverage - 1e-9))
    return float(scores[rank - 1]) if 0 < rank <= len(scores) else None
