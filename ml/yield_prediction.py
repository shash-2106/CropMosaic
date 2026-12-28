import json
import math
import os
from typing import Dict, Iterable, Mapping

import joblib
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "Crop",
    "Season",
    "Temperature",
    "Rainfall",
    "Humidity",
    "pH",
    "Nitrogen",
    "Phosphorus",
    "Potassium",
]

# Descriptive relative-MAE bands, not calibrated confidence estimates.
RELATIVE_VALIDATION_ERROR_BANDS = (0.20, 0.50)

MODEL_DIRECTORY = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "model"
)

CROP_ALIASES = {
    "barley": "Barley",
    "castor": "Castor",
    "chickpea": "Chickpea",
    "cotton": "Cotton",
    "finger millet": "Finger Millet",
    "ragi": "Finger Millet",
    "groundnut": "Groundnut",
    "linseed": "Linseed",
    "maize": "Maize",
    "minor pulses": "Minor Pulses",
    "moong(green gram)": "Minor Pulses",
    "mungbean": "Minor Pulses",
    "blackgram": "Minor Pulses",
    "lentil": "Minor Pulses",
    "urad": "Minor Pulses",
    "pigeonpea": "Pigeonpea",
    "pigeonpeas": "Pigeonpea",
    "arhar/tur": "Pigeonpea",
    "bajra": "Pearl Millet",
    "rapeseed & mustard": "Rapeseed & Mustard",
    "mustard": "Rapeseed & Mustard",
    "rice": "Rice",
    "safflower": "Safflower",
    "sesamum": "Sesamum",
    "sorghum (kharif)": "Sorghum (Kharif)",
    "jowar": "Sorghum (Kharif)",
    "sorghum (rabi)": "Sorghum (Rabi)",
    "soybean": "Soybean",
    "soyabean": "Soybean",
    "sugarcane": "Sugarcane",
    "sunflower": "Sunflower",
    "wheat": "Wheat",
}


def load_model_metadata():
    metadata_path = os.path.join(MODEL_DIRECTORY, "model_metadata.json")
    try:
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, ValueError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


MODEL_METADATA = load_model_metadata()


# Season labels the pipeline was trained with. They come from the dataset's
# build script (sid09008mane/crop-yield, build_dataset.py), not from local
# farming calendars: the model only knows these combinations.
TRAINING_SEASONS = {
    "Rice": "Kharif", "Wheat": "Rabi", "Sorghum (Kharif)": "Kharif",
    "Sorghum (Rabi)": "Rabi", "Pearl Millet": "Kharif", "Maize": "Kharif",
    "Finger Millet": "Kharif", "Barley": "Rabi", "Chickpea": "Rabi",
    "Pigeonpea": "Kharif", "Minor Pulses": "Whole Year", "Groundnut": "Kharif",
    "Sesamum": "Kharif", "Rapeseed & Mustard": "Rabi", "Safflower": "Rabi",
    "Castor": "Kharif", "Linseed": "Rabi", "Sunflower": "Whole Year",
    "Soybean": "Kharif", "Sugarcane": "Whole Year", "Cotton": "Kharif",
}
SEASONS = TRAINING_SEASONS


class YieldModelError(RuntimeError):
    pass


class YieldPredictionError(ValueError):
    pass


def load_yield_pipeline():
    model_path = os.path.join(MODEL_DIRECTORY, "yield_prediction_pipeline.pkl")
    if not os.path.isfile(model_path):
        raise YieldModelError(
            "Trained yield model is missing: {}".format(model_path)
        )

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise YieldModelError(
            "Unable to load the trained yield pipeline. "
            "Use scikit-learn 1.6.1 or re-export the model with the installed "
            "scikit-learn version. Original error: {}".format(exc)
        ) from exc

    # One thread per prediction: the web server handles concurrency.
    regressor = getattr(pipeline, "named_steps", {}).get("regressor")
    if regressor is not None and hasattr(regressor, "n_jobs"):
        regressor.n_jobs = 1

    feature_names_attr = getattr(pipeline, "feature_names_in_", None)
    if feature_names_attr is None:
        preprocessor = getattr(pipeline, "named_steps", {}).get("preprocessor")
        feature_names_attr = getattr(preprocessor, "feature_names_in_", None)
    feature_names = list(feature_names_attr) if feature_names_attr is not None else []
    if feature_names and feature_names != FEATURE_COLUMNS:
        raise YieldModelError(
            "Yield pipeline feature names do not match the expected schema."
        )
    return pipeline


def input_range_warnings(farmer_inputs: Mapping):
    feature_ranges = MODEL_METADATA.get("feature_ranges")
    if not isinstance(feature_ranges, dict) or not feature_ranges:
        return [{
            "code": "training_ranges_unavailable",
            "message": (
                "Training feature ranges are not included in the model metadata; "
                "out-of-range checks cannot be performed. In-range inputs would "
                "not guarantee reliable predictions."
            ),
        }]

    feature_names = {
        "temperature": "Temperature",
        "rainfall": "Rainfall",
        "humidity": "Humidity",
        "ph": "pH",
        "nitrogen": "Nitrogen",
        "phosphorus": "Phosphorus",
        "potassium": "Potassium",
    }
    warnings = []
    for input_name, feature_name in feature_names.items():
        bounds = feature_ranges.get(feature_name)
        if not isinstance(bounds, dict):
            continue
        lower = bounds.get("min")
        upper = bounds.get("max")
        if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
            continue
        value = float(farmer_inputs[input_name])
        if value < lower or value > upper:
            warnings.append({
                "code": "feature_outside_training_range",
                "feature": feature_name,
                "message": (
                    "{} is outside the observed training range. Yield prediction "
                    "may be less reliable.".format(feature_name)
                ),
            })
    return warnings


def crop_reliability(crop_name: str, predicted_yield: float):
    metrics_by_crop = MODEL_METADATA.get("crop_validation_metrics", {})
    metrics = metrics_by_crop.get(crop_name) if isinstance(metrics_by_crop, dict) else None
    if not isinstance(metrics, dict):
        return {
            "validation_mae_kg_per_ha": None,
            "validation_observations": None,
            "relative_validation_error": None,
            "category": "Reliability not established",
        }

    mae = metrics.get("mae_kg_per_ha")
    observations = metrics.get("observations")
    minimum_observations = MODEL_METADATA.get(
        "minimum_crop_validation_observations"
    )
    if (
        not isinstance(mae, (int, float))
        or not math.isfinite(float(mae))
        or mae < 0
        or not isinstance(observations, int)
        or not isinstance(minimum_observations, int)
        or minimum_observations < 1
        or observations < minimum_observations
    ):
        return {
            "validation_mae_kg_per_ha": None,
            "validation_observations": observations,
            "relative_validation_error": None,
            "category": "Reliability not established",
        }

    if predicted_yield == 0:
        relative_error = 0.0 if mae == 0 else None
    else:
        relative_error = float(mae) / abs(float(predicted_yield))

    if relative_error is None:
        category = "Reliability not established"
    elif relative_error <= RELATIVE_VALIDATION_ERROR_BANDS[0]:
        category = "Lower relative validation error"
    elif relative_error <= RELATIVE_VALIDATION_ERROR_BANDS[1]:
        category = "Moderate relative validation error"
    else:
        category = "Higher relative validation error"

    return {
        "validation_mae_kg_per_ha": round(float(mae), 2),
        "validation_observations": observations,
        "relative_validation_error": (
            round(relative_error, 4) if relative_error is not None else None
        ),
        "category": category,
    }


def map_crop_name(candidate_crop: str) -> str:
    key = str(candidate_crop).strip().lower()
    if key not in CROP_ALIASES:
        raise YieldPredictionError(
            "Unknown crop category {!r}. This crop is not supported by the "
            "trained yield model.".format(candidate_crop)
        )
    return CROP_ALIASES[key]


def predict_crop_yields(pipeline, farmer_inputs: Mapping, candidate_crops: Iterable[str]) -> Dict[str, float]:
    required = {
        "temperature": "Temperature",
        "rainfall": "Rainfall",
        "humidity": "Humidity",
        "ph": "pH",
        "nitrogen": "Nitrogen",
        "phosphorus": "Phosphorus",
        "potassium": "Potassium",
    }

    normalized = {}
    for input_key, column_name in required.items():
        if input_key not in farmer_inputs:
            raise YieldPredictionError("Missing required field: {}".format(input_key))
        try:
            value = float(farmer_inputs[input_key])
        except (TypeError, ValueError) as exc:
            raise YieldPredictionError(
                "Field {!r} must be numeric.".format(input_key)
            ) from exc
        if not math.isfinite(value):
            raise YieldPredictionError(
                "Field {!r} must be finite.".format(input_key)
            )
        normalized[column_name] = value

    for column_name, value in normalized.items():
        if value < 0:
            raise YieldPredictionError(
                "Field {!r} must be non-negative.".format(column_name)
            )

    rows = []
    mapped_names = []
    candidates = list(candidate_crops)
    for candidate in candidates:
        crop_name = map_crop_name(candidate)
        if crop_name not in SEASONS:
            raise YieldPredictionError(
                "No exact training-season mapping is available for crop {!r}.".format(crop_name)
            )
        mapped_names.append(crop_name)
        row = {
            "Crop": crop_name,
            "Season": SEASONS[crop_name],
            "Temperature": normalized["Temperature"],
            "Rainfall": normalized["Rainfall"],
            "Humidity": normalized["Humidity"],
            "pH": normalized["pH"],
            "Nitrogen": normalized["Nitrogen"],
            "Phosphorus": normalized["Phosphorus"],
            "Potassium": normalized["Potassium"],
        }
        rows.append(row)

    if not rows:
        raise YieldPredictionError("At least one candidate crop is required.")

    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    predictions = np.asarray(pipeline.predict(frame), dtype=float)
    if predictions.shape[0] != len(rows):
        raise YieldModelError("Yield pipeline returned an unexpected number of predictions.")

    result = {}
    for candidate, crop_name, prediction in zip(candidates, mapped_names, predictions):
        if not math.isfinite(float(prediction)):
            raise YieldModelError(
                "Yield pipeline returned a non-finite prediction for {}.".format(crop_name)
            )
        if float(prediction) < 0:
            raise YieldModelError(
                "Yield pipeline returned a negative prediction for {}: {}".format(
                    crop_name, float(prediction)
                )
            )
        result[str(candidate)] = round(float(prediction), 2)
    return result
