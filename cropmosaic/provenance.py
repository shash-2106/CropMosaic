"""Where a yield figure comes from and how far to trust it.

Reads the two files written by scripts/evaluate_model.py.
"""
import json
import os
import re

from ml.yield_prediction import MODEL_METADATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOMINAL_COVERAGE = "0.8"


def _read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as handle:
        return json.load(handle)


EVALUATION = _read("model", "evaluation.json")
HISTORY = _read("config", "district_yields.json")


def _plain(name):
    return re.sub(r"[^a-z]", "", (name or "").lower())


def _index():
    districts, states = {}, {}
    for area in HISTORY["district"]:
        district, _, state = area.partition(",")
        districts.setdefault(_plain(district), {})[_plain(state)] = area
    for state in HISTORY["state"]:
        states[_plain(state)] = state
    return districts, states


DISTRICTS, STATES = _index()


def historical_reference(model_crop, location=None):
    """Recent five-year median at the closest level that has data for the crop."""
    location = location or {}
    state = _plain(location.get("state"))
    matches = DISTRICTS.get(_plain(location.get("district")), {})
    # Without a state, accept a district name only if it is unambiguous.
    area = matches.get(state) if state else (
        next(iter(matches.values())) if len(matches) == 1 else None)
    candidates = (
        ("district", area, HISTORY["district"].get(area, {})),
        ("state", STATES.get(state), HISTORY["state"].get(STATES.get(state), {})),
        ("national", "India", HISTORY["national"]),
    )
    for level, name, values in candidates:
        if model_crop in values:
            median, observations = values[model_crop]
            return {"yield_kg_per_ha": median, "level": level, "area": name,
                    "period": HISTORY["period"], "observations": observations}
    return None


def planning_yield(predicted, reference, source):
    """The yield the plan is built on, and where it came from.

    A district or state five-year figure was more accurate than the model, so it
    is used when there is one; the median, so that one bad record cannot carry
    it. A nationwide crop figure was less accurate than the model, so it never
    replaces it.
    """
    if source != "model" and reference and reference["level"] in ("district", "state"):
        return reference["yield_kg_per_ha"], reference["level"] + "_median"
    return predicted, "model"


def for_crop(model_crop, predicted, model_hash):
    """Interval and test error, only if they were measured on this model."""
    row = EVALUATION["crops"].get(model_crop)
    if row is None or EVALUATION["model_sha256"] != model_hash:
        return {"prediction_interval": None, "model_test_error": None}
    interval = row["intervals"].get(NOMINAL_COVERAGE)
    if interval:
        half = interval["half_width_kg_per_ha"]
        interval = {
            "lower_kg_per_ha": round(max(predicted - half, 0), 1),
            "upper_kg_per_ha": round(predicted + half, 1),
            "nominal_coverage": float(NOMINAL_COVERAGE),
            "test_coverage": interval["observed_coverage"],
        }
    return {
        "prediction_interval": interval,
        "model_test_error": {
            "mae_kg_per_ha": row["mae"], "bias_kg_per_ha": row["bias"], "r2": row["r2"],
            "five_year_median_mae_kg_per_ha": row["five_year_median_mae"],
            "observations": row["test_n"], "test_years": EVALUATION["test_years"],
        },
    }


def model_info(model_hash):
    return {
        "name": MODEL_METADATA.get("model_name"),
        "version": model_hash[:12],
        "trained_on": MODEL_METADATA.get("training_date"),
        "training_years": MODEL_METADATA.get("training_period"),
        "predicts": "district average yield",
        "yield_unit": "kg/ha",
        "evaluation": "docs/ml/EVALUATION.md",
    }
